"""Read the public CPHD header, XML and pulse index only. No radar signal payload is needed."""
from pathlib import Path
from xml.etree import ElementTree as ET
from urllib.parse import urlparse
import argparse
import hashlib
import time
import json
import re

import requests

ROOT=Path(__file__).resolve().parent
SOURCES=json.loads((ROOT/'sources.json').read_bytes())


def digest(b):return hashlib.sha256(b).hexdigest()


class Reader:
    # bind every range to the same exact source object before assembling a time axis.
    def __init__(self,url,local):
        host=urlparse(url).hostname
        if not url.startswith('https://') or host not in (
            'capella-open-data.s3.us-west-2.amazonaws.com','umbra-open-data-catalog.s3.us-west-2.amazonaws.com'):
            raise ValueError('Expected open source data')
        self.url=url
        self.local=local
        self.etag=None
        self.size=None

    def block(self,first,size):
        if first<0 or size<=0 or size>160*1024**2:raise ValueError('Range outside limits')
        if self.local:
            with self.local.open('rb') as f:
                f.seek(first)
                data=f.read(size)
            if len(data)!=size:raise ValueError('Local block truncated')
            return data
        last=first+size-1
        h={'Range':f'bytes={first}-{last}','Accept-Encoding':'identity'}
        if self.etag:h['If-Match']=self.etag
        for i in range(4):
            try:
                with requests.get(self.url,headers=h,timeout=(10,60),stream=True,allow_redirects=False) as r:
                    if r.status_code!=206:
                        r.raise_for_status()
                        raise ValueError('Expected partial response')
                    auth=r.headers['ETag']
                    if self.etag and auth!=self.etag:raise ValueError('Source object changed')
                    self.etag=auth
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers['Content-Range'])
                    if not m or (first,last)!=tuple(map(int,m.groups()[:2])):
                        raise ValueError('Source range mismatch')
                    length=int(m.group(3))
                    if self.size and self.size!=length:raise ValueError('Source length changed')
                    self.size=length
                    if int(r.headers.get('Content-Length',0))!=size:raise ValueError('Expected block length')
                    data=r.content
                    if len(data)!=size:raise ValueError('Truncated input')
                    return data
            except requests.RequestException:
                if i==3:raise
                time.sleep(2**i)


def xml_info(payload):
    xml=ET.fromstring(payload)
    for el in xml.iter():el.tag=el.tag.split('}')[-1]
    if len(xml.findall("Data/Channel"))!=1:raise ValueError('One channel expected')
    measurements={}
    for key in ['TxTime','RcvTime','TxPos','RcvPos','SRPPos','SIGNAL','AmpSF','FX1','FX2']:
        elem=xml.find('PVP/'+key)
        if elem is None:continue
        measurements[key]=dict(offset=8*int(elem.findtext('Offset')),fmt=elem.findtext('Format'))
    return dict(count=int(xml.findtext('Data/Channel/NumVectors')),
                stride=int(xml.findtext('Data/NumBytesPVP')),
                start=int(xml.findtext('Data/Channel/PVPArrayByteOffset')),
                duration=[float(xml.findtext('Global/Timeline/'+k)) for k in ['TxTime1','TxTime2']],
                time_origin=xml.findtext('Global/Timeline/CollectionStart'),measurements=measurements)


def read(name,folder,local):
    folder.mkdir(parents=True,exist_ok=True)
    src=SOURCES['pulse'][name]
    prev=folder/'source.json'
    if prev.is_file():
        record=json.loads(prev.read_bytes())
        if record['url']!=src:raise ValueError('Changed input')
        for k,w in record['parts'].items():
            if digest((folder/k).read_bytes())!=w['sha256']:raise ValueError('Bad saved input '+k)
        return record
    reader=Reader(src,local)
    parts={}
    def get(start,size,key):
        body=reader.block(start,size)
        parts[key]=dict(offset=start,bytes=size,sha256=digest(body))
        (folder/key).write_bytes(body)
        return body
    h=get(0,1024,'header.bin').split(b'\x0c')[0].decode().splitlines()
    if not h[0].startswith('CPHD/1.'):raise ValueError('Unexpected source format')
    v=dict(t.split(' := ',1) for t in h[1:] if ' := ' in t)
    xml=get(int(v['XML_BLOCK_BYTE_OFFSET']),int(v['XML_BLOCK_SIZE']),'source.xml')
    info=xml_info(xml)
    n=info['count']*info['stride']
    if info['start']+n>int(v['PVP_BLOCK_SIZE']):raise ValueError('Index overflow')
    first=int(v['PVP_BLOCK_BYTE_OFFSET'])+info['start']
    if first+n>int(v['SIGNAL_BLOCK_BYTE_OFFSET']):raise ValueError('Signal overlap')
    size=8*1024*1024
    hash_all=hashlib.sha256()
    with (folder/'pvp.partial').open('wb') as f:
        for position in range(0,n,size):
            piece=reader.block(first+position,min(n-position,size))
            f.write(piece)
            hash_all.update(piece)
    (folder/'pvp.partial').replace(folder/'pvp.bin')
    parts['pvp.bin']=dict(offset=first,bytes=n,sha256=hash_all.hexdigest())
    record=dict(url=src,format=h[0],parts=parts,layout=info)
    prev.write_text(json.dumps(record,indent=2)+'\n')
    return record


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local-umbra',type=Path)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    results={}
    for name,url in SOURCES['pulse'].items():
        f=(args.local_umbra/Path(url).name if args.local_umbra and name.startswith('umbra-') else None)
        entry=read(name,args.work/name,f)
        results[name]=entry
        print(name,entry['layout']['count'],entry['layout']['duration'],entry['parts']['pvp.bin']['sha256'],flush=True)
    args.out.write_text(json.dumps(results,indent=2)+'\n')
