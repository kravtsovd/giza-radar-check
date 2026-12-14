"""Acquire the same 513 SICD rows and extended wave records for three fixed dates.
https://github.com/kravtsovd/giza-radar-check/issues/41
No radar samples are bundled. Use the public coordinates, row bounds, timestamps, and checksums in the output.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
import json,numpy as np,time,hashlib,argparse
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry
from datetime import datetime
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/41'
INDEX=Path(__file__).resolve().parent/'views/ref158/evidence.json'
XYZ=['xyzFlagPrimary','xyzFlagSecondary','xyzXDisplacement','xyzYDisplacement','xyzZDisplacement']
START,RATE,DELAY=1659715200,1.28,133.3
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,q):
    p.write_text(json.dumps(q,indent=1,allow_nan=False)+'\n')
def read(p):
    return json.loads(p.read_bytes())

def get(session,url,p,headers,limits=None,rate=6):
    # identify an object with its version before accepting any of its disjoint rows.
    if not p.exists():
        for attempt in range(4):
            try:
                start=time.monotonic()
                with session.get(url,headers=headers,timeout=(12,45),stream=True)as resp:
                    if limits:
                        lo,hi,total=limits
                        assert resp.status_code==206 and resp.headers['Content-Range']==f'bytes {lo}-{hi}/{total}'
                        assert resp.headers['ETag']==headers['If-Match']
                    else:
                        assert resp.ok and int(resp.headers.get('Content-Length',0))<500000
                    b=resp.content
                if limits:assert len(b)==hi-lo+1
                else:assert len(b)<500000 and b'xyzZDisplacement'in b
                tmp=p.with_suffix('.part')
                tmp.write_bytes(b)
                tmp.replace(p)
                time.sleep(max(.0,len(b)/(rate*1.e6)-(time.monotonic()-start)))
                break
            except requests.RequestException:
                if attempt==3:raise
                time.sleep(attempt+2)
    v=p.read_bytes()
    if limits:assert len(v)==limits[1]-limits[0]+1
    return v

def clock(case):
    return datetime.fromisoformat(case['sicd_start_utc'].replace('Z','+00:00')).timestamp()

def ground(session,case,path):
    t=clock(case)
    count=case['sample_count']
    a,b=case['first_index']-480,case['last_index']+480
    url=case['obs']['url'].split('?')[0]+'?'+','.join(f'{field}%5B{a}:1:{b}%5D'for field in XYZ)
    raw=get(session,url,path/'wave.txt',{})
    s=raw.decode()
    lines=s.splitlines()
    record={}
    for n in XYZ:
        j=next(j for j,l in enumerate(lines)if l.startswith(n+',')or l.startswith(n+'['))
        # CDIP's ASCII data block follows its variable name and a dimension count.
        v=np.fromstring(lines[j+1].strip().strip(','),sep=',')
        assert len(v)==b-a+1,(n,len(v),b-a+1)
        np.testing.assert_allclose(v[480:480+count],case['seq'][n],atol=1e-7,rtol=0.)
        record[n]=v.tolist()
    assert np.all(abs(np.array([record[n]for n in XYZ[2:]]))<10.)
    dt=np.arange(a,b+1)/RATE-(t-START)-DELAY
    assert abs(dt[480]-case['start_offset_seconds'])<4.e-6
    return dict(url=url,sha256=sha(raw),first=a,last=b,dt0=float(dt[0]),seq=record,
        flags={k:dict(zip(*[list(map(int,u))for u in np.unique(record[k],return_counts=True)]))for k in XYZ[:2]})
def scene(session,case,path,metadata):
    year=case['scene'].split('_')[-2][:8]
    folder=path/year
    folder.mkdir(parents=True,exist_ok=True)
    src=case['public_ranges']['SICD']
    etag=src['etag']
    url=src['url']
    total=int(src['content_range'].split('/')[-1])
    def piece(lo,hi,name):
        headers={'If-Match':etag,'Range':f'bytes={lo}-{hi}'}
        return get(session,url,folder/name,headers,(lo,hi,total))
    hdr=piece(0,1088,'head.bin')
    assert hdr[:9]==b'NITF02.10' and sha(hdr[:1024])==src['sha256']
    assert hdr[354:369]==b'000417001000672' and int(hdr[342:354])==total
    assert b'NC2  I     N   0  Q     N   00P000100010000000016'in hdr
    end=piece(total-65536,total-1,'tail.bin')
    assert sha(end)==case['sicd']['xml_range']['sha256']
    xml=end[end.index(b'<SICD '):end.index(b'</SICD>')+7]
    root=ET.fromstring(xml)
    for elem in root.iter():elem.tag=elem.tag.split('}')[-1]
    assert root.findtext('ImageFormation/ImageFormAlgo')=='PFA'
    assert root.findtext('PFA/STDeskew/Applied')=='false'
    assert root.findtext('ImageData/PixelType')=='RE16I_IM16I'
    height,width=[int(root.findtext('ImageData/Num'+n))for n in ('Rows','Cols')]
    assert height*width*4==int(hdr[369:379])
    rc=np.mean(case['static_projection']['nominal_rc'],axis=0)
    first=int(round(rc[0]))-256
    assert 0<=first and first+513<=height
    wave=ground(session,case,folder)
    print('ground',year,wave['flags'],flush=True)
    rows=[]
    if not metadata:
        for j in range(0,513,57):
            lo=1089+(first+j)*4*width
            hi=lo+57*4*width-1
            name=f'part{j:03d}.bin'
            raw=piece(lo,hi,name)
            rows.append(dict(name=name,start=lo,length=len(raw),sha256=sha(raw)))
            print(year,j+57,'rows',flush=True)
    return dict(source=case['scene'],url=url,bytes=total,etag=etag,header_sha256=sha(hdr),xml_sha256=sha(xml),
       tail_sha256=sha(end),row_zero=first,width=width,rc=rc.tolist(),wave=wave,pieces=rows)

def main(args):
    stamp=dict(plan=PLAN,index_hash=sha(args.index.read_bytes()),
          station='CDIP 433p1 deployment 12. Data provided by CDIP, Scripps Institution of Oceanography, UC San Diego. See https://cdip.ucsd.edu/a/documents/terms.html',
          conditions='Capella open data. Source and version attached to every scene. See https://support.capellaspace.com/how-do-i-access-capellas-open-data',
          dates={})
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=.8,status_forcelist=[429,500,502,503,504])))
    for case in read(args.index)['duck']['cases']:
        day=case['scene'].split('_')[-2][:8]
        stamp['dates'][day]=scene(session,case,args.folder,args.metadata)
    save(args.out,stamp)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--metadata',action='store_true')
    main(p.parse_args())
