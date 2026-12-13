"""Read the metadata of bridge scenes in the four-date audit.
Sources https://registry.opendata.aws/umbra-open-data/ and bridge_catalog.json.
"""
from pathlib import Path
from urllib.parse import quote
import numpy as np
import xml.etree.ElementTree as ET
from bridge_bucket import HOST,requests,sha,dump,argparse,time
from fetch import read,meta


def selected(folder):
    rows=read(folder/'bridge_catalog.json')
    assert rows['finished']
    keep=[v for v in rows['checks'].values() if v['within_box_padding_0_1_deg']]
    return {e['start'][8:10]+e['start'][11:13]+e['start'][14:16]+'U'+e['platform'][-2:]:e
            for e in sorted(keep,key=lambda e:e['start'])}


def fetch_part(session,url,start,end=None):
    # bound all public reads and verify offsets before interpreting the NITF pixels.
    for i in range(4):
        try:
            scope=f'bytes={start}-{end-1}' if end is not None else f'bytes=-{start}'
            with session.get(url,headers={'Range':scope},stream=True,timeout=(12,70)) as r:
                if r.status_code!=206:raise IOError('Range response '+str(r.status_code))
                cr=r.headers['Content-Range']
                n=int(cr.split('/')[-1])
                left,right=(start,end) if end is not None else (n-start,n)
                assert cr==f'bytes {left}-{right-1}/{n}'
                data=r.content
                assert len(data)==right-left
                return data,n,r.headers['ETag']
        except (IOError,requests.RequestException):
            if i==3:raise
            time.sleep(1+i)


def getmeta(c,row,out):
    url=HOST+quote(row['key'],safe='/')
    b,n,tag=fetch_part(c,url,0,8192)
    assert b.startswith(b'NITF02.10') and int(b[342:354])==n
    segments=int(b[360:363])
    hlen=int(b[354:360])
    lengths=[]
    offset=hlen
    for i in range(segments):
        h=int(b[363+i*16:369+i*16])
        m=int(b[369+i*16:379+i*16])
        lengths.append([offset+h,m])
        offset+=h+m
    tail,n2,t=fetch_part(c,url,262144)
    assert (n2,t)==(n,tag)
    xml=tail[tail.index(b'<SICD '):tail.index(b'</SICD>')+7]
    assert sha(xml)==row['xml_sha']
    z=meta(xml)
    nr,nc=z['NumRows'],z['NumCols']
    assert sum(m for _,m in lengths)==nr*nc*8
    root=ET.fromstring(xml)
    for e in root.iter():e.tag=e.tag.split('}')[-1]
    enu=lambda q:np.array([float(v.text) for v in root.find(q)])
    ext=dict(azimuth=float(root.findtext('SCPCOA/AzimAng')),incidence=float(root.findtext('SCPCOA/IncidenceAng')),
             heading=float(root.findtext('SCPCOA/DopplerConeAng')),reference=enu('ImageData/SCPPixel'),
             center=enu('GeoData/SCP/LLH'),ecf=enu('GeoData/SCP/ECF'),row=enu('Grid/Row/UVectECF'),col=enu('Grid/Col/UVectECF'))
    assert all(m%(nc*8)==0 for _,m in lengths)
    result=dict(start=z['time_start'],source=url,sha256=row['xml_sha'],length=n,segments=lengths,metadata=z,geometry=ext)
    out.mkdir(exist_ok=True)
    (out/'sicd.xml').write_bytes(xml)
    dump(out/'scene.json',result)
    return result


def prepare(d):
    folder=d/'crossing'
    folder.mkdir(exist_ok=True)
    index={}
    with requests.Session() as c:
        for key,row in selected(d).items():
            out=folder/key
            scene=out/'scene.json'
            if scene.exists():
                result=read(scene)
                assert row['xml_sha']==result['sha256']==sha((out/'sicd.xml').read_bytes())
            else:
                result=getmeta(c,row,out)
            g=result['geometry']
            z=result['metadata']
            print(key,[z['NumRows'],z['NumCols']],np.round([g['azimuth'],g['incidence'],g['heading'],z['Grid/Row/SS'],z['Grid/Col/SS'],g['center'][2],
                 z['ImageFormation/TStartProc'],z['ImageFormation/TEndProc']],4),flush=True)
            index[key]=result
    dump(d/'bridge_passes.json',index)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    o=p.parse_args()
    prepare(o.folder)

