"""Check every named SICD from the four specified dates, including the known pass.
Public S3 inventory from bridge_bucket.py. Read only a bounded NITF trailer.
"""
from bridge_bucket import Path,HOST,DATES,ET,requests,datetime,argparse,dump,sha,time
from fetch import read
from urllib.parse import quote
import numpy as np


def inspect(client,key):
    # key time and acquisition start need not coincide. Use the actual per-image metadata.
    u=HOST+quote(key,safe='/')
    for n in (65536,262144,1048576):
        for j in range(4):
            try:
                with client.get(u,headers={'Range':f'bytes=-{n}'},timeout=(12,40),stream=True) as r:
                    if r.status_code!=206:raise IOError('Unexpected HTTP status')
                    tail=r.content
                    assert len(tail)==n
                    break
            except (requests.RequestException,IOError):
                if j==3:raise
                time.sleep(1+j)
        if b'<SICD ' in tail:break
    start=tail.index(b'<SICD ')
    payload=tail[start:tail.index(b'</SICD>',start)+7]
    root=ET.fromstring(payload)
    for k in root.iter():k.tag=k.tag.split('}')[-1]
    def vec(path):
        return np.array([float(q.text) for q in root.find(path)])
    loc=vec('GeoData/SCP/LLH')[:2]
    corners=np.array([[float(e.text) for e in node][:2] for node in root.find('GeoData/ImageCorners')])
    a,b=corners.min(axis=0),corners.max(axis=0)
    target=np.array([55.855,-4.255])
    near=bool(np.all((target>=a-.1)&(target<=b+.1)))
    return dict(key=key,xml_sha=sha(payload),start=root.findtext('Timeline/CollectStart'),platform=root.findtext('CollectionInfo/CollectorName'),
        distance_km=float(root.findtext('SCPCOA/SlantRange'))/1000.,incidence_deg=float(root.findtext('SCPCOA/IncidenceAng')),
        lat_lon=loc,within_box_padding_0_1_deg=near,seconds=float(root.findtext('Timeline/CollectDuration')))


def run(folder):
    p=read(folder/'bridge_bucket.json')
    dest=folder/'bridge_catalog.json'
    keys=sorted(set(q for r in p['groups'].values() for a in r['records'].values() for q in a['sicd']))
    saved=read(dest)['checks'] if dest.exists() else {}
    assert not (set(saved)-set(keys))
    with requests.Session() as client:
        for i,k in enumerate(keys):
            if k in saved:continue
            rec=inspect(client,k)
            saved[k]=rec
            if rec['within_box_padding_0_1_deg']:print('candidate',rec,flush=True)
            if (i+1)%20==0:print('read',i+1,len(keys),flush=True)
            dump(dest,dict(root=HOST,inventory=sha((folder/'bridge_bucket.json').read_bytes()),
                         dates=DATES,finished=len(saved)==len(keys),checks=saved))
    print('searched',len(keys),'matches',sum(q['within_box_padding_0_1_deg'] for q in saved.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    o=parser.parse_args()
    run(o.folder)

