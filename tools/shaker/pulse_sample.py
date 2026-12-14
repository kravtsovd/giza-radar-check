"""Verified small CPHD intervals for the single-tone ground controls.
Source XML and pulse metadata: --index holds public Umbra URLs, antenna geometry and lengths.
https://registry.opendata.aws/umbra-open-data/
"""
from pathlib import Path
import numpy as np
import argparse,hashlib,requests,json,os,time
from fetch import HERE,sha,read,dump,meta

def checked(path,content):
    if path.exists():assert sha(path.read_bytes())==sha(content)
    else:
        tmp=path.with_suffix(path.suffix+'.partial')
        tmp.write_bytes(content)
        os.replace(tmp,path)
    return sha(content)

# the open catalog includes multiple processing generations. Do not mix pulse and image releases.
def get(client,h,first,n):
    assert h['url'].startswith('https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/task-data/')
    for trial in range(5):
        try:
            with client.get(h['url'],headers={'Range':f'bytes={first}-{first+n-1}','If-Match':'"'+h['etag']+'"'},timeout=(8,60),stream=True)as r:
                assert r.status_code==206,r.status_code
                assert r.headers['Content-Range']==f'bytes {first}-{first+n-1}/{h["total_bytes"]}'
                assert r.headers['ETag'].strip('"')==h['etag']
                a=r.content
                assert len(a)==n
                return a
        except (requests.RequestException,AssertionError):
            if trial>=4:raise
            time.sleep(2**trial)

def identity(f,d,index,i,client):
    x=next(k for k in read(index) if k['id']==i)
    h=x['cphd']
    assert h['signal_array_format']=='CF8' and h['num_channels']==1 and h['domain']=='FX' and int(h['global_sgn'])==-1
    assert h['vector_bytes']==376
    xml=(d/f't{i}.xml').read_bytes()
    assert sha(xml)==x['sicd_xml_sha256']
    z=meta(xml)
    y=h['block_offsets_and_sizes']
    first=y['SIGNAL_BLOCK_BYTE_OFFSET']
    header=f/f'header{i}.bin'
    stamp=header.with_suffix('.sha256')
    if not header.exists():
        a=get(client,h,0,first)
        assert sha(a[:32768])==h['reads'][0]['sha256']
        checked(header,a)
        checked(stamp,(sha(a)+'\n').encode())
    assert sha(header.read_bytes())==stamp.read_text().strip()
    n,m=[h['channel'][q] for q in ('NumVectors','NumSamples')]
    assert n*m*8+first==h['total_bytes']
    p=np.memmap(header,dtype='>f8',mode='r',shape=(n,47),offset=y['PVP_BLOCK_BYTE_OFFSET'])
    for q in h['rows']:
        row=p[q['zero_based_vector']]
        assert row[0]==q['tx_s'] and row[15]==q['rx_s']
        np.testing.assert_array_equal(row[1:4],q['TxPos'])
    t=(p[:,0]+p[:,15])*.5+h['epoch_minus_sicd_s']
    assert np.all(np.diff(t)>0)
    valid=p[:,45].view('>i8')==1
    theta=np.polynomial.polynomial.polyval(t,z['pfa'])
    az=z['Grid/Row/KCtr']*np.tan(theta)
    mask=valid&(az>z['PFA/Kaz1'])&(az<z['PFA/Kaz2'])&(t>=z['ImageFormation/TStartProc'])&(t<=z['ImageFormation/TEndProc'])
    return h,p,t,np.flatnonzero(mask),first,m,z

def picks(allowed,n,seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    return np.array([int(rng.choice(a)) for a in np.array_split(allowed,n)])

def fetch(folder,d,index,test,count,seed):
    with requests.Session()as client:
        h,p,t,ok,base,m,z=identity(folder,d,index,test,client)
        print(test,'eligible',len(ok),t[ok[0]],t[ok[-1]],'step',np.min(p[ok,44]),np.max(p[ok,44]),'range',np.ptp(p[ok,43]),flush=True)
        if count<=0:return
        ids=picks(ok,count,seed)
        w=folder/f't{test}'
        w.mkdir(exist_ok=True)
        log=w/'verified.json'
        records=read(log) if log.exists() else {}
        start=time.monotonic()
        new=0
        for slot,k in enumerate(ids):
            key=str(k)
            path=w/(key+'.bin')
            a=int(base+k*8*m)
            if path.exists() and key in records:
                assert records[key]==[a,m*8,sha(path.read_bytes())]
            else:
                raw=get(client,h,a,m*8)
                assert np.isfinite(np.frombuffer(raw,dtype='>c8')).all()
                digest=checked(path,raw)
                records[key]=[a,len(raw),digest]
                new+=1
                if new%8==1:dump(log,records)
            if (slot+1)%64==0 or slot+1==count or slot==0:
                dump(log,records)
                print(test,slot+1,count,new,round(time.monotonic()-start,2),flush=True)
        dump(folder/f'fetch{test}_{seed}_{count}.json',dict(url=h['url'],etag=h['etag'],header_sha256=sha((folder/f'header{test}.bin').read_bytes()),
            source_xml_sha256=h['source_sha256_xml'],num_rows=len(p),m=m,test=test,n=count,seed=seed,
            allowed=len(ok),eligible_endpoints_s=t[ok[[0,-1]]],order=ids,records={str(k):records[str(k)] for k in ids}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('folder','sicd','index'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tests',type=int,nargs='+',required=True)
    p.add_argument('--count',type=int,default=512)
    p.add_argument('--seed',type=int,default=130147)
    a=p.parse_args()
    a.folder.mkdir(exist_ok=True,parents=True)
    for i in a.tests:fetch(a.folder,a.sicd,a.index,i,a.count,a.seed)

