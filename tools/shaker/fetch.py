"""Read the public SICDs for five published shaker acquisitions. Fetch only the chip and its source metadata."""
# the published scene center time in a filename can differ from the processing interval.
import argparse, datetime, hashlib, json, time
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import requests
from scipy.fft import next_fast_len

HERE=Path(__file__).resolve().parent
def sha(b): return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,y):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(y,indent=2,allow_nan=False,default=lambda v:v.tolist())+'\n')
    tmp.replace(p)

def meta(xml):
    root=ET.fromstring(xml)
    for e in root.iter():
        e.tag=e.tag.split('}')[-1]
    assert root.findtext('ImageFormation/ImageFormAlgo')=='PFA'
    assert root.findtext('ImageData/PixelType')=='RE32F_IM32F'
    assert root.findtext('Grid/Type')=='RGAZIM'
    for dim in ('Row','Col'):
        assert int(root.findtext('Grid/'+dim+'/Sgn'))==-1
        assert int(root.findtext('ImageData/First'+dim))==0
    tags=['Grid/Row/SS','Grid/Col/SS','Grid/Row/KCtr','Grid/Col/KCtr','PFA/Kaz1','PFA/Kaz2','PFA/Krg1','PFA/Krg2',
          'ImageFormation/TStartProc','ImageFormation/TEndProc','Timeline/CollectDuration']
    z={p:float(root.findtext(p)) for p in tags}
    for d in ('NumRows','NumCols'):z[d]=int(root.findtext('ImageData/'+d))
    ang=root.find('PFA/PolarAngPoly')
    coef=np.zeros(max(int(a.attrib['exponent1']) for a in ang)+1)
    for a in ang:coef[int(a.attrib['exponent1'])]=float(a.text)
    z['pfa']=coef
    z['time_start']=root.findtext('Timeline/CollectStart')
    return z

def header(url,n,s):
    def get(a,b):
        for attempt in range(4):
            try:
                with s.get(url,headers={'Range':f'bytes={a}-{b-1}'},timeout=(12,80),stream=True) as r:
                    if r.status_code!=206:raise IOError('unexpected status '+str(r.status_code))
                    if r.headers.get('Content-Range')!=f'bytes {a}-{b-1}/{n}':raise IOError('range mismatch')
                    if len(r.content)!=b-a:raise IOError('short read')
                    return r.content,r.headers.get('ETag','')
            except (requests.RequestException,IOError):
                if attempt==3:raise
                time.sleep(2**attempt)
    h,tag=get(0,8192)
    assert h.startswith(b'NITF02.10') and int(h[360:363]) in (1,2) and int(h[342:354])==n
    offset=int(h[354:360])+int(h[363:369])
    tail,t=get(n-262144,n)
    assert t==tag
    xml=tail[tail.index(b'<SICD '):tail.index(b'</SICD>')+7]
    z=meta(xml)
    sizes=[int(h[369+16*i:379+16*i]) for i in range(int(h[360:363]))]
    assert sum(sizes)==8*z['NumRows']*z['NumCols']
    assert all(v%(8*z['NumCols'])==0 for v in sizes)
    z['first_segment_rows']=sizes[0]//(8*z['NumCols'])
    return get,tag,xml,z,offset

def bounds(row,z):
    ss=np.array([z['Grid/Row/SS'],z['Grid/Col/SS']])
    # Fit a 48 m sensor-plane reference circle plus the native FFT margins. Keep the earlier crop in full for a byte-for-byte check.
    delta=np.ceil(48/ss).astype(int)+[148,660]
    pt=np.array(row['candidate_row_col'])
    old=np.array(row['prior_crop_origin'])
    a=np.minimum(pt-delta,old)
    b=np.maximum(pt+delta+1,old+row['prior_crop_shape'])
    shape=np.array([next_fast_len(int(u)) for u in (b-a)])
    assert a.min()>=0 and np.all(a+shape<=[z['NumRows'],z['NumCols']])
    return a,shape

def check(arr,row,lo):
    r,c=np.array(row['prior_crop_origin'])-lo
    nr,nc=row['prior_crop_shape']
    old=arr[r:r+nr,c:c+nc]
    assert old.shape==(nr,nc)
    assert sha(old.astype('>c8').tobytes())==row['prior_chip_hash_be']
    mag=abs(arr[tuple(np.array(row['candidate_row_col'])-lo)])
    assert abs(mag-row['candidate_magnitude'])<=1e-5*mag

def collect(row,folder,headers_only=False):
    t=row['test']
    folder.mkdir(parents=True,exist_ok=True)
    y=folder/f't{t}.xml'
    p=folder/f't{t}.npy'
    j=folder/f't{t}.json'
    if j.exists() and p.exists() and y.exists():
        v=read(j)
        if sha(p.read_bytes())==v['chip_sha256'] and sha(y.read_bytes())==row['xml_sha256']:
            check(np.load(p,allow_pickle=False),row,np.array(v['origin']))
            return
    with requests.Session() as s:
        get,tag,xml,z,offset=header(row['url'],row['bytes'],s)
        if sha(xml)!=row['xml_sha256']:
            raise ValueError('The embedded XML differs from the archived identity for test '+str(t))
        lo,shape=bounds(row,z)
        nr,nc=shape
        assert lo[0]+nr<=z['first_segment_rows']
        print(t,'header confirmed',lo,shape,z['time_start'],flush=True)
        if headers_only:return
        y.write_bytes(xml)
        width=z['NumCols']
        arr=np.empty(shape,dtype='<c8')
        # Adjacent rows in a single range avoid thousands of separate requests. Limit each range to about 6 MiB.
        band=max(1,(6*1024*1024)//(width*8))
        total=0
        for i in range(0,nr,band):
            count=min(band,nr-i)
            a=offset+8*((lo[0]+i)*width+lo[1])
            b=a+8*((count-1)*width+nc)
            raw,etag=get(a,b)
            assert etag==tag
            q=np.ndarray((count,nc),dtype='>c8',buffer=raw,strides=(width*8,8))
            arr[i:i+count,:]=q
            total+=len(raw)
        check(arr,row,lo)
        np.save(p,arr,allow_pickle=False)
        dump(j,dict(test=t,url=row['url'],etag=tag,data_offset=offset,origin=lo,shape=shape,source_ranges_bytes=total,
            chip_sha256=sha(p.read_bytes()),full_prior_chip_matched=True,xml_sha256=sha(xml),
            received_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        print(t,'matched previous chip',total,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--headers-only',action='store_true')
    p.add_argument('--tests',nargs='+',type=int,default=[2,3,5,8,9])
    a=p.parse_args()
    for row in read(HERE/'sources.json')['scenes']:
        if row['test'] in a.tests:collect(row,a.folder,a.headers_only)

