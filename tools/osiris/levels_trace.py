"""Rebuild displacement observations for the matched window test in issue 26.

The public algorithm and inputs are identified in levels_plan.json. This script only
uses the two original Umbra SICD images. Optional negative and positive controls
follow the published constructions. Image arrays are never part of a public result.
"""
from __future__ import annotations
import argparse,hashlib,json,os,time
from pathlib import Path
from collections import OrderedDict
import numpy as np
from scipy.ndimage import uniform_filter1d

HERE=Path(__file__).resolve().parent
RULE='f5df691da1aa780acd7624dfc0d4f0baa9f9f9ab53293c844684ef47becb8270'
DAYS=('02-07','03-08')
CASES=('osiris','desert','planted','noise')
ORIGINS={'osiris':(29.975406,31.135597,120),'desert':(29.9625,31.1235,74)}
RING=np.array([(0,0),(0,48),(34,34),(-34,34),(0,-48),(34,-34),(-34,-34)])
SPAN=1024
LINES=149
K=295
DIV=175


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def digest_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def checked_plan():
    p=HERE/'levels_plan.json'
    assert sha(p)==RULE
    return json.loads(p.read_text())


def store(p,a):
    v=json.dumps(a,sort_keys=True,indent=1,allow_nan=False)+'\n'
    if p.exists():
        assert p.read_text()==v,p.name
    else:
        with p.open('x') as f:f.write(v)


def save(path,**arrays):
    tmp=path.with_suffix('.writing')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        with np.load(path,allow_pickle=False) as other:
            assert set(other)==set(arrays) and all(np.array_equal(a,other[k]) for k,a in arrays.items())
        tmp.unlink()
    else:
        os.replace(tmp,path)


def locate(meta,region):
    # use the single reference height of Test P to isolate the search window change.
    from sarpy.geometry.point_projection import ground_to_image_geo
    lat,lon,at=ORIGINS[region]
    theta=np.deg2rad(102.45)
    cross,forward=np.meshgrid(np.arange(-4.,5.,2.),np.arange(LINES)-at,indexing='ij')
    y=forward*np.cos(theta)+cross*np.sin(theta)
    x=forward*np.sin(theta)-cross*np.cos(theta)
    llh=np.stack([lat+y/110860.,lon+x/(111320.*np.cos(np.deg2rad(lat))),
                  np.full_like(x,meta.GeoData.SCP.LLH.HAE)],axis=-1)
    result=[]
    for line in llh:
        px,err,it=ground_to_image_geo(line,meta)
        assert np.isfinite(px).all()
        result.append(px)
    return np.array(result)


def extraction(reader,region):
    m=reader.sicd_meta
    xy=locate(m,region)
    size=np.array([m.ImageData.NumRows,m.ImageData.NumCols])
    origin=np.minimum(np.maximum(np.rint(xy[2].mean(axis=0)).astype(int)-SPAN//2,0),size-SPAN)
    r,w=origin
    arr=np.asarray(reader[r:r+SPAN,w:w+SPAN],dtype=np.complex64)
    assert np.isfinite(arr).all() and arr.shape==(SPAN,SPAN)
    return arr,(xy-origin).astype(np.float32),origin.tolist()


def matched_noise(arr):
    rng=np.random.default_rng(0)
    x=np.sqrt((np.abs(np.fft.fft(arr,axis=1))**2).mean(axis=0))
    y=np.sqrt((np.abs(np.fft.fft(arr,axis=0))**2).mean(axis=1))
    white=rng.standard_normal(arr.shape)+1j*rng.standard_normal(arr.shape)
    return np.fft.ifft2(np.fft.fft2(white)*y[:,None]*x).astype(np.complex64)


def support(arr):
    a=np.fft.fft(arr,axis=1)
    power=uniform_filter1d((np.abs(a)**2).mean(axis=0),15,mode='wrap')
    moment=(power*np.exp((2j*np.pi/len(power))*np.arange(len(power)))).sum()
    k=round((np.angle(moment)%(2*np.pi))*len(power)/(2*np.pi))
    slide=len(power)//2-k
    power=np.roll(power,slide)
    valid=np.flatnonzero(power>.1*np.median(power[power>np.median(power)]))
    width=int(np.ptp(valid)+1)
    n=width//2
    gap=max(1,round(.0226*width))
    step=(width-n-gap)/(K-1)
    ix=np.array([int(valid.min())+round(i*step) for i in range(K)])
    assert ix[-1]+gap+n==int(valid.max())+1
    return np.roll(a,slide,axis=1),ix,n,gap,int(slide)


def imprint(after,xy,k):
    r,x=np.rint(xy[2,60]).astype(int)
    phase=[2*np.pi*(m*12./50.)*k/DIV for m in (10,22,33)]
    dr=.25*sum(np.sin(t) for t in phase)
    dc=.50*sum(np.cos(t) for t in phase)
    vel=np.fft.fftfreq(64)
    rot=np.exp(-2j*np.pi*(dr*vel[:,None]+dc*vel))
    a=after[r-32:r+32,x-32:x+32]
    a[:]=np.fft.ifft2(np.fft.fft2(a)*rot)


def subpixel(a,b,c):
    den=a-2*b+c
    return np.divide(.5*(a-c),den,where=np.abs(den)>1.e-12,out=np.zeros_like(a))


def sample_index(xy):
    p=xy.reshape(-1,2)
    # Integer offsets may add at a higher precision. The stated method rounds once after adding the flanks.
    full=np.array([np.rint(p if j==0 else p+v).astype(int) for j,v in enumerate(RING)])
    pts,idx=np.unique(full.reshape(-1,2),axis=0,return_inverse=True)
    assert np.all(pts>=(16,12)) and np.all(pts<=(SPAN-16,SPAN-12)),(pts.min(0),pts.max(0))
    rr=pts[:,0,None,None]+np.arange(-16,16)[None,:,None]
    cc=pts[:,1,None,None]+np.arange(-12,12)[None,None,:]
    return rr,cc,idx.reshape(7,-1),pts


def peak(a,b,rr,cc,check):
    left=a[rr,cc]
    right=b[rr,cc]
    z=np.fft.fft2(right)*np.conj(np.fft.fft2(left))
    cov=np.abs(np.fft.ifft2(z))
    lo=np.arange(-4,5)
    choice=cov[:,lo[:,None],lo].reshape(len(rr),81).argmax(1)
    i=np.arange(len(rr))
    y=choice//9-4
    x=choice%9-4
    h=cov[i,y,x]
    offsets=np.column_stack((y+subpixel(cov[i,y-1,x],h,cov[i,y+1,x]),
                             x+subpixel(cov[i,y,x-1],h,cov[i,y,x+1])))
    if check:
        for j in (0,len(rr)//2,len(rr)-1):
            # Independent spatial-domain correlation on a wider stencil for a small set.
            q=right[j].astype(np.complex128)
            r=left[j].astype(np.complex128)
            scores=np.array([[abs(np.vdot(np.roll(r,(yy,xx),(0,1)),q)) for xx in range(-5,6)] for yy in range(-5,6)])
            u,v=np.unravel_index(scores[1:10,1:10].argmax(),(9,9))
            u+=1
            v+=1
            calc=np.array([u-5+subpixel(*scores[u-1:u+2,v]),v-5+subpixel(*scores[u,v-1:v+2])])
            check['samples']+=1
            check['mismatch']+=int((u-5,v-5)!=(y[j],x[j]))
            check['max_abs_px']=max(check['max_abs_px'],float(np.max(abs(calc-offsets[j]))))
    return offsets

def track(arr,xy,spacing,planted,dest,idata,pilot=False):
    spec,ix,n,gap,slide=support(arr)
    width=np.hanning(n).astype(np.float32)
    rr,cc,lookup,pts=sample_index(xy)
    forward=[int(k) for k in ix]
    cache=OrderedDict()

    def band(j):
        if j not in cache:
            out=np.zeros_like(spec)
            out[:,j:j+n]=spec[:,j:j+n]*width
            cache[j]=np.fft.ifft(out,axis=1).astype(np.complex64)
            if len(cache)>10:
                cache.popitem(last=False)
        return cache[j]
    checkpoint=dest.parent/(dest.stem+'_parts')
    runid=dict(**idata,script=sha(Path(__file__)),pixels=digest_array(pts),image=digest_array(arr),
         temporal_steps=len(set(forward)),patches=len(pts),bandwidth=n,gap=gap,roll=slide,start=forward[0],
         spacing=spacing,addresses=int(lookup.size),planted=planted)
    print(dest.stem,runid['patches'],n,gap,slide,runid['temporal_steps'],flush=True)
    if not pilot:
        checkpoint.mkdir(exist_ok=True)
        store(checkpoint/'run.json',runid)
    chunks=[]
    t0=time.monotonic()
    checks=[]
    for start in range(0,K,20):
        part=checkpoint/('%03d.npz'%start)
        if not pilot and part.is_file():
            with np.load(part,allow_pickle=False) as units:
                chunks.append(units['q'])
                checks.append(json.loads(str(units['check'])))
            continue
        check=dict(samples=0,mismatch=0,max_abs_px=0.)
        stack=[]
        for i in ([0,147,294] if pilot else range(start,min(start+20,K))):
            left=band(forward[i])
            right=band(forward[i]+gap)
            if planted:
                right=right.copy()
                imprint(right,xy,i)
            shift=peak(left,right,rr,cc,check if (pilot or i==start) else None)[lookup]
            ctr=.5*(np.median(shift[1:4],axis=0)+np.median(shift[4:7],axis=0))
            stack.append((shift[0]-ctr).astype(np.float32))
        vec=np.stack(stack,axis=1)
        vec[...,0]*=spacing[0]
        vec[...,1]*=spacing[1]
        assert np.isfinite(vec).all()
        if pilot:
            print(check,vec.shape,float(abs(vec).max()),round(time.monotonic()-t0,2),flush=True)
            return
        save(part,q=vec,check=json.dumps(check))
        chunks.append(vec)
        checks.append(check)
        print(dest.stem,start+len(stack),round(time.monotonic()-t0,2),flush=True)
    q=np.concatenate(chunks,axis=1).reshape(5,LINES,K,2)
    save(dest,q=q,xy=xy)
    store(dest.with_suffix('.json'),dict(**runid,output=sha(dest),q=digest_array(q),spot_checks=checks))


def build(args):
    import sarpy
    from sarpy.io.complex.converter import open_complex
    plan=checked_plan()
    args.work.mkdir(exist_ok=True,parents=True)
    for day in args.days:
        name=next(k for k in plan['sha256'] if k.startswith('2023-'+day))
        p=args.scenes/name
        assert sha(p)==plan['sha256'][name]
        reader=open_complex(str(p))
        try:
            m=reader.sicd_meta
            scale=[float(m.Grid.Row.SS),float(m.Grid.Col.SS)]
            for label in args.conditions:
                area='osiris' if label in ('osiris','noise') else 'desert'
                data,px,origin=extraction(reader,area)
                if label=='noise':
                    data=matched_noise(data)
                record=dict(plan=RULE,scene=name,input_sha256=plan['sha256'][name],case=label,
                            origin=origin,scene_hae_m=float(m.GeoData.SCP.LLH.HAE),
                            sarpy=sarpy.__version__,numpy=np.__version__,xy=digest_array(px))
                path=args.work/(day+'_'+label+'.npz')
                track(data,px,scale,label=='planted',path,record,args.pilot)
        finally:
            reader.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--days',nargs='+',choices=DAYS,default=DAYS)
    p.add_argument('--conditions',nargs='+',choices=CASES,default=CASES)
    p.add_argument('--pilot',action='store_true')
    build(p.parse_args())

