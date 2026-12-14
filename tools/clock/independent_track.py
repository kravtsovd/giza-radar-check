"""Complex shifts of 128 by 128 support patches, then 24 by 32 cores.
Source: Piramidi at the commit linked in independent_plan.json, lines 2597-2646 and 2820-2883.
The CPU calculation uses a full 150 by 150 subpixel grid and double precision for the correlation.
"""
import numpy as np
from scipy import fft
from functools import lru_cache
from pathlib import Path
import argparse
import json
import time
import independent_image as bp
import independent_locations as loc

SOURCES=bp.FILES+('independent_locations.py','independent_survey_plan.json','independent_track.py')
BATCH=24


@lru_cache(None)
def kernel(w):
    f=2j*np.pi*np.fft.fftfreq(w)
    return np.exp(np.arange(-75,75)[:,None]*.01*f),f


def displace(spec,d):
    a=np.exp(-d[:,0,None]*kernel(spec.shape[1])[1])
    r=np.exp(-d[:,1,None]*kernel(spec.shape[2])[1])
    return fft.ifft2(spec*a[:,:,None]*r[:,None,:],workers=1,overwrite_x=True)


def peak(F,G):
    cross=F*G.conj()
    count,h,w=cross.shape
    where=np.argmax(abs(fft.ifft2(cross,workers=1)).reshape((count,-1)),axis=1)
    integer=np.column_stack((where//w,where%w))
    size=np.array([h,w])
    integer-=size*(integer>size//2)
    ka,fa=kernel(h)
    kr,fr=kernel(w)
    # the centered DFT differs from the port by a unit phase. Only magnitude selects a peak.
    if np.any(integer):
        phase=np.exp(integer[:,:1]*fa)[:,:,None]*np.exp(integer[:,1:]*fr)[:,None,:]
        cross*=phase
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        v=abs((ka@cross)@kr.T)
    assert np.isfinite(v).all()
    k=np.argmax(v.reshape(count,-1),axis=1)
    off=np.column_stack([k//150,k%150])-75
    return integer+.01*off


def register(a,b):
    assert a.shape==b.shape and a.shape[1:]==(128,128)
    a=np.asarray(a,complex);b=np.asarray(b,complex)
    fa=fft.fft2(a,workers=1);fb=fft.fft2(b,workers=1)
    d=peak(fa,fb)
    c=displace(fb,d)
    core=(slice(None),slice(52,76),slice(48,80))
    dr=peak(fft.fft2(a[core],workers=1),fft.fft2(c[core],workers=1))
    mag=abs(np.sum(a.conj()*b,axis=(1,2)))
    coh=mag/np.sqrt(np.sum(abs(a)**2,axis=(1,2))*np.sum(abs(b)**2,axis=(1,2)))
    assert np.max(coh)<1+1e-8
    return np.column_stack(((d+dr)[:,::-1],coh,d))


def validate(a):
    j=np.array([[.73,-.41]])
    b=displace(fft.fft2(a.astype(complex),workers=1),j)
    est=register(a,b)[0,:2][::-1]
    residual=float(np.max(abs(est+j[0])))
    return dict(shift_rc=j[0].tolist(),recovered_rc=est.tolist(),max_error=residual,ok=residual<=.05)


class Views:
    def __init__(self,img,d):
        self.n=n=d['meta']['rows']
        assert img.shape[1]==d['meta']['cols']
        self.u=d['unique']
        extra=self.u[:,0]+64>n
        self.ix=np.flatnonzero(extra)
        self.orig=np.flatnonzero(~extra)
        self.main=fft.fft(img[:n],axis=0,workers=1)
        if self.ix.size:
            assert len(self.ix)==1 and img.shape[0]==n+32
            y,x=self.u[self.ix[0]]
            self.extra=fft.fft(img[32:,x-64:x+64],axis=0,workers=1)
            self.ys=slice(y-32-64,y-32+64)
        self.mask=d['b']['mask']
        self.step=np.arange(-64,64)

    def window(self,spectrum,c):
        ix=(int(c)+np.arange(self.mask)-self.mask//2)%self.n
        out=np.zeros_like(spectrum)
        out[ix]=spectrum[ix]
        return fft.ifft(out,axis=0,workers=1,overwrite_x=True)

    @lru_cache(7)
    def get(self,c):
        return self.window(self.main,c),self.window(self.extra,c)[self.ys] if self.ix.size else None

    def patch(self,c,k):
        image,t=self.get(c)
        rc=self.u[k]
        if t is None or np.all(rc[:,0]+64<=self.n):
            return image[rc[:,0,None,None]+self.step[None,:,None],rc[:,1,None,None]+self.step[None,None,:]]
        a=np.zeros((len(rc),128,128),image.dtype)
        ok=rc[:,0]+64<=self.n
        locs=rc[ok]
        a[ok]=image[locs[:,0,None,None]+self.step[None,:,None],locs[:,1,None,None]+self.step[None,None,:]]
        a[~ok]=t
        return a


def make_stem(day,first,label):
    assert label in ('image','once','path')
    return bp.name(day,first)+'_'+label


def track(work,cache,day,first,label):
    stem=make_stem(day,first,label)
    path=work/(stem+'_tracks.npz')
    report=work/(stem+'_tracks.json')
    block=bp.name(day,first)
    q=json.loads((work/(block+'_image.json')).read_bytes())
    check=work/(block+'_image.npz')
    assert q['npz']==bp.sha(check.read_bytes()) and q['code']==bp.signature()
    key=bp.signature(SOURCES)
    if report.is_file() and path.is_file():
        was=json.loads(report.read_bytes())
        if was['code']==key and was['image']==q['npz'] and was['npz']==bp.sha(path.read_bytes()):
            print(stem,'existing tracks verified')
            return
    g=bp.theory.fields(cache,day,first)
    d=loc.positions(g,by_path=label=='path')
    with np.load(check,allow_pickle=False) as image:
        view=Views(image['image' if label=='path' else label],d)
    b=d['b']
    half=b['sep']//2
    mid=b['first_center']+b['step']*np.arange(b['K'])
    assert b['step']==1 and half<=3
    one=np.array([d['index'][0]])
    test1=validate(view.patch(mid[len(mid)//2]-half,one))
    # Also test the same pixel as the port (southwest corner of the grid).
    rc=bp.rc(g,d['s'],bp.grid(g,d['s']),d['s']['en'][:1],d['s']['top'][:1])
    row,col=np.floor(rc[0]+.5).astype(int)
    full=view.get(mid[len(mid)//2]-half)[0]
    control=validate(full[None,row-64:row+64,col-64:col+64])
    matrix=np.empty((b['K'],len(d['unique']),5),np.float32)
    section=work/(stem+'_partial.npz')
    start=0
    if section.is_file():
        with np.load(section,allow_pickle=False) as src:
            if str(src['code'])==key and str(src['image'])==q['npz']:
                start=len(src['values'])
                matrix[:start]=src['values']
    begin=time.time()
    for i in range(start,len(mid)):
        c=mid[i]
        for lo in range(0,len(view.u),BATCH):
            k=slice(lo,lo+BATCH)
            matrix[i,k]=register(view.patch(c-half,k),view.patch(c+half,k))
        if (i+1)%12==0 or i==start or (i+1)==len(mid):
            assert np.isfinite(matrix[:i+1]).all()
            bp.save(section,values=matrix[:i+1],code=key,image=q['npz'])
            print(stem,'tracked',i+1,len(mid),len(view.u),round(time.time()-begin,2),flush=True)
    bp.save(path,values=matrix,pixels=d['unique'],index=d['index'])
    v=matrix.astype(float)
    obj=dict(block=stem,control=control,first_measured_control=test1,meta=d['meta'],code=key,image=q['npz'],
             npz=bp.sha(path.read_bytes()),coherence_quantiles=np.quantile(v[:,:,2],[0,.05,.5,.95,1]).tolist(),
             raw_shift_rms_m=(np.sqrt((v[:,:,:2]**2).mean(axis=(0,1)))*d['meta']['spacing_range_az_m']).tolist(),
             max_coarse_alignment=np.max(abs(v[:,:,3:]),axis=(0,1)).tolist())
    bp.write(report,obj)
    if section.exists():section.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--day',choices=list(bp.theory.DAY),required=True)
    p.add_argument('--start',type=int,choices=bp.CFG['initial'],required=True)
    p.add_argument('--label',choices=['image','once','path'],default='image')
    a=p.parse_args()
    track(a.work,a.cache,a.day,a.start,a.label)
