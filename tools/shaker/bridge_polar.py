"""Common time windows on a public 2-D PFA spectrum. No ground time alignment fitted.
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666213734
Each inverse sum includes the true carrier at the sampling point.
"""
import xml.etree.ElementTree as ET
from bridge_strip import (np,Path,argparse,read,dump,sha,source,fft,inputs,evaluate,lag,relative,harmonic)
from bridge_signal import HERE,SHIFT,sites
from bridge_swath import START
from bridge_primary import PRIMARY,coordinates,FREQUENCY

PLAN=HERE/'bridge_polar_plan.json'
CENTERS=2.368621+.20*np.arange(35)
DURATION=.30


def geometry(d,info):
    # determine the local horizontal axis from the file, not the radar velocity field.
    r=ET.parse(d/'sicd.xml')
    for e in r.iter():e.tag=e.tag.split('}')[-1]
    def vector(s):
        return np.array([float(c.text) for c in r.find(s)])
    phi,lam=np.deg2rad(vector('GeoData/SCP/LLH')[:2])
    east=np.array([-np.sin(lam),np.cos(lam),0.])
    up=np.array([np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)])
    north=np.cross(up,east)
    frame=np.array([east,north,up])
    assert np.allclose(frame@frame.T,np.eye(3))
    axes=np.stack([vector('Grid/Row/UVectECF'),vector('Grid/Col/UVectECF')])@frame.T
    grid=axes/np.array([info['Grid/Row/SS'],info['Grid/Col/SS']])[:,None]
    to_meter=np.linalg.inv(grid[:,:2])
    axis=to_meter@[1,.55]
    norm=np.linalg.norm(axis)
    along=axis/norm
    cross=np.array([-along[1],along[0]])
    slopes=np.array([along,cross])@to_meter
    return dict(slant_enu=axes,pixel_to_local=to_meter,local_axis=along,
                meters_per_row=norm,heading=np.rad2deg(np.arctan2(*along)),project=slopes,
                line_gap_m=21*slopes[:,1],height_bias_per_m=slopes@grid[:,2])


def frequency_axes(info,shape):
    m,n=shape
    ky=fft.fftfreq(n)/info['Grid/Col/SS']
    kr=info['Grid/Row/KCtr']+fft.fftfreq(m)/info['Grid/Row/SS']
    valid=(kr>=info['PFA/Krg1'])&(kr<=info['PFA/Krg2'])
    assert info['Grid/Col/KCtr']==0
    return kr,ky,valid


def spectrum(z):
    a=z.astype(np.complex128)
    edge=np.sin(np.arange(40)*np.pi/80)**2
    a[:40]*=edge[:,None]
    a[-40:]*=edge[::-1,None]
    a=fft.fft2(a,overwrite_x=True)
    a*=np.exp(2j*np.pi*SHIFT[0]*fft.fftfreq(len(a)))[:,None]
    a*=np.exp(2j*np.pi*SHIFT[1]*fft.fftfreq(a.shape[1]))[None,:]
    return a


def window(info,kr,ky,valid,tc,span=DURATION):
    # Positive azimuth frequency is earlier. A mask made from the center range alone would change time with range.
    sample=np.linspace(0.,info['Timeline/CollectDuration'],50001)
    pol=np.polynomial.polynomial.polyval
    angles=pol(sample,info['pfa'])
    assert np.all(np.diff(angles)<0.)
    low,high=np.tan(pol(tc+np.array([span/2,-span/2]),info['pfa']))
    ka=np.outer(kr[valid],[low,high])
    assert ka.min()>info['PFA/Kaz1'] and ka.max()<info['PFA/Kaz2']
    allowed=np.flatnonzero((ky>=ka.min())&(ky<=ka.max()))
    index=np.rint(ky[allowed]/ky[1]).astype(int)
    index=np.arange(index.min(),index.max()+1)
    freq=ky[index]
    assert np.all(np.diff(freq)>0)
    ok=valid[:,None]&(freq[None,:]>=kr[:,None]*low)&(freq[None,:]<=kr[:,None]*high)
    rr,cc=np.where(ok)
    t=np.interp(np.arctan2(freq[cc],kr[rr]),angles[::-1],sample[::-1])
    assert max(abs(t-tc))<=span/2+1.e-8
    return index,ok,dict(n=len(t),center=tc,mean_time=float(t.mean()),limits=[float(t.min()),float(t.max())],
                 mean_ka=float(freq[cc].mean()),kr_mean=float(kr[rr].mean()),kr_sd=float(kr[rr].std()))


def inverse(b,index,pts,shape,verify=False):
    m,n=shape
    r,c=pts.T
    r=r-START
    assert r.min()>=40 and r.max()<m-40 and c.min()>=3 and c.max()<n-3
    assert (np.diff(index)==1).all()
    columns=c[:,None]+np.arange(-3,4)
    u=np.empty(columns.shape,np.complex128)
    t=fft.ifft(b,axis=0)
    for off in range(0,m,32):
        sel=np.where((r>=off)&(r<off+32))[0]
        if not len(sel):continue
        a=fft.ifft(t[off:off+32],n=n,axis=1)
        jj=columns[sel]
        u[sel]=a[r[sel,None]-off,jj]*np.exp(2j*np.pi*index[0]/n*jj)
    errors=[]
    if verify:
        for i in (0,len(r)//2,len(r)-1):
            basis=np.exp(2j*np.pi/n*index[:,None]*columns[i][None,:])
            weighted=np.einsum('j,jk->k',np.exp(2j*np.pi*fft.fftfreq(m)*r[i]),b)
            exact=np.einsum('k,kp->p',weighted,basis)/(m*n)
            errors.append(float(abs(u[i]-exact).max()/abs(exact).max()))
        assert max(errors)<2.e-8
    return u,errors


def addresses(d):
    nominal=coordinates(sites(d),PRIMARY)
    dense=inputs(d)
    assert read(PLAN)['address']==read(d/'spatial_id.json')['addresses']
    pts=np.vstack([dense.reshape(-1,2),nominal.reshape(-1,2)])
    return pts,dense,nominal


def estimate(d):
    z,info=source(d)
    p,lines,marked=addresses(d)
    print('points',len(p),flush=True)
    kr,ky,valid=frequency_axes(info,z.shape)
    a=spectrum(z)
    checks=[]
    history=[]
    x=np.empty((len(p),len(CENTERS),7),np.complex128)
    for i,tc in enumerate(CENTERS):
        index,ok,meta=window(info,kr,ky,valid,tc)
        b=a[:,index]*ok
        u,err=inverse(b,index,p,z.shape,verify=i in (0,17,34))
        x[:,i,:]=u*(a.size/meta['n'])
        history.append(meta)
        checks+=err
        if i%5==0:print('processed',i+1,len(index),meta['n'],round(meta['mean_time']-tc,6),flush=True)
    del a
    print('max inverse error',max(checks),flush=True)
    magnitude=[]
    for i in range(0,len(p),400):
        dx=lag(x[i:i+400],'circular')[1]
        assert abs(dx[:,len(CENTERS)//2]).max()<1.e-5
        magnitude.append(relative(dx))
    azimuth=np.vstack(magnitude)
    a=x[:,:,3].copy()
    v=-1000*np.angle(a[:,1:]*np.conj(a[:,:-1]))/(2*np.pi*info['Grid/Row/KCtr']*np.diff(CENTERS))
    cache=d/'bridge_polar.npz'
    np.savez_compressed(cache,azimuth=azimuth,phase=v,complex_center=a)
    rec=dict(protocol=sha(PLAN.read_bytes()),swath_hash=sha((d/'swath.raw').read_bytes()),
             samples=sha(cache.read_bytes()),history=history,geometry=geometry(d,info),checks=checks,
             points=len(p),range_bins=int(valid.sum()),duration=DURATION,centers=CENTERS)
    dump(d/'bridge_windows.json',rec)
    print('geometry',rec['geometry'])
    print('samples',rec['samples'])


def samples(d):
    m=read(d/'bridge_windows.json')
    assert m['protocol']==sha(PLAN.read_bytes()) and np.allclose(CENTERS,m['centers'])
    assert sha((d/'bridge_polar.npz').read_bytes())==m['samples']
    p,lines,marked=addresses(d)
    data={}
    with np.load(d/'bridge_polar.npz',allow_pickle=False) as a:
        for k in ['phase','azimuth','complex_center']:
            x=a[k]
            assert x.shape[0]==len(p)
            n=int(np.prod(lines.shape[:-1]))
            data[k]=[x[:n].reshape(*lines.shape[:-1],-1),x[n:].reshape(*marked.shape[:-1],-1)]
    return m,lines,marked,data


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    o=p.parse_args()
    estimate(o.folder)

