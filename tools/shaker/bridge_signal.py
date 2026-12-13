"""From public Umbra SICD rows to seven-pixel magnitude windows and SPOT offsets.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7665999700
Motion and a cross-correlation lag need not be equivalent. No time shifts are fitted.
"""
from bridge_swath import np,START,HEIGHT,WIDTH,META,Path,read,sha,dump,argparse
from bridge_sites import SHIFT
from fetch import meta
from scipy import fft

HERE=Path(__file__).resolve().parent
RECIPE=HERE/'bridge_plan.json'
PLAN=read(RECIPE)
CROPS=dict(native=(0,35200),crop4400=(15400,4400),figure8800=(13309,8800),figure800=(17309,800))


def sites(d):
    # commit to plotted coordinates and independently chosen negative controls before extraction.
    path=d/'bridge_sites.json'
    assert sha(path.read_bytes())==PLAN['sites_sha256']
    loc=read(path)
    assert np.array_equal(loc['shift'],SHIFT)
    return loc


def source(d):
    assert sha((d/'swath.raw').read_bytes())==PLAN['swath_sha256']
    xml=(d/'sicd.xml').read_bytes()
    assert sha(xml)==META
    info=meta(xml)
    assert info['NumCols']==WIDTH and info['pfa'][1]<0
    return np.memmap(d/'swath.raw',mode='r',dtype='>c8',shape=(HEIGHT,WIDTH)),info


def selected_rows(z,addresses,fractional):
    ix=np.asarray(addresses)-START
    assert ix.min()>=0 and ix.max()<HEIGHT
    if not fractional:return z[ix].astype(np.complex128)
    ramp=np.exp(2j*np.pi*SHIFT[0]*fft.fftfreq(HEIGHT))
    # Translate across range first. Small blocks avoid storing a second copy of the whole product.
    out=np.empty((len(ix),WIDTH),np.complex128)
    for col in range(0,WIDTH,512):
        sl=slice(col,col+512)
        part=fft.fft(z[:,sl].astype(np.complex128),axis=0)
        out[:,sl]=fft.ifft(part*ramp[:,None],axis=0)[ix]
    return out


def spec(rows,crop,fractional):
    left,n=CROPS[crop]
    if fractional:
        ramp=np.exp(2j*np.pi*SHIFT[1]*fft.fftfreq(WIDTH))
        if crop=='native':
            a=fft.fft(rows,axis=1)
            a*=ramp
            return fft.fftshift(a,axes=1)
        rows=fft.ifft(fft.fft(rows,axis=1)*ramp,axis=1)
    return fft.fftshift(fft.fft(rows[:,left:left+n],axis=1),axes=1)


def schedule(n,ns=31,frac=.0414,overlap=.24,mode='fraction',support='occupied'):
    m=n*4//5 if support=='occupied' else n
    if mode=='overlap':frac=1/(ns-(ns-1)*overlap)
    w=round(m*frac)
    assert 2<w<m
    if mode=='time_step':
        start=(m-w)-np.rint(np.arange(ns)*w*(1-overlap)).astype(int)
    else:
        start=np.rint(np.linspace(0,m-w,ns)).astype(int)[::-1]
    assert start.min()>=0 and start.max()+w<=m
    return start+(n-m)//2,w


def timing(info,starts,w,n):
    rel=(starts+(w-1)*.5)/n-.5
    ky=rel/info['Grid/Col/SS']
    theta=np.arctan2(ky,info['Grid/Row/KCtr'])
    t0=np.linspace(0,info['Timeline/CollectDuration'],50001)
    y=np.polynomial.polynomial.polyval(t0,info['pfa'])
    assert np.all(np.diff(y)<0) and theta.min()>y.min() and theta.max()<y.max()
    t=np.interp(theta,y[::-1],t0[::-1])
    assert np.all(np.diff(t)>0)
    uniform=.5-rel/.8
    return dict(angular=t,processed=uniform*(info['ImageFormation/TEndProc']-info['ImageFormation/TStartProc']),
                journal=uniform*7.50,conference=uniform*9.252)


def extract(s,pts,rowkeys,crop,starts,w,part=120):
    # Restore the original carrier at the true pixel. Check these direct inverse sums against a zero-padded IFFT.
    begin,n=CROPS[crop]
    assert s.shape[1]==n
    p=np.asarray(pts)
    j=p[:,1]-begin
    assert j.min()>=3 and j.max()<n-3
    rows=np.searchsorted(rowkeys,p[:,0])
    assert (rowkeys[rows]==p[:,0]).all()
    offsets=np.arange(-3,4)
    f=np.arange(w,dtype=float)
    basis=np.exp(2j*np.pi/n*f[:,None]*offsets[None,:])
    k=starts[:,None]+np.arange(w)[None,:]
    output=np.empty((len(j),len(starts),7),dtype=np.complex128)
    for a in range(0,len(j),part):
        sl=slice(a,a+part)
        jj=j[sl]
        shift=np.exp(2j*np.pi/n*jj[:,None]*f[None,:])
        for h,cols in enumerate(k):
            first=np.exp(2j*np.pi/n*(cols[0]-n//2)*(jj[:,None]+offsets[None,:]))
            v=s[rows[sl,None],cols[None,:]]*shift
            output[sl,h,:]=np.einsum('bk,kd->bd',v,basis)*first/n
    return output


def ifft_check(s,values,points,rows,crop,st,w):
    left,n=CROPS[crop]
    err=0.
    for i in sorted({0,len(points)//2,len(points)-1}):
        r,c=points[i]
        rr=np.searchsorted(rows,r)
        for j in [0,len(st)//2,len(st)-1]:
            a=np.zeros(n,dtype=np.complex128)
            sl=slice(st[j],st[j]+w)
            a[sl]=s[rr,sl]
            ref=fft.ifft(fft.ifftshift(a))[c-left-3:c-left+4]
            err=max(err,float(abs(values[i,j]-ref).max()/max(.01,abs(ref).max())))
    assert err<1.e-8
    return err


def lag(val,mode,exponent=1,ref=None):
    a=abs(val)**exponent
    assert a.shape[-1]==7 and a.ndim==3
    if ref is None:ref=(a.shape[1]-1)//2
    if mode=='linear_zero_mean':a-=a.mean(axis=-1,keepdims=True)
    n=7 if mode=='circular' else 13
    spec=fft.fft(a,n=n,axis=-1)
    cross=spec*np.conj(spec[:,ref:ref+1])
    integer=fft.ifft(cross,axis=-1).real.argmax(axis=-1)
    mid=n//2
    integer=(integer+mid)%n-mid
    freqs=fft.fftfreq(n)
    center=cross*np.exp(2j*np.pi*integer[:,:,None]*freqs)
    offsets=np.arange(-11,12)*.1
    basis=np.exp(2j*np.pi*freqs[:,None]*offsets[None,:])
    v=np.einsum('abi,ik->abk',center,basis).real
    best=1+v[:,:,1:-1].argmax(axis=-1)
    l,c,r=[np.take_along_axis(v,(best+i)[:,:,None],axis=-1)[:,:,0] for i in (-1,0,1)]
    delta=np.divide(.5*(l-r),l+r-2*c,out=np.zeros_like(l),where=l+r<2*c)
    delta=np.clip(delta,-.5,.5)
    coarse=integer+offsets[best]
    wrap=lambda dx:(dx+n*.5)%n-n*.5
    return wrap(coarse),wrap(coarse+.1*delta)


def relative(displacement,factor=-1.95):
    v=displacement*factor
    return v-v.mean(axis=-1,keepdims=True)
