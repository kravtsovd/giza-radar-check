"""Static alignment check before paired radar motion scores.
https://github.com/kravtsovd/giza-radar-check/issues/20
"""
from bridge_deck import (Path,np,dump,sha,read,argparse,INDEX,load_raw,projection,grid,log_power,sample,STATIONS)
from scipy.signal import fftconvolve,find_peaks
from scipy.ndimage import gaussian_filter,gaussian_filter1d,maximum_filter
from scipy.optimize import minimize

PAIRS=['172131','202058','202233']
SINGLES=['202114U05','202140U04']


def texture(d,key):
    cfg,z,y=load_raw(d,key)
    proj=projection(cfg)
    img,zero=log_power(z,y)
    return proj,img,zero


def surface(cache,x,y,addr=(0.,0.),order=1):
    proj,img,zero=cache
    return sample(img,zero,grid(proj,x,y,addr),order)


def peaks(cache):
    x=np.arange(5.,123.05,.20)
    y=np.arange(-16.,16.01,.05)
    a=surface(cache,x[None,:],y[:,None])
    def top(ix):
        v=gaussian_filter1d(np.median(a[:,ix],axis=1),3.5)
        g=find_peaks(v,distance=37)[0]
        s=g[np.argsort(-v[g])[:4]]
        return np.c_[y[s],v[s]]
    return [top(x>5),top(x<40),top((x>=40)&(x<=88)),top(x>88)]


def register(first,second,center,block=(7,121),step=.1):
    # high-pass each log magnitude image. A deck-shaped silhouette alone cannot pass this texture check.
    x=np.arange(-9.,137.001,step)
    y=np.arange(-18.,18.001,step)
    xx,yy=x[None,:],y[:,None]
    a,b=[surface(src,xx,yy) for src in (first,second)]
    def high(c):
        return gaussian_filter(c,.085/step)-gaussian_filter(c,1./step)
    a,b=high(a),high(b)
    j0,j1=np.searchsorted(y,[center-5.,center+5.])
    i0,i1=np.searchsorted(x,block)
    ref=a[j0:j1,i0:i1].copy()
    ref-=ref.mean()
    def xcorr(b,q):
        return fftconvolve(b,q[::-1,::-1],mode='valid')
    one=np.ones(ref.shape)
    mag=xcorr(b*b,one)-xcorr(b,one)**2/ref.size
    cc=xcorr(b,ref)/np.sqrt(np.sum(ref*ref)*mag)
    offset=(np.moveaxis(np.indices(cc.shape),0,-1)-[j0,i0])*step
    nearby=np.max(abs(offset),axis=-1)<14.
    maxima=np.where((cc==maximum_filter(cc,int(2./step)+1))&nearby)
    sort=np.argsort(-cc[maxima])[:4]
    result=[]
    for j,i in zip(maxima[0][sort],maxima[1][sort]):
        def delta(l,c,r):
            return 0.5*(l-r)/(l+r-2*c)
        dy,dx=offset[j,i]
        if 0<j<cc.shape[0]-1 and 0<i<cc.shape[1]-1:
            dy+=step*delta(*cc[j-1:j+2,i])
            dx+=step*delta(*cc[j,i-1:i+2])
        result.append([float(dx),float(dy),float(cc[j,i])])
    return result


def measure(d):
    out={}
    for code in PAIRS:
        a,b=[texture(d,code+k) for k in ('U07','U08')]
        pk=peaks(a)
        row=dict(first=pk,second=peaks(b))
        for title,piece in [('center',(7,121)),('left',(7,64)),('right',(64,121))]:
            row[title]=register(a,b,pk[0][0,0],piece)
            print(code,title,np.array(row[title][:3]).round(3).tolist(),flush=True)
        out[code]=row
    for name in SINGLES:
        out[name]=dict(first=peaks(texture(d,name)))
    dump(d/'bridge_crossreg.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    measure(q.folder)

