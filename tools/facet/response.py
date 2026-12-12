"""West-face template response under imposed, coherent or common phase.

The main operator and all thresholds are from the two named Canini protocols
in calibration-plan.json. This file does not run the reference implementation.
"""
from __future__ import annotations
from blocks import HERE, UM, read, save, sha, np, Path
from numpy.lib.stride_tricks import sliding_window_view

NAMES=['N1','N2','N3','N4']
CONTROL=[(3.1,3.9),(4.1,5.9),(6.1,7.9)]
STARTS=[3.1037,3.3623,4.4578,4.1611,4.7620,7.0594,6.7627,7.3637]
PHASE=np.radians(np.arange(0,360,18))

def series(work,name):
    path=work/(name+'.npz')
    t=read(work/'tile.json')
    assert t['plan']==sha(HERE/'calibration-plan.json')
    assert t['source']==sha(HERE/'input.json')
    assert t['code']==[sha(HERE/'blocks.py'),sha(HERE/'blocks.cpp')]
    assert t['bands'][name]['history_sha256']==sha(path)
    with np.load(path,allow_pickle=False) as z:
        return z['time'],z['S'].astype(complex),z['R'].astype(complex)

def wave(t,hz,peak):
    return np.exp((1j*peak/UM)*np.sin(2*np.pi*hz*t[:,None]+PHASE))

def direct(S,R,d):
    # All rows are measured. A sample enters its own full-duration template.
    template=S.sum(axis=0)[None,:]+d.T.dot(R)
    w=np.ascontiguousarray(template.conj().T)
    num=S.dot(w)+R.dot(w)*d
    power=(abs(w)**2).sum(axis=0)
    return num,power

def scale(pair):
    u,d=pair
    assert np.isfinite(u).all() and np.min(d)>0
    y=u/d
    assert np.max(abs(y.sum(axis=0)-1))<2e-10
    return y

def pooled(parts):
    x=tuple(parts[k][0] for k in NAMES)
    y=tuple(parts[k][1] for k in NAMES)
    return scale((sum(x),sum(y)))

def blackman(n):
    w=np.blackman(n)
    return w/w.mean()

def between(f,z):
    return (f>=z[0]-1e-9)&(f<=z[1]+1e-9)

def mask_band(V,t):
    U=np.fft.fft(blackman(len(t))[:,None]*V,axis=0)
    mask=between(np.abs(np.fft.fftfreq(len(t),np.diff(t).mean())),(1.6,3.))
    assert np.array_equal(np.flatnonzero(mask)[:46],np.arange(53,99))
    U[mask]=0
    return np.fft.ifft(U,axis=0)

class Detector:
    def __init__(self,t):
        self.t=t
        self.dt=dt=float(np.diff(t).mean())
        assert len(t)==2054 and abs(dt-.016)<1e-6
        step=1/(4*len(t)*dt)
        f=self.f=np.arange(np.ceil(1.7/step),int(8/step)+1)*step
        self.w=between(f,(2.06,2.60))
        self.bands=[between(f,x) for x in CONTROL]
        self.ctrl=np.logical_or.reduce(self.bands)
        assert self.w.sum()==71 and self.ctrl.sum()==579
        self.tail=self.w&(f>=2.09-1e-9)
        self.alts=[slice(int(abs(f-k).argmin()),int(abs(f-k).argmin())+71) for k in STARTS]
        assert all(self.ctrl[a].all() for a in self.alts)
        self.E=np.exp(-2j*np.pi*np.outer(f,t))
        self.A=self.E*blackman(len(t))[None,:]
        self.B=[]
        for times in np.split(t,2):
            self.B.append(np.exp(-2j*np.pi*np.outer(f,times-times.mean()))*blackman(len(times))[None,:])
        f3=f[f>=3.1-1e-9]
        self.twin=between(f,(f3[0],f3[70]))
        self.outside=self.ctrl&((f<f3[0]-.5+1e-9)|(f>f3[70]+.5-1e-9))
        assert self.outside.sum()==469 and self.twin.sum()==71

    def offband(self,V):
        z=mask_band(V,self.t)
        out={}
        for sign,E in [('positive',self.E),('negative',self.E.conj())]:
            peak=abs(E.dot(z))
            sigma=np.sqrt(np.mean(peak[self.outside]**2,axis=0))
            main=peak[self.twin]/sigma
            out[sign]=dict(P=np.mean(main**2,axis=0),M=np.max(main,axis=0),
                        floor_um=2*UM*np.sqrt(np.mean(peak[self.ctrl]**2,axis=0)))
        return out

    def excess(self,V):
        power=abs(self.A.dot(V))**2
        mu=power[self.ctrl].mean(0)
        windows=np.asarray([power[a].mean(0)-mu for a in self.alts])
        return power[self.w].mean(0)-mu,windows

    def metrics(self,V,high,low):
        P=abs(self.A.dot(V))**2
        norm=P[self.ctrl].mean(0)
        def pair(mask):
            x=P[mask]/norm
            return x.mean(0),np.sqrt(x.max(0))
        power,maximum=pair(self.w)
        partial,pmax=pair(self.tail)
        excess=high[0]-low[0]
        spread=abs(high[1]-low[1]).max(0)
        half=[]
        for proj,values in zip(self.B,np.split(V,2,axis=0)):
            p=abs(proj.dot(values))**2
            h2=p[self.ctrl].mean(0)
            windows=[]
            for mask in self.bands:
                x=p[mask]
                cs=np.cumsum(np.vstack([np.zeros_like(x[0]),x]),axis=0)
                windows.append((cs[71:]-cs[:-71])/71)
            cut=np.percentile(np.vstack(windows),90,axis=0)/h2
            half.append((p[self.w].mean(0)/h2,cut))
        h1,h2=half
        crit=np.vstack([(power>2.164)|(maximum>2.850),excess>spread,
                       (partial>2.164)|(pmax>2.850),(h1[0]>h1[1])&(h2[0]>h2[1])])
        return dict(P=power,M=maximum,um_noise=2*UM*np.sqrt(norm),P3=partial,M3=pmax,
               delta=excess,limit=spread,H1=h1[0],K1=h1[1],H2=h2[0],K2=h2[1],
               tests=crit,all_four=crit.all(axis=0))

def simple(v):
    if isinstance(v,dict):return {k:simple(row) for k,row in v.items()}
    if isinstance(v,(list,tuple)):return [simple(s) for s in v]
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    return v

