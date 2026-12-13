"""Phase response of the X50 tracker on known inputs.

See injection_plan.json and https://dlmf.nist.gov/10.12. This simulates a
stationary-phase approximation on an already focused image, never raw pulses.
Use the same processed grids as remeasure.py. No file in a source bank is edited.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.special import jv
from scipy.optimize import brentq
import x50
import sweep
import precision
import focus
from precision_map import DEPTH

HERE = Path(__file__).parent
W, N, P, MIDDLE = 850, 1701, 1300, 850
STEP = 1e-4
CENTERS = np.arange(-850.,851.)
POSITIONS = np.arange(128,149)
SAMPLE = np.arange(0,1701,50)
PLAN = json.loads((HERE/'injection_plan.json').read_text())
TWO = 2*np.pi


def multiply(a,b):
    # Apple Accelerate can leave stale IEEE flags on finite complex GEMM. Check the result and an independent subsample.
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        y=a@b
    assert np.isfinite(y).all()
    if a.ndim==2 and b.ndim==2:
        i=[0,len(a)//2,len(a)-1]
        j=[0,b.shape[1]//2,b.shape[1]-1]
        independent=np.einsum('ik,kj->ij',a[i],b[:,j],optimize=False)
        assert rel(independent-y[np.ix_(i,j)],independent)<1.e-8
    return y


def rel(diff, ref):
    return float(np.linalg.norm(diff) / max(1e-30, np.linalg.norm(ref)))


def scalar(v):
    return float(v) if np.isfinite(v) else None


def stats(x):
    return [float(q) for q in np.percentile(np.asarray(x),[0,10,50,90,100])]


def grid_hash(a):
    return hashlib.sha256(np.rint(a[..., [0,1,3,4]] / STEP).astype('<i8').tobytes()).hexdigest()


def raised(n,taper):
    x=np.ones(n)
    x[:taper]=np.sin((np.arange(taper)+.5)*(np.pi/(2*taper)))**2
    x[-taper:]=x[:taper][::-1]
    return x


def series(theta, beta, order=8):
    # the zero-order correction is needed to compare the delta to the original field.
    y=np.full(theta.shape,jv(0,beta)-1.,dtype=complex)
    for n in range(1,order+1):
        c=np.exp((1j*n)*theta)
        y += jv(n,beta)*(c+(-1)**n*c.conj())
    return y


def direct(x,fr,pt,low,prf,k):
    # Separate dense synthesis without a sliding update or reuse of the cached edge matrix.
    r,c=pt
    d=fr[k:k+W]
    return multiply(np.exp(2j*np.pi*np.outer(np.arange(r-64,r+64)/prf,d)),
                    x[k:k+W,c-low-64:c-low+64])/prf


def checkout(info,banks,indices,trace_check=True):
    n=len(indices)
    assert n>=1
    prf=info['prf']
    base=np.empty((n,N,5))
    err=0.
    for i,index in enumerate(indices):
        pt=info['pts'][index]
        looks=[sweep.Looks(pt,info['lo'],f,x,prf,W) for f,x in zip(info['first'],banks)]
        for k in range(0,N,32):
            count=min(32,N-k)
            frames=np.concatenate([side.block(k,count) for side in looks])
            base[i,k:k+count]=precision.register(frames,count)
            if trace_check and (i==0 or index==139):
                for probe in (0,850,1700):
                    if not k<=probe<k+count:continue
                    for j,(f,x) in enumerate(zip(info['first'],banks)):
                        ref=direct(x,f+np.arange(len(x)),pt,info['lo'],prf,probe)
                        err=max(err,rel(ref-frames[j*count+probe-k],ref))
    assert err<1.e-8 and np.isfinite(base).all()
    return base,err


def base_fields(info,banks,idx,shifts):
    pt=info['pts'][idx]
    p=info['prf']
    for center in SAMPLE:
        ref=direct(banks[0],info['first'][0]+np.arange(len(banks[0])),pt,info['lo'],p,center)
        k=info['first'][1]+np.arange(len(banks[1]))
        r,c=pt
        sub=banks[1][center:center+W,c-info['lo']-64:c-info['lo']+64]
        x=np.arange(r-64,r+64)-shifts[:,None]
        matrix=np.exp(2j*np.pi/p*np.outer(x.ravel(),k[center:center+W]))
        moving=(multiply(matrix,sub)/p).reshape(len(shifts),128,128)
        yield precision.register(np.concatenate([np.broadcast_to(ref,moving.shape),moving]),len(shifts))


def gain(info,banks,idx):
    shifts=np.array([0.,-.1,.1,-1.,1.])
    obs=np.stack(list(base_fields(info,banks,idx,shifts)))
    out={}
    for h in (.1,1.):
        a,b=obs[:,shifts==-h,:2][:,0],obs[:,shifts==h,:2][:,0]
        slope=(b-a)/(2*h)
        signed=(slope[:,0]>=.8)&(slope[:,0]<=1.2)
        out[str(h)]=dict(azimuth_slope=stats(slope[:,0]),range_crosstalk=stats(slope[:,1]),
                         accurate=int(signed.sum()),passes=bool(signed.mean()>=.8),
                         slopes=slope.tolist(),centers=35,center_Hz=(SAMPLE-850).tolist(),
                         change_at_minus_px=(a-obs[:,0,:2]).tolist(),change_at_plus_px=(b-obs[:,0,:2]).tolist())
    return out,obs[:,0]


def grid_info(sc,case,work,gap):
    from precision_map import record
    base=work/('fine_'+sweep.name(case,gap,W)+'.npz')
    archive=base.with_suffix('.sha256').read_text().split()[0]
    assert record(base)==archive
    info,banks=sweep.bank_inputs(sc,case,work,gap,W)
    with np.load(base,allow_pickle=False) as z:
        assert (z['pts']==info['pts']).all() and (z['first']==info['first']).all()
        shifts=z['raw']
    p=sc.properties
    meta=dict(carrier_Hz=float(p['sar:center_frequency']),bandwidth_Hz=float(p['iceye:processing_bandwidth_azimuth']),
              range_bandwidth_Hz=float(p['iceye:processing_bandwidth_range']),processing_Hz=float(info['prf']),
              pulse_Hz=float(p['iceye:acquisition_prf']),dwell_s=float(sc.T),delta=float(info['delta']),true_dt=float(info['true_dt']),
              spacing_m=info['spacing'].tolist(),baseline_sha256=archive,first=info['first'].tolist())
    return info,banks,shifts,meta


class Addition:
    """One controlled change to a pair of frequency grids on a fixed range strip."""

    def __init__(self,info,meta,banks,local,lo,idx):
        self.info=info
        self.p=info['prf']
        self.t=info['true_dt']
        self.idx=idx
        self.row,self.col=info['pts'][idx]
        self.s=info['s'][idx]
        self.scale=self.p*info['delta']/self.s
        self.znull=self.p/W/self.scale
        # Exact zero of the slope for a finite symmetric rectangular window.
        self.zslope=brentq(lambda a:np.dot(np.arange(W)-424.5,np.sin((np.arange(W)-424.5)*(TWO*a/W))),1.2,1.7)*self.znull
        self.lam=299792458/meta['carrier_Hz']
        self.freq=[b+np.arange(len(x)) for b,x in zip(info['first'],banks)]
        self.banks=banks
        self.n=np.arange(-448,448)
        self.patch=local[self.row-448:self.row+448,self.col-lo-56:self.col-lo+56].copy()
        assert self.patch.shape==(896,112)
        self.patch*=raised(896,32)[:,None]*raised(112,16)
        self.base=self.col-info['lo']
        self.j=slice(self.base-56,self.base+56)
        self.phases=[np.exp((-2j*np.pi/self.p)*np.outer(f,self.n+self.row)) for f in self.freq]
        self.x0=[multiply(a,self.patch) for a in self.phases]
        # Ideal bandwidth-limited range point. No receiver weighting is claimed.
        self.point_band=2*meta['range_bandwidth_Hz']*info['spacing'][1]/299792458.
        wave=np.sinc(self.point_band*np.arange(-56,56))*raised(112,16)
        x=[np.exp((-2j*np.pi*self.row/self.p)*f)[:,None]*wave for f in self.freq]
        def power(chips,offset):
            return sum(np.linalg.norm(direct(v,f,(self.row,self.col),offset,self.p,850))**2 for v,f in zip(chips,self.freq))
        q=[]
        for b,y in zip(banks,x):
            tmp=np.zeros((len(b),128),complex)
            tmp[:,8:120]=y
            q.append(tmp)
        self.point_gain=np.sqrt(power(banks,info['lo'])/power(q,self.col-64))
        self.point=[s*self.point_gain for s in x]
        assert self.point_gain>0

    def parameters(self,z,beta):
        m=z*self.scale
        hz=m/(self.p*self.t)
        return dict(label=float(z),lag_px=float(m),motion_Hz=float(hz),motion_mm=float(1000*beta*self.lam/(4*np.pi)),
                    beta=float(beta),quadratic_cycles=float(hz*hz*self.t),carrier_m=float(self.lam),
                    chip_phase_rad=float(TWO*hz*128/self.p))

    def spectrum(self,kind='patch',z=13.25,beta=.2,phase=0.,model='motion',scr=10):
        par=self.parameters(z,beta)
        q=par['motion_Hz']
        changes=[]
        for side,f in enumerate(self.freq):
            a=phase-TWO*f*(par['lag_px']/self.p)
            if kind=='patch':
                angle=a[:,None]+TWO*q*self.n/self.p
                transform=lambda h:multiply(self.phases[side]*h,self.patch)
                base=self.x0[side]
            elif kind=='whole':
                angle=a[:,None]
                base=self.banks[side]
                transform=lambda h:base*h
            elif kind=='point':
                angle=a[:,None]
                base=self.point[side]*(10.**(scr/20))
                transform=lambda h:base*h
            else:
                raise ValueError(kind)
            v=np.expm1(1j*beta*np.sin(angle))
            if model=='motion':
                change=transform(v)
            elif model=='series':
                if kind=='patch':
                    # Independent static basis. Every copy carries a fixed complex amplitude per original row.
                    change=(jv(0,beta)-1.)*base
                    for j in range(1,9):
                        c=np.exp(1j*j*TWO*q*self.n/self.p)
                        ramp=np.exp(1j*j*a)
                        change+=jv(j,beta)*(ramp[:,None]*multiply(self.phases[side],self.patch*c[:,None])+
                            ((-1)**j)*ramp[:,None].conj()*multiply(self.phases[side],self.patch*c[:,None].conj()))
                else:
                    change=transform(series(angle,beta))
            elif model in ('single','even','odd','skew'):
                u=np.exp(1j*angle)
                h={'single':u,'even':u+u.conj(),'odd':jv(1,beta)*(u-u.conj()),
                   'skew':u-.65*np.exp(-.8j*angle)}[model]
                change=transform(h)
                if model!='odd':
                    change*=np.linalg.norm(transform(v))/np.linalg.norm(change)
            else:raise ValueError(model)
            if kind=='point':change+=base
            changes.append(change)
        return changes

    def apply(self,changes,kind):
        if kind=='whole':return [a+b for a,b in zip(self.banks,changes)]
        x=[a.copy() for a in self.banks]
        for a,b in zip(x,changes):a[:,self.j]+=b
        return x

