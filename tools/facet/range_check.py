"""Enclose M for the rectangular family in range-plan.json.

The numerical inputs to the enclosure are hashed after the four measured
temporal products are pooled. The detector matrix at its fixed bins, time
stamps, scale, and Gram entries are binary64 numbers treated as exact data.
See range_limits.json for the scope, derivation and arithmetic assumptions.
"""
from __future__ import annotations
from pathlib import Path
import json,ctypes as ct,numpy as np,tempfile,subprocess,time
import argparse,math,hashlib,platform,sys
from fractions import Fraction as F
from math import comb,factorial
from continuum import sums,load_products
from gram import numerator
from response import HERE,UM,NAMES,PHASE,Detector,pooled,wave,save,read,simple,sha,series,direct

D=5
ORD=9
H=2*D+1
KINDS=[(r,k) for r in range(D+1) for k in range(-r,r+1,2)]
FC=[F(i,128) for i in (1,9,23,42,64,86,105,119,127)]
CODE=HERE/'range_kernel.cpp'
PLAN=HERE/'range-plan.json'
LIMITS=HERE/'range_limits.json'
SLACK=2.e-5

class Lines:
    """All long products in the bound use specified binary64 loops."""
    def __init__(self,temp):
        lib=Path(temp)/'range.so'
        cmd=['c++','-std=c++17','-O3','-fno-fast-math','-ffp-contract=off','-fno-math-errno','-fPIC','-shared',str(CODE),'-o',str(lib)]
        subprocess.run(cmd,check=True)
        self.native=ct.CDLL(str(lib))
        P=ct.c_void_p
        I=ct.c_int
        for which in ['multiply','waves']:
            m=getattr(self.native,which)
            m.argtypes=[I,I,I,P,P,P]
            m.restype=None
        assert self.native.precision_check()==1
        self.flags=cmd[1:-3]
        self.compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0]
    def mat(self,a,b):
        m,k=a.shape
        n=b.shape[1]
        assert k==len(b) and 0<k<=2054 and 0<n<1000000
        a,b=[np.ascontiguousarray(z,dtype=np.complex128) for z in (a,b)]
        r=np.empty((m,n),complex)
        self.native.multiply(m,k,n,a.ctypes.data,b.ctypes.data,r.ctypes.data)
        return r
    def wave(self,t,f):
        t,f=[np.ascontiguousarray(a,dtype=np.float64) for a in (t,f)]
        assert np.max(abs(t))<17 and np.max(abs(f))<2.61
        y=np.empty((len(t),len(f),H),dtype=complex)
        self.native.waves(len(t),len(f),D,t.ctypes.data,f.ctypes.data,y.ctypes.data)
        return y

def digest(x):
    a=np.ascontiguousarray(x)
    return dict(shape=list(a.shape),dtype=a.dtype.str,sha256=hashlib.sha256(a.tobytes(order='C')).hexdigest())

def change():
    # derive both basis changes in rationals, rounding only the final elements.
    def identity(n):return [[F(int(j==k)) for k in range(n)] for j in range(n)]
    A=[[comb(ORD-1,j)*x**j*(1-x)**(ORD-1-j) for j in range(ORD)] for x in FC]
    B=[a+b for a,b in zip(A,identity(ORD))]
    for j in range(ORD):
        B[j]=[b/B[j][j] for b in B[j]]
        for i in range(ORD):
            if i!=j:B[i]=[b-B[i][j]*v for b,v in zip(B[i],B[j])]
    assert [row[:ORD] for row in B]==identity(ORD)
    inv=[row[ORD:] for row in B]
    assert max(sum(map(abs,row)) for row in inv)<236
    # (peak/150)^r on peak in [60,150] has these Bernstein coefficients of degree five.
    amp=[[sum(F(comb(j,l)*comb(D-j,r-l),comb(D,r))*F(2,5)**(r-l)
                   for l in range(r+1)) for r in range(D+1)] for j in range(D+1)]
    assert all(0<u<=1 for row in amp for u in row)
    return np.array(inv,float),np.array(amp,float)

def error_budget(G,t,E,edges):
    # Use independent, loose 1-norm ceilings. The largest sum uses fewer than 9 million binary64 additions.
    assert len(t)==2054 and E.shape==(650,len(t)) and np.isfinite(E).all()
    assert max(abs(t))<17 and np.max(abs(E.real)+abs(E.imag))<3.4
    norms={k:float(np.sum(abs(a.real)+abs(a.imag))) for k,a in G.items()}
    assert norms['SS']<3.95 and norms['SR']<3.59 and norms['RR']<3.47
    assert all(a.shape==(2054,2054) for a in G.values())
    s=G['SS'].sum()
    assert abs(s-1)<1e-6 and 0<150/UM<.061
    b=F(61,1000)
    dim=F(7,2)
    copper=F(36,5);quadratic=F(7,2)
    dwidth=F(12,1000)
    assert max(np.diff(edges))<float(dwidth)-1.e-8
    # Maximize the absolute nodal polynomial by 256 closed rational subintervals.
    prod=max(math.prod(max(abs(F(j,256)-x),abs(F(j+1,256)-x)) for x in FC) for j in range(256))
    assert 2*math.pi*max(abs(t))<104
    dsum=dim*sum(b**r*(copper+(2**r-2)*quadratic)*(104*r)**ORD/factorial(r) for r in range(1,D+1))
    freq=dsum*dwidth**ORD*prod/factorial(ORD)
    amp=dim*(copper+quadratic*(2**(D+1)+2))*b**(D+1)/factorial(D+1)
    assert freq<F(1,10000000) and amp<F(1,10000000)
    energy=F(999,1000)-copper*b-quadratic*b*b
    assert energy>F(1,2)
    return dict(input_norms=norms,baseline=s.real,multiplier_max=.061,energy_real_part_min=float(energy)-1e-7,
        interpolation_max=float(freq)*1.0001,product_bound=float(prod)*1.0001,expansion_max=float(amp)*1.0001,
        arithmetic_budget=SLACK-2.1e-7,total_allowance=SLACK)

def powers(h,mat,t,f,G):
    # Laurent series of (i sin(theta))^r/r! and its conjugate. Include every mixed term of total degree <= D.
    ph=h.wave(t,f)
    n=len(t)
    x=ph.reshape(n,-1)
    sr=h.mat(G['SR'],x).reshape(ph.shape)
    rr=h.mat(G['RR'],x).reshape(ph.shape)
    p0,p1=mat
    tab=np.empty((n,len(f),len(KINDS)),dtype=complex)
    ratio=F(150)/F(float(UM))/2
    factors={(r,k):float((-1)**((r-k)//2)*comb(r,(r+k)//2)*ratio**r/factorial(r)) for r,k in KINDS}
    for num,(r,k) in enumerate(KINDS):
        if r==0:
            tab[:,:,num]=p0
            continue
        a=factors[r,-k]*sr[:,:,D+k]+factors[r,k]*(ph[:,:,D+k]*p1)
        for s in range(1,r):
            for j in range(-s,s+1,2):
                if abs(k-j)<=r-s:
                    a+=factors[s,j]*factors[r-s,j-k]*(ph[:,:,D+j]*rr[:,:,D+k-j])
        tab[:,:,num]=a
    return tab

def poly(E,t,G,engine,cells):
    # All times are centered on the same epoch. Adjacent cells share their endpoint exactly.
    T,B=change()
    w=np.ones((len(t),1),complex)
    base=engine.mat(G['SS'],w)
    partner=engine.mat(G['SR'].T.conj(),w)
    a0=engine.mat(E,base)[:579,0]
    initial=np.sqrt(np.mean(a0.real**2+a0.imag**2))
    assert initial>.0001
    ref=a0/(initial*1.0001)
    assert np.mean(ref.real**2+ref.imag**2)<.9999
    for left in range(0,len(cells),3):
        q=cells[left:left+3]
        f=np.array([float(F(a)+(F(b)-F(a))*u) for _,a,b in q for u in FC])
        A=powers(engine,(base,partner),t,f,G)
        Y=engine.mat(E,A.reshape(len(t),-1)).reshape(len(E),len(q),ORD,-1)
        for j,(k,a,b) in enumerate(q):
            vals=Y[:,j].transpose(1,0,2).copy().reshape(ORD,-1)
            C=engine.mat(T,vals).reshape(ORD,len(E),-1)
            full=np.zeros((D+1,ORD,len(E),H),complex)
            for i,(degree,h) in enumerate(KINDS):
                full[degree,:,:,D+h]=C[:,:,i]
            W=engine.mat(B,full.reshape(D+1,-1)).reshape(full.shape)
            assert np.isfinite(W).all() and np.max(abs(W))<1
            yield k,a,b,W,ref,initial

def bounds(k,a,b,W,ref,det):
    signal=W[:,:,579+k]
    angle=signal[:,:,D+1].mean()
    direction=angle.conjugate()/(abs(angle)*1.00001)
    assert direction.real**2+direction.imag**2<.999999
    peak=(direction*signal[:,:,D+1]).real
    mods=np.sqrt(signal.real**2+signal.imag**2)
    unwanted=mods.sum(-1)-mods[:,:,D+1]
    bg=W[:,:,:579]
    rms=np.sqrt(np.mean(bg.real**2+bg.imag**2,axis=2))
    upper=rms.sum(-1)
    lower=(ref.conj()*bg[:,:,:,D]).mean(2).real-(upper-rms[:,:,D])
    numerator=peak-unwanted-SLACK
    candidate=numerator/(upper+SLACK)
    worst=np.unravel_index(candidate.argmin(),candidate.shape)
    assert np.max(abs(ref))<25
    return dict(k=k,frequency_interval=[a,b],tested=det.f[det.w][k],
        signal_min=float(numerator.min()),control_min=lower.min()-SLACK,
        control_max=upper.max()+SLACK,coefficient_by_amplitude=candidate.min(axis=1),
        worst_indices=worst,M_lower=float(candidate.min())-1e-8,
        nominal_gap_over_3p85=float(((peak-unwanted)-2.85*upper).min()/3.85))

def check_points(k,a,b,W,det,G,observations,checks):
    # Direct evaluation does not use the amplitude expansion or frequency interpolation.
    tests=[(i,f) for i,f in enumerate(observations['frequencies_Hz']) if a<=f<=b]
    if k%5==2:tests.append((-1,.643*b+.357*a))
    for i,f in tests:
        for peak in ([60,100,150] if i>=0 else [61,87,108,149]):
            x=(f-a)/(b-a)
            y=(peak-60)/90
            shape=lambda q,n:np.array([comb(n,j)*q**j*(1-q)**(n-j) for j in range(n+1)])
            p=shape(y,D)
            v=shape(x,ORD-1)
            coef=(p[:,None]*v).ravel().dot(W.reshape(len(p)*len(v),-1)).reshape(650,H)
            z=coef.dot(np.exp(1j*np.outer(np.arange(-D,D+1),PHASE)))
            ratio=abs(z[579:]).max(0)/np.sqrt(np.mean(abs(z[:579])**2,axis=0))
            if i>=0:
                r=observations['cases']['rigid_'+str(peak)]['detail']['M']
                ref=np.array(r).reshape(-1,20)[i]
                checks['grid_abs_error']=max(checks['grid_abs_error'],float(max(abs(ratio-ref))))
                checks['grid_count']+=len(ref)
            else:
                d=wave(det.t,f,peak)-1
                raw=numerator(G,d)
                Z=det.A.dot(raw[0])
                u=abs(Z[det.w]).max(0)/np.sqrt(np.mean(abs(Z[det.ctrl])**2,axis=0))
                checks['interior_abs_error']=max(checks['interior_abs_error'],float(max(abs(ratio-u))))
                checks['interior_count']+=len(u)
                checks['interior_spectral_error']=max(checks['interior_spectral_error'],float(abs(z-np.vstack([Z[det.ctrl],Z[det.w]])).max()))

def run(work,limit=None):
    assert sha(PLAN)=='714c5d3960ab305368a2a409a00cc0f78c8f44924444f713d01ddce07dfd18f5'
    if not __debug__ or sys.flags.optimize:raise ValueError("Run without Python optimization")
    for name in NAMES:
        z=read(work/'tile.json')['bands'][name]
        assert z['history_sha256']==sha(work/(name+'.npz'))
    observations=read(HERE/'challenge.json')
    assert observations['products']==sha(work/'products.json')
    assert observations['detector']==sha(HERE/'response.py') and observations['code']==sha(HERE/'challenge.py')
    t,products=load_products(work)
    G=sums(products)
    del products
    det=Detector(t)
    E=np.ascontiguousarray(np.vstack([det.A[det.ctrl],det.A[det.w]]))
    grid=det.f[det.w]
    edges=np.r_[np.nextafter(2.06,0.),(grid[1:]+grid[:-1])/2,np.nextafter(2.60,3.)]
    assert F(edges[0])<F(206,100) and F(edges[-1])>F(260,100)
    assert len(edges)==72 and np.all(np.diff(edges)>.003)
    cells=[(i,float(a),float(b)) for i,(a,b) in enumerate(zip(edges,edges[1:]))]
    budget=error_budget(G,t,E,edges)
    print('bounds',budget,flush=True)
    data={k:digest(x) for k,x in dict(**G,t=t,weight_matrix=E,frequencies=grid,scale=np.array([UM])).items()}
    pins=HERE/'range_inputs.json'
    if data!=read(pins)['inputs']:raise ValueError("Different numerical instance. Compare input arrays before making a new claim.")
    ver=dict(grid_abs_error=0,grid_count=0,interior_abs_error=0,interior_count=0,interior_spectral_error=0)
    blocks=[];start=time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        e=Lines(tmp)
        for k,a,b,W,ref,initial in poly(E,t,G,e,cells[:limit]):
            r=bounds(k,a,b,W,ref,det)
            blocks.append(r)
            check_points(k,a,b,W,det,G,observations,ver)
            if k%6==0 or k==70:
                print(k,round(time.monotonic()-start,2),r['M_lower'],r['control_min'],ver,flush=True)
    if limit is not None:return
    assert ver['interior_count']==1120 and ver['interior_spectral_error']<1.e-7
    assert ver['grid_count']==4500 and max(ver['grid_abs_error'],ver['interior_abs_error'])<1.e-4
    assert len(blocks)==71 and [o['k'] for o in blocks]==list(range(71))
    M=min(b['M_lower'] for b in blocks)
    floor=min(b['control_min'] for b in blocks)
    margin=min(b['nominal_gap_over_3p85'] for b in blocks)
    result=dict(plan=sha(PLAN),code=sha(Path(__file__)),kernel=sha(CODE),grid=sha(HERE/'challenge.json'),
        products=sha(work/'products.json'),tile=sha(work/'tile.json'),inputs=data,degree=D,nodes=[str(v) for v in FC],
        compiler=e.compiler,compile_flags=e.flags,python_optimization=sys.flags.optimize,numpy_version=np.__version__,pins=sha(pins),checks=ver,budget=budget,interval_Hz=[2.06,2.60],peak_um=[60,150],
        phases='arbitrary initial phase',signal_ordinates=len(grid),control_ordinates=int(sum(det.ctrl)),arithmetic_assumptions=sha(LIMITS),
        claim='One imposed rigid modeled return on the specified Gram arrays. Does not cover other motion, effective reflectivity, or the three additional criteria.',
        baseline_control_rms=initial,passes=bool(M>2.85 and floor>0),M_lower=M,control_rms_lower=floor,nominal_equality_margin_unrounded_target=margin,cells=blocks)
    print('final',M,margin,floor,flush=True)
    return simple(result)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--work',type=Path,required=True)
    arg.add_argument('--out',type=Path)
    arg.add_argument('--probe',type=int)
    a=arg.parse_args()
    result=run(a.work,a.probe)
    if result is not None:save(a.out,result)

