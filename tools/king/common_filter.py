"""Common phase responses for all shifts and references.
https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690045022
Run from the public repository with tools/replay present.
"""
import argparse,hashlib,json,os,sys
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from scipy.linalg.blas import zgemm

def product(x,y):
    if y.ndim==1:return np.einsum('ij,j->i',x,y)
    if x.shape[-1]==0:return np.zeros((len(x),y.shape[1]),complex)
    z=zgemm(1.,x,y)
    assert np.isfinite(z).all()
    return z
from scipy.linalg import cholesky,solve_triangular
from scipy.fft import fft,ifft
from importlib.util import spec_from_file_location,module_from_spec
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690045022'
N=9999
SEED=124319
PHASES=np.arange(24)*np.pi/12
RECIPE=('adjacent','along',.48,'whitened')
DQ=[.05,.5,.95]

def load_reference(root):
    spec=spec_from_file_location('frozen_replay',root/'score.py')
    obj=module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def phases(n,day):
    # one real orthogonal circulant per date and draw, held common over all selected sites and both physical channels.
    p=(n-1)//2
    rng=np.random.default_rng(SEED+int(day))
    out=np.ones((N+1,n),complex)
    out[1:,1:p+1]=np.exp(1j*rng.uniform(-np.pi,np.pi,size=(N,p)))
    out[:,-p:]=out[:,p:0:-1].conj()
    return out

def F(y):
    return fft(y,axis=0,norm='ortho',workers=1)

def direct(s,b,resp,a,y,whitened):
    z=ifft(resp[:,None]*F(y),axis=0,norm='ortho',workers=1)
    if whitened:
        refs=z[:,-32:]
        cov=product(refs,refs.conj().T)/32
        chol=cholesky(.75*cov+.25*cov.trace().real/len(y)*np.eye(len(y)),lower=True)
    else:chol=None
    return s.statistic(s.whiten(a,chol),s.whiten(z[:,:33],chol))

def components(y,weighted):
    # Use a common scale to avoid ill-conditioned tiny power units. It cancels in the correlation.
    if not weighted:return np.empty((len(y),0),dtype=complex)
    r=y[:,-32:]
    gram=product(r.conj().T,r)
    ridge=gram.trace().real/(3*len(y))
    l=cholesky(gram+ridge*np.eye(gram.shape[0]),lower=True)
    return solve_triangular(l,r.conj().T,lower=True).conj().T

def evaluate(U,a,y,W):
    """Work in the original basis. W W* is the subtracted term in the scaled inverse covariance."""
    na=np.sum(abs(a)**2,axis=0)
    Ap=F(a)
    def inv(v):
        return v-product(W,product(W.conj().T,v))
    y0=y[:,:33]
    WY=inv(y0)
    Wa=inv(a[:,0])
    ny=np.sum(y0.conj()*WY,axis=0).real
    deno=np.broadcast_to(na,(len(U),len(na))).copy()
    if W.size:
        pieces=(Ap.conj()[:,:,None]*F(W)[:,None,:]).reshape(len(a),-1)
        for i in range(0,len(U),128):
            sl=slice(i,i+128)
            z=product(U[sl],pieces).reshape(len(U[sl]),len(na),-1)
            deno[sl]-=np.sum(abs(z)**2,axis=2)
    assert np.min(ny)>0 and np.min(deno)>0
    Z=product(U,Ap.conj()*F(WY))
    score=abs(Z)**2/(ny*deno)
    za=product(U,Ap[:,0].conj()*F(Wa))
    return score,Z[:,0],za,deno[:,0],WY[:,0],Wa

def perc(u):return np.quantile(u,[.05,.5,.95]).tolist()
def count(x):return int(np.sum(x))
def summarise(scores,rms,power):
    assert np.all(np.isfinite(scores)) and scores.min()>=0 and scores.max()<=1+1.e-10
    rank=np.sum(scores[:,1:]<scores[:,:1],axis=1)
    ties=np.sum(scores[:,1:]==scores[:,:1],axis=1)
    gate=(rank>=31)&(rank>rms)&(rank>power)
    central=scores[1:,0]
    match=central>=scores[0,0]
    actual=dict(rank=int(rank[0]),rms=rms,power=power,score=float(scores[0,0]),passed=bool(gate[0]))
    return dict(original=actual,score_quantiles=perc(central),rank_quantiles=perc(rank[1:]),
         histogram=np.bincount(rank[1:],minlength=33).tolist(),ties=count(ties[1:]>0),
         rank_gate=count(gate[1:]),score_reached=count(match),both=count(gate[1:]&match),
         excess95=bool((~match).mean()>=.95)),dict(gate=gate[1:],match=match,both=gate[1:]&match)

def inject(s,b,a,y,U,score,moments,power,ordinary):
    z,za,n,wy,wa=moments
    atom=a[:,0]
    yn=y[:,0]
    ratio=np.linalg.norm(yn)/np.linalg.norm(atom)
    factor=ratio*np.exp(1j*PHASES)
    runs={}
    worst=0.
    for strength in [.25,1.,'pure']:
        beta=0 if strength=='pure' else 1
        alphas=[ratio]if not beta else factor*strength
        sets=[]
        for p,alpha in enumerate(alphas):
            model=beta*yn+alpha*atom
            dy=np.vdot(model,beta*wy+alpha*wa).real
            v=score.copy()
            v[:,0]=abs(beta*z+alpha*za)**2/(n*dy)
            rms=float(np.sqrt(np.mean(abs(model)**2)+beta*max(0,b.rms[0]**2-np.mean(abs(yn)**2))))
            r=int(np.sum(b.rms[1:33]<rms))
            row,_=summarise(v,r,power)
            sets.append(row)
            if p in [0,11,19]:
                inserted=y.copy()
                inserted[:,0]=model
                for q in [0,2025]:
                    ref=direct(s,b,U[q],a,inserted,not ordinary)
                    worst=max(worst,float(abs(ref-v[q]).max()))
        runs[str(strength)]=sets
    return runs,worst

def repeat(root,date,s):
    src=s.Acquisition(date,root)
    b=src.banks['adjacent']
    y=b.y
    assert y.shape[1]==131
    a=s.center(np.exp(1j*b.geometry['along'][:,:33]*(43/.48)))
    U=phases(len(y),date)
    fr=abs(F(a[:,0]))**2
    w=fr/fr.sum()
    k=int(np.argmax(w))
    info=dict(day=date,training=(date==s.DATES[0]),input_sha256=s.sha(root/(date+'.npz')),
        seed=SEED+int(date),n=len(y),dominant_bin=int(np.rint(np.fft.fftfreq(len(y))[k]*len(y))),dominant_fraction=float(w[k]),
        effective_bins=float(1/np.sum(w*w)),spectrum=w.tolist(),measured={})
    # Cross-channel verification with direct transforms of both real components.
    t=U[123][:,None]
    seq=ifft(t*F(y.real),axis=0,norm='ortho')+1j*ifft(t*F(y.imag),axis=0,norm='ortho')
    def cov_errors(z):
        return float(np.linalg.norm(product(z.conj().T,z)-product(y.conj().T,y))/np.linalg.norm(product(y.conj().T,y)))
    info['check_space']=cov_errors(seq)
    info['check_frequency']=float(np.linalg.norm(F(seq)-t*F(y))/np.linalg.norm(y))
    assert max(info['check_space'],info['check_frequency'])<1e-11
    masks={}
    for method in ('whitened','ordinary'):
        weighted=method=='whitened'
        W=components(y,weighted)
        v,r,p=src.positions((*RECIPE[:3],method),'King')
        score,*moments=evaluate(U,a,y,W)
        np.testing.assert_allclose(score[0],v,rtol=1.e-10,atol=1.e-12)
        raw,ind=summarise(score,s.rank(r)['beaten'],s.rank(p)['beaten'])
        referr=max(float(np.abs(direct(s,b,U[j],a,y,weighted)-score[j]).max()) for j in range(1,13))
        adds,check=inject(s,b,a,y,U,score,moments,raw['original']['power'],not weighted)
        assert adds['pure'][0]['original']['score']>.9999999
        assert max(referr,check)<1.e-9
        info['measured'][method]=dict(result=raw,injected=adds,
                first12_max_difference=referr,injected_max_difference=check)
        masks[method]=ind
    return info,masks

def main(root):
    s=load_reference(root)
    assert s.DATES==('20240916','20241004','20250602')
    rows,m=zip(*(repeat(root,date,s)for date in s.DATES))
    result={}
    for method in ['whitened','ordinary']:
        a,b=[v['measured'][method]for v in rows[1:]]
        ma,mb=[v[method]for v in m[1:]]
        fractions={k:dict(paired_count=count(ma[k]&mb[k]),paired_fraction=float(np.mean(ma[k]&mb[k])),
                    product=float(ma[k].mean()*mb[k].mean())) for k in ma}
        sensitivity={k:sum(x['excess95'] and y['excess95'] for x,y in zip(a['injected'][k],b['injected'][k]))
                       for k in ['0.25','1.0','pure']}
        original95=all(x['result']['excess95']for x in(a,b))
        calibrated=sensitivity['1.0']>=20
        passes=all(x['result']['original']['passed']for x in(a,b))
        low=fractions['gate']['paired_fraction']<.05
        result[method]=dict(registered=(method=='whitened'),retention=fractions,sensitivity=sensitivity,original95=original95,
                calibrated=calibrated,low_gate_fraction=low,both_original_ranks_pass=passes,
                phase_specific=bool(calibrated and passes and low and original95))
    return dict(plan=PLAN,replay=s.sha(root/'score.py'),n=N,recipe=list(RECIPE),quantiles=DQ,dates=list(rows),combined=result,
             interpretation='Fixed controls applied to known outcomes, not exchangeable nulls. This check does not re-select a recipe or test a new field location.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',type=Path,default=Path(__file__).resolve().parents[1]/'replay')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    data=main(a.replay)
    for row in data['dates']:
        x=row['measured']['whitened']
        print(row['day'],row['dominant_bin'],row['dominant_fraction'],row['effective_bins'],x['result'],x['first12_max_difference'],x['injected_max_difference'])
    print(data['combined'])
    if a.verify:
        assert json.loads(a.out.read_bytes())==data
    else:a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(hashlib.sha256(a.out.read_bytes()).hexdigest())

