"""Second implementation from the measured arrays, without the replay code.
https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690045022
"""
from pathlib import Path
import sys,json,hashlib,os
for v in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
from scipy.linalg import solve_triangular, cholesky
from scipy.fft import fft,ifft

def energy(x):return np.sum(x.real*x.real+x.imag*x.imag,axis=-1)
def corr(a,x):
    return np.abs(np.einsum('...ij,ij->...i',a.conj(),x))**2/energy(a)/energy(x)
def centered(x):return x-x.mean(axis=-1,keepdims=True)
def ranks(q):return np.sum(q[...,1:]<q[...,:1],axis=-1)

def check(folder,record):
    # apply the inverse isometry to each template and whiten with the original dense factor.
    path=folder/(record['day']+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record['input_sha256']
    with np.load(path,allow_pickle=False)as obs:
        a=centered(np.exp((43j/.48)*obs['adjacent_along'][:,:33].T))
        v=obs['adjacent_shift'].copy()*obs['spacing']
        v-=np.median(v[:,-32:],axis=1,keepdims=True)
        x=(v[:,:,0]+1j*v[:,:,1]).T
        n=x.shape[1]
        floor=max(ranks(energy(x[:33])),ranks(obs['power'][:33]),30)
        x=centered(x)
    y=x[:33]
    refs=x[-32:]
    C=np.einsum('rt,ru->tu',refs,refs.conj())/32.
    L=cholesky(.75*C+.25*np.mean(np.diag(C).real)*np.eye(n),lower=True)
    def whiten(h):return solve_triangular(L,h.reshape(-1,n).T,lower=True).T.reshape(h.shape)
    yw=whiten(y)
    A=fft(a,axis=-1)
    h=(n-1)//2
    gen=np.random.default_rng(124319+int(record['day']))
    weighted=[]
    ordinary=[]
    for first in range(0,9999,32):
        u=gen.uniform(-np.pi,np.pi,(min(9999-first,32),h))
        r=np.ones((len(u),n),complex)
        r[:,1:h+1]=np.cos(u)-1j*np.sin(u)
        r[:,-h:]=np.cos(u[:,::-1])+1j*np.sin(u[:,::-1])
        s=ifft(A*r[:,None,:],axis=-1)
        ordinary.append(corr(s,y))
        weighted.append(corr(whiten(s),yw))
    masks={}
    for method,sets,q0 in [('whitened',weighted,corr(whiten(a),yw)),('ordinary',ordinary,corr(a,y))]:
        q=np.vstack(sets)
        result=record['measured'][method]['result']
        np.testing.assert_allclose(q0[0],result['original']['score'],atol=1e-13,rtol=0)
        R=ranks(q)
        assert np.bincount(R,minlength=33).tolist()==result['histogram']
        np.testing.assert_allclose(np.quantile(q[:,0],[.05,.5,.95]),result['score_quantiles'],atol=1e-13,rtol=0)
        gate=R>floor
        reach=q[:,0]>=q0[0]
        masks[method]=dict(gate=gate,match=reach,both=gate&reach)
        assert [int(np.sum(a))for a in masks[method].values()]==[result[k]for k in ['rank_gate','score_reached','both']]
        print(record['day'],method,'all ranks, quantiles and thresholds agree')
    return masks

if __name__=='__main__':
    p=Path(__file__).resolve().parent
    folder=Path(sys.argv[1])if len(sys.argv)>1 else p.parent/'replay'
    summary=json.loads((p/'common_filter.json').read_bytes())
    _,october,june=[check(folder,r)for r in summary['dates']]
    for method in october:
        for k,v in october[method].items():
            assert int((v&june[method][k]).sum())==summary['combined'][method]['retention'][k]['paired_count']
    print('Paired counts agree for both methods.')

