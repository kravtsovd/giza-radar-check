"""Band and group sensitivity on one public presentation image.
https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7690633176
https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau
Use full-8848.png, from the source identified by display_pair_plan.json.
"""
import argparse,os,hashlib,itertools,json
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
from PIL import Image
from display import palette,PLAN,sha
DESIGN='https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7690633176'
CUTS=(0,1,2,4,'full')
TARGET={'H':26,'V':14,'O':18}
BOUND=[.82,.85,.1]
NSHIFT=1999
GROUPS=[(0,)+a for a in itertools.combinations(range(1,8),3)]
COMBS=np.array([[float(j in g)for j in range(8)]for g in GROUPS])
UPPER=np.triu_indices(8,k=1)
assert GROUPS[0]==(0,1,2,3) and len(GROUPS)==35

def strips(im,n):
    x=np.array([q.mean(axis=1) for q in np.array_split(im,n,axis=1)])
    assert x.shape==(n,im.shape[0])
    t=np.arange(x.shape[1],dtype=float)
    t-=t.mean()
    y=x-x.mean(axis=1,keepdims=True)
    y-=np.sum(t*y,axis=1,keepdims=True)*t/np.sum(t*t)
    assert np.max(abs(y.mean(axis=1)))<1.e-12 and np.max(abs((y*t).mean(axis=1)))<1.e-10
    return y

def analytic(z,bin_index,cut):
    n=z.shape[-1]
    freq=np.fft.fft(z,axis=1)
    k=np.arange(n)
    mask=(k>0)&(2*k<n)
    if cut!='full':
        mask&=abs(k-bin_index)<=cut
    vals=np.fft.ifft(freq*mask*2,axis=1)
    a=np.abs(vals)
    assert a.min()>1.e-12
    return vals/a,float(a.min()),int(mask.sum())

def plv(u):
    corr=np.einsum('it,jt->ij',u,u.conj())/u.shape[-1]
    return float(np.mean(np.abs(corr[np.triu_indices(len(u),1)])))

def circular(u,offsets):
    # y_i(t) = x_i(t + offset_i) uses packet i minus packet j as the correlation lag.
    n=u.shape[-1]
    tf=np.fft.fft(u,axis=-1)
    cc=np.fft.ifft(tf[:,None,:]*tf.conj()[None,:,:],axis=-1)/n
    shifts=(offsets[:,:,None]-offsets[:,None,:])%n
    a=np.arange(8)
    corr=cc[a[None,:,None],a[None,None,:],shifts]
    errors=[]
    for k in [0,1,2,49,95,203,589,1273,1999]:
        z=np.array([np.roll(x,-j)for x,j in zip(u,offsets[k])])
        direct=np.einsum('it,jt->ij',z,z.conj())/n
        errors.append(float(abs(corr[k]-direct).max()))
    assert max(errors)<2e-13
    return corr,max(errors)

def sync(C):
    # Circular residuals are unwrapped locally around the leading eigenvector, then one constrained linear solve.
    strength,V=np.linalg.eigh(C)
    v=V[:,:,-1]
    phases=np.angle(v*np.conj(v[:,:1]))
    residual=np.angle(C*np.exp(-1j*(phases[:,:,None]-phases[:,None,:])))
    w=np.abs(C)
    L=np.eye(8)[None,:,:]*w.sum(axis=2)[:,:,None]-w
    rhs=np.sum(w*residual,axis=-1)
    inc=np.linalg.solve(L[:,1:,1:],rhs[:,1:,None])[:,:,0]
    phases[:,1:]+=inc
    assert np.max(abs(phases[:,0]))<1.e-12
    return np.exp(1j*phases),float(np.min(strength[:,-1]-strength[:,-2]))

def group_scores(q):
    av=np.einsum('ij,kj->ik',q,COMBS)/4
    bv=np.einsum('ij,kj->ik',q,1-COMBS)/4
    distance=abs(av-bv)
    win=distance.argmax(axis=-1)
    def pick(k):
        a=av[np.arange(len(av)),k]
        b=bv[np.arange(len(av)),k]
        err=np.pi-abs(np.angle(a*np.conj(b)))
        strength=np.minimum(abs(a),abs(b))
        return dict(ra=abs(a),rb=abs(b),error=err,ok_phase=(err<=.10)&(strength>1e-12),
                ok_length=strength>=.85,split=np.broadcast_to(k,len(av)))
    return pick(win),pick(0)

def pct(x):return [float(t)for t in np.quantile(x,[.05,.5,.95])]
def summary(values,plvs):
    joint=values['ok_phase']&values['ok_length']
    all3=joint&(plvs>=.82)
    rows={k:float(values[k][0]) for k in ('ra','rb','error')}
    rows.update(group_A_zero_based=GROUPS[values['split'][0]],ok_angle=bool(values['ok_phase'][0]),
        ok_length=bool(values['ok_length'][0]),passes_all3=bool(all3[0]))
    count={k:int(v[1:].sum())for k,v in dict(angle=values['ok_phase'],lengths=values['ok_length'],
            groups=joint,all3=all3).items()}
    control=dict(count=count,offset_rad=pct(values['error'][1:]),minimum_length=pct(np.minimum(values['ra'][1:],values['rb'][1:])))
    return dict(original=rows,control=control,
         decision=bool(all3[0]and count['all3']<NSHIFT*.05))

def analyze(field,channel,index):
    gen=np.random.default_rng(251204+index)
    offsets=np.zeros((1+NSHIFT,8),dtype=int)
    offsets[1:,1:]=gen.integers(0,len(field),size=(NSHIFT,7))
    pre={j:strips(field,j)for j in range(6,17)}
    out=[]
    for band in CUTS:
        h=TARGET[channel]
        y,small,m=analytic(pre[8],h,band)
        corr,verify=circular(y,offsets)
        pi=np.mean(np.abs(corr[:,UPPER[0],UPPER[1]]),axis=1)
        if band==0:assert np.max(abs(pi-1))<2.e-13
        unit,gap=sync(corr)
        win,split=group_scores(unit)
        byn={str(k):plv(analytic(v,h,band)[0])for k,v in pre.items()}
        assert abs(byn['8']-pi[0])<1e-13
        out.append(dict(band=band,n_bins=m,minimum_envelope=small,eigenvalue_gap_min=gap,check_max=verify,
            mean_plv=float(pi[0]),by_n=byn,observed_phases_rad=np.angle(unit[0]).tolist(),
            control_quantiles=pct(pi[1:]),controls_above_082=int((pi[1:]>=.82).sum()),
            selected=summary(win,pi),first_half=summary(split,pi)))
    return dict(channel=channel,seed=251204+index,panel_shape=list(field.shape),center_bin=TARGET[channel],
                  decision=out[1]['selected']['decision'],rows=out)

def run(path):
    site=PLAN['Khafre']
    src=PLAN['sources'][site['hvo']]
    assert sha(path)==src['sha256']
    frame=np.asarray(Image.open(path).convert('RGB'),float)
    out=dict(plan=DESIGN,source=src,comparisons=NSHIFT,thresholds=BOUND,quantiles=[.05,.5,.95],data=[])
    for i,channel in enumerate('HVO'):
        field=palette(frame,site['channel'][i],site['bars'][i])[0][0]
        out['data'].append(analyze(field,channel,i))
    out['all_pass']=all(c['decision']for c in out['data'])
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frame',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=run(a.frame)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for item in result['data']:
        print(item['channel'],item['decision'])
    print(sha(a.out))

