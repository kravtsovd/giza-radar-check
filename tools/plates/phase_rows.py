"""Row-matched controls on the same three color panels.
https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7690686098
Same phase definitions and image as phase_groups.py. No added noise or new acquisition.
"""
from pathlib import Path
import argparse,json,hashlib
import phase_groups as p
from phase_groups import np
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7690686098'
H=1999

def energy(u):
    return float(np.sum(abs(u)**2))

def signals(x,k):
    n=x.shape[-1]
    spec=np.fft.fft(x,axis=-1)
    mask=(np.abs(np.arange(n)-k)<=1)
    u=np.fft.ifft(2*spec*mask,axis=-1)
    return u

def score(arr):
    u=arr/np.abs(arr)
    assert np.isfinite(u).all()
    matrix=np.einsum('nit,njt->nij',u,u.conj())/u.shape[-1]
    value=abs(matrix[:,p.UPPER[0],p.UPPER[1]]).mean(axis=1)
    phase,g=p.sync(matrix)
    selected,_=p.group_scores(phase)
    r=np.minimum(selected['ra'],selected['rb'])
    err=selected['error']
    return np.c_[value,r,err]

def describe(v):
    return dict(pair_lock=float(v[0]),min_length=float(v[1]),angle_error=float(v[2]))

def summary(v,target):
    z=v[:,0]
    g=(v[:,1]>=.85)&(v[:,2]<=.1)
    # The aligned case can differ from itself in floating-point summation.
    reaches=int((z>=target-1.e-12).sum())
    return dict(n=len(z),pair_q05_median_q95=p.pct(z),pair_as_high=reaches,reach_fraction=reaches/len(z),
                nearly_equal=int((abs(z-target)<=1.e-12).sum()),pair_above_082=int((z>=.82).sum()),both_groups=int(g.sum()),
                all3=int((g&(z>=.82)).sum()))

def trial(analytic,slope,perms):
    # recenter only the changed residuals. Holding the sum fixed also retains negative dependence between residuals.
    mean=analytic.mean(axis=0)
    nuisance=slope[:,None]*mean
    diff=analytic-nuisance
    assert abs(diff.sum(axis=0)).max()<1.e-12
    j,n=analytic.shape
    original=score(analytic[None])[0]
    remain=score(diff[None])[0]
    common=np.repeat(np.arange(n)[:,None],j,axis=1)
    out=dict(slope=slope.tolist(),original=describe(original),residual=describe(remain),
        predicted_energy=energy(nuisance)/energy(analytic),residual_energy=energy(diff)/energy(analytic),
        interference=float(2*np.vdot(diff,nuisance).real)/energy(analytic))
    assert abs(out['predicted_energy']+out['residual_energy']+out['interference']-1)<1.e-11
    small=1e15;largest=0.
    for label,steps in [('common',common),('individual',perms)]:
        scores=[]
        for i in range(0,len(steps),48):
            take=steps[i:i+48]
            y=diff[np.arange(j)[None,:,None],(np.arange(n)+take[:,:,None])%n]
            v=nuisance+y-y.mean(axis=1,keepdims=True)
            largest=max(largest,float(abs(v.mean(axis=1)-mean).max()))
            small=min(small,float(abs(v).min()))
            assert small>1.e-13
            scores.append(score(v))
        a=np.vstack(scores)
        if label=='common':np.testing.assert_allclose(a[0],original,atol=1e-11,rtol=0)
        out[label]=summary(a,original[0])
    out['minimum_amplitude']=small
    out['max_profile_error']=largest
    assert largest<1e-13
    out['clears_both']=all(out[k]['reach_fraction']<.05 for k in ('common','individual'))
    return out

def panel(field,ch,idx,reference):
    x=p.strips(field,8)
    k=p.TARGET[ch]
    a=signals(x,k)
    rest=x-a.real
    avg=np.mean(rest,axis=0)
    slopes=(rest*avg).sum(axis=1)/(avg**2).sum()
    assert abs(slopes.mean()-1.)<1.e-12
    spec=np.fft.rfft(rest,axis=-1)
    assert abs(spec[:,k-1:k+2]).max()<1.e-11
    gen=np.random.default_rng(251224+idx)
    steps=gen.integers(0,len(field),size=(H,8))
    result=dict(channel=ch,center=k,seed=251224+idx,equal=trial(a,np.ones(8),steps),by_slope=trial(a,slopes,steps))
    bank=score(np.array([signals(x,b)for b in range(12,37)]))
    for key,val in [('mean_plv',bank[k-12,0]),('channel',ch)]:
        if key=='channel':assert reference['channel']==val
        else:assert abs(reference['rows'][1][key]-val)<1e-11
    result['bands']={str(i+12):dict(**describe(v),rank=int(1+(bank[:,0]>v[0]).sum())) for i,v in enumerate(bank)}
    return result

def run(src,path):
    site=p.PLAN['Khafre']
    info=p.PLAN['sources'][site['hvo']]
    assert p.sha(src)==info['sha256']
    original=json.loads(path.read_bytes())
    assert original['plan']==p.DESIGN
    image=np.asarray(p.Image.open(src).convert('RGB'),float)
    out=dict(plan=PLAN,source=info,reference=p.sha(path),channels=[])
    for i,name in enumerate('HVO'):
        field=p.palette(image,site['channel'][i],site['bars'][i])[0][0]
        where=panel(field,name,i,original['data'][i])
        out['channels'].append(where)
    out['primary']=all(row['equal']['clears_both']for row in out['channels'])
    out['secondary']=all(row['by_slope']['clears_both']for row in out['channels'])
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame',type=Path)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('phase_groups.json'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    data=run(args.frame,args.reference)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['primary'],data['secondary'],p.sha(args.out))

