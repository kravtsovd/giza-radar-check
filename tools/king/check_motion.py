"""Recompute positions with a 32-column solve. Check what the paired subtraction contributes.
https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690385565
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve
import json,hashlib,argparse
stamp=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def center(x):return x-x.mean(axis=0)
def load(f,h):
    with np.load(f,allow_pickle=False) as z:
        v=z['shift']*h
        adj=v-np.median(v[:,33:],axis=1,keepdims=True)
        return adj[:,:,0]+1j*adj[:,:,1]

def dot(u,v):return np.einsum('ij,ij->j',u.conj(),v)
def inverse(z,U):
    # scalar gain cancels in all projections. The trace term uses all 192 rows.
    ref=center(z[:,33:])
    alpha=np.sum(abs(ref)**2)/(3*len(ref))
    with np.errstate(all='ignore'):
        L=ref.T.conj()
        out=U-ref@solve(alpha*np.eye(32)+L@ref,L@U,assume_a='pos')
    assert np.isfinite(out).all()
    return out
def compare(x,y):
    return float(np.mean(x[:,None]>y[None,:])+.5*np.mean(x[:,None]==y[None,:]))
def stats(x):
    return dict(min=float(np.min(x)),median=float(np.median(x)),max=float(np.max(x)))
def result(first,second):
    x,y=map(np.asarray,(first,second))
    return dict(move=stats(x),brightness=stats(y),fraction_move_larger=compare(x,y),paired_larger=int((x>y).sum()))

def compute(f,measurements,replay):
    j=json.loads(f.read_bytes())
    errors=[];records=[]
    for test in j['tests']:
        day=test['day'];i=test['site'];width=test['width']
        rp=replay/(day+'.npz')
        assert stamp(rp)==j['days'][day]['measured_shift_sha256']
        with np.load(rp,allow_pickle=False) as z:
            u=center(np.exp(2j*np.pi*z['adjacent_along'][:,:33]*(43/.48)/(2*np.pi)))
            h=z['spacing']
            prior=z['adjacent_shift'][:,np.r_[0:33,99:131]]*h
        prefix=day+'_'+str(width)+'_'
        base=load(measurements/(prefix+'bg.npz'),h)
        if width=='original':
            bg=prior-np.median(prior[:,33:],axis=1,keepdims=True)
            np.testing.assert_allclose(base,bg[:,:,0]+1j*bg[:,:,1],atol=1.e-10)
        by_mode={k:[] for k in ['static','move','brightness']}
        before={}
        for row in test['rows']:
            a=row['scatter_deg'];m=row['variant'];phi=row['drive_deg'] or 0
            file=measurements/(prefix+f'{i}_{m}_{phi}_{a}.npz')
            z=load(file,h)
            Y=center(z[:,:33])
            fy=inverse(z,Y)
            fu=inverse(z,u)
            score=abs(dot(u,fy))**2/(dot(u,fu).real*dot(Y,fy).real)
            beta=1.e3*dot(u,fy)/dot(u,fu)
            pub=row['results']['fresh_fresh']
            errors.extend([abs(pub['focus']-score[i]),abs(complex(*pub['beta_mm'])-beta[i])])
            assert pub['beaten']==(score[i]>score).sum()
            size=np.linalg.norm(z[:,:33],axis=0)
            assert pub['rms_rank']==(size[i]>size).sum()
            if m=='static':before[a]=Y[:,i]
            else:
                delta=Y[:,i]-before[a]
                u0=u[:,i]
                P=inverse(base,np.stack([u0,delta],axis=1))
                d=np.vdot(u0,P[:,1])/np.vdot(u0,P[:,0])
                pair=row['delta']['original']
                expectation=complex(*pair['unsmoothed_beta_mm'])
                ratio=abs(d*1000/expectation)
                errors.append(abs(d*1000/expectation-complex(*pair['fresh']['ratio'])))
                by_mode[m].append([score[i],abs(beta[i]),ratio,abs(1.e3*d),a,phi])
            if m=='static':by_mode[m].append(pub['beaten'])
        mm,am=[np.array(by_mode[k])for k in ['move','brightness']]
        assert np.array_equal(mm[:,4:],am[:,4:])
        pairs={k:result(mm[:,n],am[:,n]) for n,k in enumerate(['focus','magnitude_mm','change_gain','change_mm'])}
        records.append(dict(day=day,site=i,width=width,**pairs))
    assert len(records)==12 and max(errors)<1e-9
    return dict(plan=j['plan'],source=stamp(f),verifier=stamp(Path(__file__)),largest_difference=float(max(errors)),tests=records)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['input','measurements','replay','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    v=compute(a.input,a.measurements,a.replay)
    a.out.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print(v['largest_difference'])

