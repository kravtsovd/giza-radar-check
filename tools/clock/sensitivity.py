"""Analytic local response of the measured imaginary pair. See sideband-plan.json."""
from carrier import (np,inputs,Path,ArgumentParser,ROOT,DAYS,CENTERS,PLAN,read,metric,bins,unpack,json,filehash)
from carrier_probe import PEAK,PHASE,product,compare
from sideband import DESIGN,RULES

def transform(x,p,dp):
    # analysis A changing block mean contributes to both the numerator and the denominator, even if all samples get the same phase law.
    n=x[:,None]
    c=p[:,:,0]
    a=p[:,:,1:]
    dc=dp[:,:,:,0]
    da=dp[:,:,:,1:]
    num=np.sum(n[:,:,None]*c.conj()[:,:,None]*a,axis=0)
    den=np.sum(n*abs(c)**2,axis=0)
    dn=np.einsum('b,bmj,bmi->mij',x,dc.conj(),a)+np.einsum('b,bm,bmji->mij',x,c.conj(),da)
    dd=2*np.einsum('b,bm,bmj->mj',x,c.conj(),dc).real
    baseline=num/den[:,None]
    frac=(dn-baseline[:,:,None]*dd[:,None,:])/den[:,None,None]
    return baseline.imag,frac.imag

def response(clock,z,f):
    idx=bins(clock,.25);epsilon=.0001
    originals=[];diffs=[];perturbed=[];mean_diffs=[]
    for i,j in zip(idx,idx[1:]):
        a=2*np.pi*f*clock[i:j]
        X=np.c_[a*0+1,np.cos(a),np.sin(a)]
        target=z[i:j]
        left=np.linalg.inv(np.einsum('bi,bj->ij',X,X))
        basis=np.einsum('bi,ij->bj',X,left)
        def linear(b):
            return product(b,basis)
        g=linear(target)
        originals.append(g)
        steps=[];samples=[];csteps=[]
        for idx2 in [1,2]:
            v=1j*X[:,idx2:idx2+1]
            steps.append(linear(target*v))
            samples.append([linear(target*np.exp(d*v)) for d in [-epsilon,epsilon]])
            csteps.append(linear(target.mean(0)*v))
        diffs.append(np.stack(steps,axis=1))
        mean_diffs.append(np.stack(csteps,axis=1))
        perturbed.append(samples)
    n=np.diff(idx)
    p=np.asarray(originals)
    baseline,J=transform(n,p,np.asarray(diffs))
    _,held=transform(n,p,np.asarray(mean_diffs))
    s=np.asarray(perturbed)
    weights=n[:,None,None,None]
    num=np.sum(weights[...,None]*s[...,:1].conj()*s[...,1:],axis=0)
    den=np.sum(weights*abs(s[:,:,:,:,0])**2,axis=0)
    q=(num/den[...,None]).imag
    numerical=np.moveaxis((q[:,1]-q[:,0])/(2*epsilon),0,-1)
    error=float(np.max(abs(numerical-J)))
    assert error<1e-5
    return baseline,J,held,error

def stats(d,measured):
    basis=np.stack([np.sin(PHASE),np.cos(PHASE)],axis=1)
    observed=np.einsum('sij,pj->psi',d,basis)
    ok,_,_=compare(observed,basis[:,None])
    return dict(jacobians=d,singular_values=np.linalg.svd(d,compute_uv=False),
        mean_directional_gain=np.trace(d,axis1=1,axis2=2)/2,negative_jacobian_determinants=int((np.linalg.det(d)<0).sum()),
        predicted=int(ok.sum()),prediction_each=ok.sum(0),
        match_counts_each_peak=[int((ok.ravel()==np.asarray(v)).sum()) for v in measured])

def main():
    a=ArgumentParser()
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    arg=a.parse_args()
    for fn,digest in RULES['prior'].items():assert filehash(ROOT/fn)==digest
    observed=read(ROOT/'carrier-probe.json')
    result={}
    for day in DAYS:
        t,parts,source=inputs(arg.work,day)
        z=np.array(parts[0][0][:,CENTERS],complex)
        result[day]=dict(source=source,runs={})
        for f in RULES['freq']:
            q,J,held,err=response(t,z,f)
            tests=observed['records'][day]['results']
            target=lambda k:tests[k]['by_phase']['change'] if f==12500 else []
            result[day]['runs'][f]=dict(baseline=q,max_check_error=err,
                 whole=stats(J,target('whole')),coherent=stats(held,target('coherent')))
    obj=dict(source=RULES['source'][0],plan=filehash(DESIGN),code=filehash(Path(__file__)),sites=PLAN['sites'],
             phase=PHASE,peaks=PEAK,dates=result,
             scope='The derivative is taken at zero modulation on observed samples. Match counts at 12.5 kHz compare phase direction and magnitude changes with the same 64 challenges per day. No inference about the true ground displacement.')
    arg.out.write_text(json.dumps(obj,default=unpack,allow_nan=False,indent=1)+'\n')
    print(filehash(arg.out))
if __name__=='__main__':main()

