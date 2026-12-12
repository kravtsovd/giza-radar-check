"""Pauli sensitivity on the six indexed panels. This is a test of display assumptions only."""
from display import HERE, PLAN, sha, np, json, unpack, HVO, IDENTITY, at, load, maps, monotone, norm, Path, ArgumentParser
from scipy.optimize import minimize_scalar
plan=HERE/'pauli_plan.json'
prev=HERE/'display_results.json'
P=json.loads(plan.read_text())
assert sha(plan)=='d74cf39212bb25ae8adbb5c33ba3ae6c9b1b3be07d208ec72676df3f3bf728aa'
assert sha(prev)==P['data']['registration_sha256']
prior=json.loads(prev.read_bytes())
def quant(x):
    return np.quantile(x,[.05,.25,.5,.75,.95]) if x.size else None
def frac(v):
    return float(np.mean(v)) if v.size else None
def limits(x,y,expn,eps):
    # use intervals favourable to either hypothesis. Empty intersections refute a stated proxy, not unspecified tone mapping.
    def bounds(q,ex):
        return np.maximum(q-eps,0).T**ex,(q+eps).T**ex
    (h,v,o),(H,V,O)=bounds(x,expn)
    (r,g,b),(R,G,B)=bounds(y,expn)
    lo=np.maximum(0,np.maximum(h-V,v-H))
    hi=H+V
    projection=(lo<=np.sqrt(2)*O)&(hi>=np.sqrt(2)*o)
    # Unknown gain and relative phase, with O interpreted as a reciprocal cross term.
    # The common scale cancels from R^2 + B^2 = 2(H^2 + V^2) and G^2 = 4 O^2.
    lhs_lower=2*o**2*(r*r+b*b)
    lhs_upper=2*O**2*(R*R+B*B)
    rhs_lower=(h*h+v*v)*g*g
    rhs_upper=(H*H+V*V)*G*G
    ratio=(lhs_lower<=rhs_upper)&(lhs_upper>=rhs_lower)
    # An equivalent necessary real-phase bound, deliberately relaxed over each interval.
    d=np.maximum(0,np.maximum(b*b-R*R,r*r-B*B))
    possible=d*(h*h+v*v)<=2*H*V*(R*R+B*B)
    def inequality(large,small):
        return (large*hi>=lo*small)
    real_condition=((r<=B)&inequality(R,b))|((b<=R)&inequality(B,r))
    # For alignment phase 0 or pi, min(R,B) / max(R,B) must equal |H-V| / (H+V).
    dmax=np.maximum(np.abs(H-v),np.abs(V-h))
    real_condition&=np.minimum(r,b)*(h+v)<=np.maximum(R,B)*dmax
    return dict(tolerance=eps,samples=len(x),projection_fails=frac(~projection),
                pauli_energy_fails=frac(~ratio),pauli_phase_bound_fails=frac(~possible),
                either_complex_fails=frac(~(ratio&possible)),either_real_fails=frac(~(real_condition&ratio)))
def check(x,y,span,expn):
    good=(y.mean(1)>=.04)&np.all((x>span[:,0]+.02)&(x<span[:,1]-.02),axis=1)
    h,v,o=x[good].T**expn
    r,g,b=y[good].T**expn
    return dict(n_test=len(x),sample_count=int(good.sum()),coverage=frac(good),
                energy_ratio_observed_over_predicted_p05_25_50_75_95=quant(2*o[g>0]**2*(r[g>0]**2+b[g>0]**2)/(g[g>0]**2*(h[g>0]**2+v[g>0]**2))),
                exact_complex_phase_cosine_from_ratios=quant(((b*b-r*r)*(h*h+v*v)/np.maximum(2*h*v*(b*b+r*r),1e-14))),
                fractions=[limits(x[good],y[good],expn,w)for w in (0.,.025)],
                unconditional_projection=[limits(x,y,expn,w)['projection_fails']for w in (0.,.025)])
def signal(x,mode,phase,ex):
    h,v,o=x.T**ex
    if mode=='pauli':
        d=h*h+v*v
        delta=2*h*v*phase
        return np.c_[np.sqrt(np.maximum(d-delta,0)),2*o,np.sqrt(np.maximum(d+delta,0))]
    if mode=='projected':
        # O = |H+V|/sqrt(2) only for a 45 degree projection. Negative inferred powers are clipped, violations are tallied separately.
        return np.c_[np.sqrt(np.maximum(2*(h*h+v*v-o*o),0)),2*o,np.sqrt(2)*o]
    if mode=='mean':return np.repeat((x**ex).mean(1)[:,None],3,axis=1)
    if mode=='HVO':return x**ex
    if mode=='VHO':return x[:,[1,0,2]]**ex
    raise ValueError(mode)
def stats(yhat,truth):
    def dev(q):return q-q.mean(1)[:,None]
    e=yhat-truth
    color=dev(yhat)
    return dict(rmse=np.sqrt((e*e).mean()),mae=np.abs(e).mean(),chroma_rmse=np.sqrt((dev(e)**2).mean()),
              intensity_r=norm(yhat.mean(1),truth.mean(1)),
              chroma_r=norm(color,dev(truth)) if color.std()>1e-12 else None)
def trial(a,b,x,y,mode,phase,ex,power):
    def train(c):
        source=signal(a,mode,c,ex)**power
        gain=max(0.,np.sum(source*b)/np.sum(source*source))
        return source,gain,float(np.mean((gain*source-b)**2))
    if phase=='fit':
        sol=minimize_scalar(lambda c:train(c)[-1],bounds=(-1,1),method='bounded',options={'xatol':1e-7})
        assert sol.success
        phase=min([-1,sol.x,1],key=lambda c:train(c)[-1])
    z,gain,mse=train(phase)
    u=signal(x,mode,phase,ex)**power
    out=dict(training_gain=gain,cos_phase=phase,train_rmse=np.sqrt(mse),test=stats(u*gain,y))
    if power==1:
        mapped=np.column_stack([monotone(z[:,i],b[:,i],u[:,i])for i in range(3)])
        out['separate_monotone']=stats(mapped,y)
    return out
def examine(site,images):
    v,quality=maps(images,site)
    r=prior['sites'][site]['links']
    assert all(r['rgb_'+name]['passes'] for name in HVO)
    def sample(lo,hi):
        y,x=np.mgrid[lo:hi:144j,.04:.96:168j]
        X=np.column_stack([at(v[name][0],r['rgb_'+name]['affine'],x,y).ravel() for name in HVO])
        Y=np.column_stack([at(v['raw'][:,:,i],IDENTITY,x,y).ravel()for i in range(3)])
        return X,Y
    a,b=sample(.04,.48)
    x,y=sample(.52,.96)
    spans=np.array([quality[name]['display_range']for name in HVO])
    result={'spans':spans}
    for key,ex in [('amplitude',1.),('power',.5)]:
        proxy=check(x,y,spans,ex)
        tests={}
        for mode,phases in [('pauli',{'cos1':1,'cos0':0,'cos-1':-1,'fit':'fit'}),('projected',{'fixed':None}),('mean',{'fixed':None}),('HVO',{'fixed':None}),('VHO',{'fixed':None})]:
            for text,phase in phases.items():
                tests[mode+'_'+text]={str(n):trial(a,b,x,y,mode,phase,ex,n) for n in [1,2,4]}
        result[key]=dict(phase_free=proxy,models=tests)
        print(site,key,proxy['sample_count'],[(round(z['either_complex_fails'],4),round(z['projection_fails'],4))for z in proxy['fractions']])
    return result
def run(args):
    im=load(args)
    data=dict(program=sha(Path(__file__)),plan=sha(plan),previous=sha(prev),decoder=sha(HERE/'display.py'),
        meaning='Necessary physical relations for proxy channels only. A restored relation with error tolerance is not confirmation. The real case is an outer bound. Photometric gain is least squares on the upper region and reports unclipped lower-region error. None of the screen fractions represents independent observations.',
        powers='x is the plotted scalar, x^1 or x^0.5 is treated as amplitude. Construct predicted amplitudes first, then test common display powers 1, 2, 4. In the phase-free energy check y gets the same exponent as x. The projected proxy uses O magnitude for both a cross term and the 45 degree projection.',
        sites={site:examine(site,im)for site in ['Khafre','Menkaure']})
    args.out.write_text(json.dumps(data,indent=1,allow_nan=False,default=unpack)+'\n')
    print(sha(args.out))
if __name__=='__main__':
    ap=ArgumentParser()
    for k in [*PLAN['sources'],'out']:ap.add_argument('--'+k,type=Path,required=True)
    run(ap.parse_args())

