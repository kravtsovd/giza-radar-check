"""Joint angular background and missing-volume bound for a 10 by 10 by 40 mesh.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698749106
Uses the conditional reconstruction of zed_shared.py with two new constraints.
"""
from zed_shared import (Path, np, z, law, reg, argparse, json, math, geometry, save,
                         load_trace, tabulate, response, sample, slopes, endpoints, simplex)
from scipy.optimize import nnls
from scipy.ndimage import label
import zed_limit

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698749106"
CAPS=(.05,.10,.15,.20,.25,None)
GRID=(10,10,40)
N=2800
SLICE=np.arange(4000)%40
STORY=SLICE//8


def projection(G,target,L):
    try:
        return zed_limit.project(G,target,L)[0]
    except RuntimeError:
        # a near constant adjustment can activate hundreds of ties. Use a second solver and certify it.
        from scipy.optimize import minimize
        scale=100.
        r=minimize(lambda x:.5*((x-target)@(x-target))/scale,np.zeros_like(target),
                   jac=lambda x:(x-target)/scale,method='SLSQP',options={'ftol':1e-13,'maxiter':400},
                   constraints=[dict(type='ineq',fun=lambda x:scale*(L-z.mm(G,x)),jac=lambda x:-G*scale)])
        x=r.x
        x*=min(1.,L/z.mm(G,x).max())
        G1=G[abs(z.mm(G,x)-L)<2.e-8]
        lam=nnls(G1.T,target-x,maxiter=10000)[0]
        terms=lam>1.e-9
        E=G1[terms]
        b=target+np.linalg.lstsq(E,L-z.mm(E,target),rcond=None)[0]
        if z.mm(G,b).max()<=L+1.e-10 and np.linalg.norm(b-x)<1.e-4:
            x=b
        dual=nnls(G1.T,target-x,maxiter=10000)[0]
        d=z.mm(dual,G1)
        gap=(x-target)@(x-target)-(2*d@target-d@d-2*L*dual.sum())
        assert abs(gap)<1.e-6 and abs(x-target+d).max()<1.e-7 and z.mm(G,x).max()<=L+1.e-9, (gap,x,r.message)
        return x


def background(d):
    Q=d["nuisance"]["quad"]
    sd=np.sqrt(d["b"])
    C=Q/sd[:,None]
    G=np.vstack([C,-C])
    def fit(v,L):
        target=-z.mm(v,Q)
        if L is None:
            u=target
        else:
            u=projection(G,target,L)
        y=v+z.mm(Q,u)
        max_change=float(np.max(abs(z.mm(C,u))))
        assert L is None or max_change<L+1e-8
        return y, max_change, u
    def norm_bound(y,u,L):
        a=z.mm(y,Q)
        if L is None:
            assert np.max(abs(a))<1e-8
            return 0.
        active=G[abs(z.mm(G,u)-L)<2e-7]
        lam=nnls(active.T,-a,maxiter=1000)[0] if len(active) else np.zeros(0)
        # min y'Qb >= -L sum |lambda|. C' diag(sd) Q is the identity and bounds any dual residual.
        residual=a+z.mm(lam,active)
        bound=float(np.linalg.norm(sd*z.mm(Q,residual),1))
        assert bound<1e-4, bound
        return math.fsum(lam)+bound+1.e-7
    return fit,norm_bound


def costs(g):
    # A fixed blocked layer leaves a capped simplex with integer total, hence only its cheapest cells matter.
    out={"any":float(math.fsum(np.sort(g)[:N]))}
    out["equal"]=sum(math.fsum(np.sort(g[STORY==j])[:N//5]) for j in range(5))
    states=np.zeros(1)
    for j in range(5):
        per=np.full(701,np.inf)
        for k in range(8):
            vec=np.sort(g[(STORY==j)&(SLICE!=8*j+k)])
            per=np.minimum(per,np.r_[0.,np.cumsum(vec)])
        new=np.full(len(states)+700,np.inf)
        for k,v in enumerate(per):
            np.minimum(new[k:k+len(states)],states+v,out=new[k:k+len(states)])
        states=new
    out['floor']=float(states[N])
    assert out['any']<=min(out['equal'],out['floor'])+1e-7
    return out


def shape_projection(v,mode,binary=False):
    def restrict(a,k):
        if not binary:
            return simplex(a,k)
        h=np.zeros_like(a)
        h[np.argsort(-a,kind="stable")[:k]]=1
        return h
    if mode=="any":
        return restrict(v,N)
    x=np.zeros_like(v)
    if mode=="equal":
        for j in range(5):
            t=STORY==j
            x[t]=restrict(v[t],N//5)
    elif mode=="floor":
        # A feasible proposal only. The exact linear bound checks every possible choice of omitted slices.
        per=np.bincount(SLICE,weights=np.clip(v,0.,1.)**2)
        levels=np.arange(5)*8+np.argmin(per.reshape(5,8),axis=1)
        valid=~np.isin(SLICE,levels)
        x[valid]=restrict(v[valid],N)
    assert abs(x.sum()-N)<1.e-6
    return x


def candidate(x0,H,M,fwd,bwd,d,fit,L,mode,steps):
    def objective(x):
        y0,s=response(M@x,H)
        y=fit(fwd(y0)-d["r"],L)[0]
        return y@y,2*(M.T@(bwd(y)*s))
    x=shape_projection(x0,mode)
    p=x.copy()
    speed=1.
    value,g=objective(x)
    h=1/max(abs(g))
    best=value,x.copy()
    for _ in range(steps):
        old,grad=objective(p)
        h*=1.20
        for _ in range(22):
            trial=shape_projection(p-h*grad,mode)
            delta=trial-p
            cost,_=objective(trial)
            if cost<=old+np.einsum("i,i->",grad,delta)+.51*np.einsum("i,i->",delta,delta)/h+1e-8:
                break
            h*=.5
        if cost<best[0]:
            best=cost,trial.copy()
        if cost<=value and h>1e-6:
            new=(1+np.sqrt(1+4*speed*speed))*.5
            p=trial+(trial-x)*(speed-1)/new
            speed=new
        else:
            p,speed=trial,1.
            h=max(h,.005/max(abs(grad)))
        x,value=trial,cost
    return best[1]


def binary_report(x,z0,d,fit,null):
    assert np.all((x==0)|(x==1)) and int(x.sum())==N
    comp,n=label(x.reshape(GRID))
    levels=np.bincount(SLICE,weights=x)
    raw=dict(air_per_slice=levels,air_per_story=levels.reshape(5,8).sum(axis=1),
        whole_slices_of_stone=np.flatnonzero(levels==0),regions=np.bincount(comp.ravel())[1:],
        extra=z0@np.sqrt(d['b']),raw_delta=z0@(z0-2*d["r"]),delta={},max_correction={})
    for L in CAPS:
        y,w,_=fit(z0-d['r'],L)
        raw["delta"][str(L)]=float(y@y-null[L])
        raw["max_correction"][str(L)]=w
    return raw


def setup(a,row,d,tab,helper):
    q=a.q
    g, stuff = geometry(row,q,d,2.2,tab,a.extend)
    _,key,b,theta,shift,_=row
    A=helper.trace(b[0],theta,shift,g,q,z,law)
    M=A.multiply((1/g['cap'])[:,None]).tocsr()
    assert np.max(abs(M@np.ones(M.shape[1])-1))<1.e-7
    fwd,bwd,r=reg.projector(g,d,"raw")
    from zed_measured import change
    def actual(x):
        u=M@x
        val,_=change(g,stuff,slice(None),(u*g['cap'])[:,None])
        return fwd(val.ravel())
    return g,stuff,M,fwd,bwd,actual


def replay(a,row,stored,d,tables,helper,fit,null):
    key=row[1]
    g,stuff,M,fwd,bwd,actual=setup(a,row,d,tables,helper)
    w=stored['scores'][key]['cases']['quad']
    x=np.asarray(w['x'])
    mask=shape_projection(x,"any",True)
    ref=binary_report(mask,actual(mask),d,fit,null)
    if a.q==9 and len(d["b"])==432:
        assert abs(ref['delta']['None']-w['true_binary'])<1.e-6
    out=dict(angular_samples=a.q,extend=a.extend,new_rays=g['extra'],rays=len(g['cap']),
             signal_extrapolated_if_empty=g['low'],minimum_GeV=g['min_energy'],same_binary_replayed=ref)
    print(a.q,key,"same",ref["delta"],flush=True)
    if a.replay_only:
        return out
    return solve(a,x,d,g,stuff,M,fwd,bwd,actual,fit,null,out,key)


def solve(a,x,d,g,stuff,M,fwd,bwd,actual,fit,null,out,key):
    H=tabulate(g,stuff,32)
    trials={}
    for L,mode in getattr(a, "families", ((.15,'any'),(.05,'any'),(.10,'any'),(.20,'any'),(None,'any'),(None,'equal'),(None,'floor'))):
        x1=candidate(x,H,M,fwd,bwd,d,fit,L,mode,a.steps) if L is not None or mode!='any' or len(d["b"])!=432 or getattr(a,'refit',False) else x
        y,peak,u=fit(actual(x1)-d['r'],L)
        area=background(d)[1](y,u,L)
        binary=shape_projection(x1,mode,True)
        pred=binary_report(binary,actual(binary),d,fit,null)
        if mode=='floor':
            assert all((pred['air_per_slice'][8*j:8*j+8]==0).any() for j in range(5))
        if mode=='equal':
            assert np.all(pred['air_per_story']==560)
        coef=2*bwd(y)
        m=slopes(H,M@x1,coef)
        weight=M.T @ m
        name=str(L)+'/'+mode
        trials[name]=dict(c=coef,m=m,u=u,y=y,fit_cap=L,allocation=mode,linear_cost=costs(weight),
                      piece_value=y@y-null[L],worst=peak,dual_norm_bound=area,terms=[],
                      voxel_fractions=x1,example=pred)
        print(key,name,"candidate",round(pred['delta'][str(L)],3),"costs",trials[name]['linear_cost'],flush=True)
    n=a.intervals
    for j in range(0,len(g["cap"]),400):
        part=slice(j,j+400)
        F=sample(g,stuff,part,np.arange(n+1)/n)
        for e in trials.values():
            e['terms'].append(endpoints(e['c'][part],e['m'][part],F,n)[0])
    result={}
    for name,e in trials.items():
        y=e['y']
        t=math.fsum(e['terms'])-2*float(y@d['r'])
        norm=float(y@y)
        assert norm>0
        e['intercepts']=math.fsum(e['terms'])
        e['bounds']={}
        for L in CAPS:
            if e['fit_cap'] is not None and L is None:
                continue
            for mode,cost in e['linear_cost'].items():
                if mode!='any' and all(h['allocation']!=mode for h in trials.values()):
                    continue
                linear=cost+t-2*(L or 0.)*e['dual_norm_bound']
                scale=max(0.,linear/(2*norm))
                lower=float(scale*(linear-scale*norm)-null[L])
                e['bounds'][str(L)+'/'+mode]=lower
                if mode in ('any',e['allocation']):
                    assert lower<=e['example']['delta'][str(L)]+1.e-5
                field=result.setdefault(str(L)+'/'+mode,{"lower":-1.e15})
                if lower>field["lower"]:
                    field.update(lower=lower,witness=name,scale=scale)
        for k in ('c','m','terms'):
            del e[k]
    for k,b in result.items():
        level,mode=k.split('/')
        b['binary_upper']=min(e['example']['delta'][level] for e in trials.values()
                              if mode in ('any',e['allocation']))
        assert b['lower']<=b['binary_upper']+1.e-5
        if mode=='any' or level=='None':
            print(key,k,round(b['lower'],4),round(b['binary_upper'],4),flush=True)
    out.update(trials=trials,bounds=result)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('inputs','tables','witness','out'):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--views",type=Path,default=Path(__file__).resolve().parent/"views")
    p.add_argument("--q",type=int,default=9)
    p.add_argument("--steps",type=int,default=55)
    p.add_argument("--intervals",type=int,default=256)
    p.add_argument("--extend",action="store_true")
    p.add_argument("--replay-only",action="store_true")
    p.add_argument("--sites",nargs="+",default=["casing_base","lower_mouth_tip"])
    a=p.parse_args()
    a.grid=GRID
    a.coverage=a.inputs/"coverage.json"
    a.registrations=a.views/"tie94/ties.json"
    stored=json.loads(a.witness.read_text())
    assert tuple(stored["grid"])==GRID and stored['allow_migration']==a.extend and stored['q']==9
    for path in [a.coverage,a.registrations,a.inputs/"directions.csv",*(a.tables/k for k in (*law.DATA,*law.FILES))]:
        assert reg.digest(path)==stored["input_sha256"][path.name]
    helper=load_trace(a)
    d=z.dataset(a.inputs/"directions.csv")
    tables=law.load_tables(a.tables,False)
    fit,_=background(d)
    null={}
    for L in CAPS:
        y,w,cc=fit(-d['r'],L)
        null[L]=float(y@y)
    report=dict(plan=PLAN,witness_file=a.witness.name,witness_digest=reg.digest(a.witness),grid=GRID,
            intervals=a.intervals,steps=a.steps,replay_only=a.replay_only,
            meaning="Positive change favors no extra air with identical calibration freedom. A negative upper bound is a feasible counterexample on a fitted discrete count model. Calibrations are additive fractions of each printed expectation. The laboratory tolerance is unknown. Angular integration and cell occupancy are finite, with floating-point arithmetic.",
            dual="For any proposed residual y the lower support of the squared norm is twice its inner product minus its square. On a background with design U and C=U/sqrt(expected), find C'lambda=U'y. The correction term is bounded below by -2 cap ||lambda||_1. All cell costs are then minimized with the same monotone ray bounds as in zed_shared. For a stone layer per story, enumerate each of eight layers and combine the optimal costs at every count by convolution of minima. The dual certificate does not need convergence.",
            baseline={str(k):v for k,v in null.items()},sites={})
    rows={r[1]:r for r in reg.rows(a) if r[0]=='137' and r[-1]}
    for site in a.sites:
        report['sites'][site]=replay(a,rows[site],stored,d,tables,helper,fit,null)
        save(a.out,report)


if __name__=="__main__":
    main()
