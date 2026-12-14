"""Bracket the largest testable air fraction on two fixed meshes.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699184358
"""
import base64
import math
import numpy as np
from scipy.ndimage import label
from zed_outer import arguments,load,z,reg,j,save
from zed_shared import tabulate,choose_x,exact,slopes,sample,endpoints,load_trace

RULE="https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699184358"


def bits(x):
    return base64.b64encode(np.packbits(x>0,bitorder="little").tobytes()).decode("ascii")


def pack(x):
    flag=np.flatnonzero((x!=0)&(x!=1))
    return dict(solid_air=bits(x==1),index=flag,value=x[flag])


def unpack(blob,n):
    a=np.frombuffer(base64.b64decode(blob['solid_air']),dtype=np.uint8)
    x=np.unpackbits(a,bitorder="little",count=n).astype(float)
    x[blob['index']]=blob['value']
    return x


def curve(slope,constant,y,r):
    # a fractional last cell gives the exact minimum of a linear form for every possible volume on the chosen mesh.
    a=y@y
    score=r@r
    root=2*np.sqrt(a*score)
    sorted_cost=np.sort(slope)
    b=constant-2*y@r+np.r_[0.,np.cumsum(sorted_cost)]
    assert b[0]<root+1.e-6
    t=int(np.flatnonzero(b<=root+1.e-10)[-1])
    if t<len(slope):
        assert np.min(sorted_cost[t:])>0
        t+=(root+1.e-10-b[t])/sorted_cost[t]
    return np.maximum(0.,b)**2/(4*a)-score, t/len(slope)


def examine(a,key,raw,row,tab,data,helper,*,geometry=None):
    if geometry is None:
        g,stuff,M,_,_,_=j.setup(a,row,data,tab,helper)
    else:
        g,stuff,M=geometry
    n=M.shape[1]
    H=tabulate(g,stuff,32)
    fwd,bwd,r=reg.projector(g,data,"quad")
    source=raw[key]["trials"]["None/any"]
    seed=np.asarray(source["voxel_fractions"]).reshape(10,10,40)
    for i in range(3):
        seed=seed.repeat(a.scale,axis=i)
    seed=seed.ravel()
    assert len(seed)==n and abs(seed.sum()/n-.7)<1.e-7
    x0=np.zeros(n)
    x0[np.argsort(-seed,kind="stable")[:7*n//10]]=1.
    old=exact(g,stuff,M@x0,fwd,r)[0]
    # Verify nested subdivisions on the original fractional solution as well as the binary example.
    coarse=np.zeros(4000)
    coarse[np.argsort(-np.array(source["voxel_fractions"]),kind="stable")[:2800]]=1.
    cx=coarse.reshape(10,10,40)
    for i in range(3):
        cx=cx.repeat(a.scale,axis=i)
    inherited=exact(g,stuff,M@cx.ravel(),fwd,r)[0]
    np.testing.assert_allclose(inherited,source["example"]["delta"]["None"],atol=1.e-6,rtol=0)
    np.testing.assert_allclose(exact(g,stuff,M@seed,fwd,r)[0],source["piece_value"],atol=1.e-6,rtol=0)
    trials={}
    def propose(k):
        if k in trials or k<=0 or k>=n:
            return
        x0=seed
        if trials:
            x0=trials[min(trials,key=lambda t:abs(t-k))]["x"]
        x,y,approx=choose_x(M,fwd,bwd,r,H,k,x0,a.steps)
        relaxed,y=exact(g,stuff,M@x,fwd,r)
        fill=np.zeros_like(x)
        fill[np.argsort(-x,kind="stable")[:k]]=1.
        candidate,residual=exact(g,stuff,M@fill,fwd,r)
        pieces=label(fill.reshape(a.grid))[1]
        u=pack(x)
        np.testing.assert_array_equal(unpack(u,n),x)
        trials[k]=dict(x=x,y=y,relaxed=relaxed,binary=candidate,mask=bits(fill),regions=int(pieces),approx=approx,
                   cell_fractions=u)
        print(key,n,k,round(k/n,6),round(relaxed,4),round(candidate,4),flush=True)
    for p in (70,60,50,40,30,20,10,5):
        propose(p*n//100)
    for _ in range(7):
        k=max([k for k,v in trials.items() if v["binary"]<0]+[0])
        stop=min([h for h in trials if h>k]+[n])
        if stop-k<2:
            break
        propose((k+stop)//2)
    good=max([k for k,v in trials.items() if v["binary"]<0]+[0])
    ordered=sorted(trials)
    selected=sorted(set([7*n//10]+sorted(ordered,key=lambda k:(abs(trials[k]['relaxed']),k))[:4]))
    curves=[]
    reports={}
    for k in selected:
        v=trials[k]
        c=2*bwd(v["y"])
        slope=slopes(H,M@v["x"],c)
        v["c"]=c
        v["slope"]=slope
        v["blocks"]=[]
    N=a.intervals
    for t in range(0,len(g["cap"]),max(64,180000//N)):
        w=slice(t,t+max(64,180000//N))
        F=sample(g,stuff,w,np.arange(N+1)/N)
        for k in selected:
            v=trials[k]
            v["blocks"].append(endpoints(v["c"][w],v["slope"][w],F,N))
    for k in selected:
        v=trials[k]
        line=M.T@v.pop("slope")
        del v["c"]
        blocks=v.pop("blocks")
        b=math.fsum(t[0] for t in blocks)
        score,limit=curve(line,b,v["y"],r)
        assert min(score)>-r@r-1.e-8
        curves.append(score)
        reports[str(k)]=dict(upper_fraction=limit,lower_at_70=score[7*n//10],intercept=b,
                             interval_gap=math.fsum(t[1] for t in blocks),lower_at_test=score[k])
    lower=np.max(curves,axis=0)
    for k,v in trials.items():
        v["lower"]=lower[k]
        assert lower[k]<=min(v["relaxed"],v["binary"])+1.e-6
        del v["x"]
        if k not in selected:
            del v["y"],v["cell_fractions"]
    upper=min(v["upper_fraction"] for v in reports.values())
    assert good/n<upper+1.e-7
    print("bracket",key,n,good/n,upper,lower[7*n//10],flush=True)
    return dict(site=key,n=n,nrays=len(g["cap"]),input_layout_70=inherited,repeated_rounding=old,
            possible_at_least=good/n,excluded_above=upper,air_cubic_m_at_full=float(np.prod(row[2][0,4:])*(row[2][0,3]-row[2][0,2])),
            measured_counts=int(data["seen"].sum()),null_error=r@r,free_70_lower=lower[7*n//10],
            supports=reports,examples={str(k):trials[k] for k in ordered})


def main():
    p=arguments()
    p.add_argument("--scale",type=int,choices=[1,2],required=True)
    a=p.parse_args()
    assert a.q==9 and not a.replay_only
    a.extend=True
    (data,_,_),_,_,_,rows,tab,_=load(a)
    a.grid=[v*a.scale for v in j.GRID]
    helper=load_trace(a)
    path=a.folder/"outer182b.json"
    seeds=j.json.loads(path.read_bytes())
    report=dict(rule=RULE,seed_digest=reg.digest(path),steps=a.steps,q=a.q,grid=a.grid,intervals=a.intervals,
                note="A demonstrated amount with a fitted binary mask and an excluded range based on monotone chord bounds. These bracket a supremum in one model. They do not classify every lower volume, infer probability, predict room shapes or establish what lies below the detector. Masks in C order and little-endian bit order. The earlier 70 percent mask and fractions are replayed under subdivision.",sites={})
    for key in a.sites:
        report["sites"][key]=examine(a,key,seeds["sites"],rows[key],tab,data,helper)
        save(a.out,report)


if __name__=="__main__":
    main()
