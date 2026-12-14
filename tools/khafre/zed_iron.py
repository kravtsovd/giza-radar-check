"""Finite iron and angular response at Khafre. Conditional sensitivity to transport.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699345685
See views/detector185 for original drawings and the area convention.
"""
import numpy as np
from zed_aperture import FT, arguments, load, shapes, held_out, collect, change, j, z, save

RULE="https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699345685"
KERNELS=(2.0,1.0,3.0,"30h2","100h2","302","1002")
SOURCES=["https://www.osti.gov/servlets/purl/4426923#page=4",
         "https://www.physics.purdue.edu/~nneumeis/cosmic_muons2.pdf#page=95",
         "https://alvarezphysicsmemos.lbl.gov/physics_pdfs/APM681-690.pdf#page=49"]


def absorber(kind):
    stats={"min":2.,"max":0.,"weight":0.,"partial":0.}
    def transmit(L,x,y,e,n,u,wt):
        if kind=="square":
            # pass through the full lower counter but only the iron inside the assumed square.
            lo=np.full_like(e,-4.5*FT)
            hi=np.full_like(e,-.5*FT)
            for start,slope in [(x-z.APP[0],e),(y-z.APP[1],n)]:
                assert abs(slope).min()>1.e-10
                l,r=(-3*FT-start)/slope,(3*FT-start)/slope
                lo=np.maximum(lo,np.minimum(l,r))
                hi=np.minimum(hi,np.maximum(l,r))
            T=hi-lo
            assert T.min()>0 and T.max()<4*FT+1.e-9
        elif kind in ("full","metric"):
            T=np.full_like(u,4*FT if kind=="full" else 1.2)
        else:
            raise ValueError(kind)
        area=wt*u
        stats["min"]=min(float(T.min()),stats["min"])
        stats["max"]=max(float(T.max()),stats["max"])
        stats["partial"]+=float(area[T<(4*FT if kind!="metric" else 1.2)-1.e-9].sum())
        stats["weight"]+=float(area.sum())
        return L,T
    return transmit,stats


def operators(g,d,kernel):
    spread=z.filters(g["q"],kernel)
    multiplier=np.sqrt(d["b"])/g["den"]
    def forward(f):
        x=np.bincount(g["index"],weights=g["flux"]*f,minlength=np.prod(g["shape"])).reshape(g["shape"])
        field=z.integrate(x[None,:,:],g["q"],kernel)[0]
        return field[d["idx"]]*multiplier
    def back(y):
        t=np.zeros((30,30))
        t[d["idx"]]=multiplier*y
        flat=np.zeros(g["shape"])
        for h,w in spread:
            flat+=np.einsum("ij,ikj->ik",z.mm(h,t),w,optimize=False)
        return g["flux"]*flat.ravel()[g["index"]]
    v=d["r"]
    p=g['cap']/20
    np.testing.assert_allclose(np.sum(forward(p)*v),np.sum(p*back(v)),rtol=1.e-10,atol=1.e-7)
    return forward,back


def run(a):
    (data,d,m),raw,joint,files,rows,tab,_=load(a)
    compare,null=held_out(data,d,m)
    report=dict(plan=RULE,sources=SOURCES,q=a.q,order=a.order,margin_ft=a.margin_ft,absorber=a.absorber,source_hash=files,
                steps=a.steps,intervals=a.intervals,replay=a.replay_only,sites={},
                limits="Assume a centered absorber where specified. Keep the quadratic tied to the printed B. Multiply by one projected-area cosine. Apply spread after the aperture to both predictions. These kernels bracket modeling choices and do not reconstruct historical response. 30h2 and 100h2 use a common deflection scale per energy for the two axes at 30 or 100 m with hardening. 302 and 1002 remove hardening in the angular kernel alone.")
    a.legacy=False
    up=z.rays(a.q)[2]
    for key in a.sites:
        a.path_model,diagnostics=absorber(a.absorber)
        samples=list(shapes(joint,key))
        masks=np.column_stack([v[2] for v in samples])
        total,lost,diff,stats,geom=collect(a,rows[key],tab,masks)
        stats["iron"]=dict(short_fraction=diagnostics["partial"]/diagnostics["weight"],
                            min_vertical=diagnostics["min"],max_vertical=diagnostics["max"])
        stats["variants"]={}
        for which in KERNELS:
            den,extrap=z.integrate(np.stack([total*up,lost*up]),a.q,which)
            w=den[data["idx"]]
            assert w.min()>0
            predicted=z.integrate(diff*up,a.q,which)[:,data["row"],data["col"]]*(np.sqrt(data["b"])/w)
            out=dict(cases={},extrapolation=float(data['b']@(extrap[data["idx"]]/w)/data['b'].sum()),
                     smallest_den=min(w))
            for i,(group,name,mask,v) in enumerate(samples):
                r=compare(predicted[i],v["fit_cap"])
                out["cases"][group+"/"+name]=dict(inner=r["change"]["inner"],outer=r["change"]["outer"],
                    union_refit=r["change"]["refit"],over_cap=r['fit']['at_limit_outside'],
                    predicted_extra=predicted[i]@np.sqrt(data["b"]))
            stats["variants"][str(which)]=out
            print(a.absorber,key,which,"free",[round(out["cases"]["extended/None/any"][k],3) for k in ("inner","outer","union_refit")],"min refit",round(min(v["union_refit"] for v in out["cases"].values()),3),flush=True)
            if a.replay_only or str(which) not in a.bound:
                if isinstance(which,str):
                    z.filters.cache_clear()
                continue
            g,stuff,M=geom
            local=dict(g,flux=g["flux"]*up.ravel()[g["index"]],den=w)
            forward,back=operators(local,data,which)
            def actual(x):
                f=change(local,stuff,slice(None),((M@x)*local["cap"])[:,None])[0]
                return forward(f[:,0])
            for i in (0,4,11):
                np.testing.assert_allclose(actual(masks[:,i]),predicted[i],atol=1e-6,rtol=0)
            fit,_=j.background(data)
            baseline={L:null[str(L)]["refit"] for L in j.CAPS}
            x=np.array(raw["extended"]["scores"][key]["cases"]["quad"]["x"])
            a.families=((.15,"any"),(None,"any"))
            j.solve(a,x,data,g,stuff,M,forward,back,actual,fit,baseline,out,key)
            for trial in out["trials"].values():
                del trial["voxel_fractions"],trial["y"]
            z.filters.cache_clear()
        report["sites"][key]=stats
        save(a.out,report)


if __name__=="__main__":
    parser=arguments()
    parser.add_argument("--order",type=int,default=5)
    parser.add_argument("--absorber",choices=("square","metric","full"),required=True)
    parser.add_argument("--margin-ft",type=float,default=0.)
    parser.add_argument("--bound",nargs="+",default=["2.0"])
    run(parser.parse_args())
