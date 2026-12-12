"""A fixed-tone test of the X50 long- and short-separation measurements.

Source geometry and scoring are defined by closure_plan.json. This analyzes
estimated offsets. It assigns no physical frequency to a mechanical source.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import closure as cl
import x50

Z=np.arange(1.25,50,.5)
PRIMARY=13.25
ANCHOR=int(np.flatnonzero(Z==PRIMARY)[0])
K=np.arange(-850,851,dtype=float)
STARTS=[45,200,356]


def design(freq,k):
    phase=(2*np.pi*freq[:,None])*k[None,:]
    return np.stack((np.cos(phase),np.sin(phase)),axis=-1)


def coeff(x,d):
    # analysis Regress both coordinate channels on identical quadratures.
    gram=np.einsum("nti,ntj->nij",d,d)
    dot=np.einsum("nti,tm->nim",d,x)
    a,b,c=gram[:,0,0],gram[:,0,1],gram[:,1,1]
    det=a*c-b*b
    if not np.min(det)>0:
        raise ArithmeticError("degenerate template")
    w=np.stack((c,-b,-b,a),axis=-1).reshape(-1,2,2)/det[:,None,None]
    return np.einsum("nij,njd->nid",w,dot)


def axes(q):
    squares=np.sum(q*q,axis=(1,2))
    det=abs(q[:,0,0]*q[:,1,1]-q[:,1,0]*q[:,0,1])
    root=np.sqrt(np.maximum(squares*squares-4*det*det,0))
    return cl.frac(2*det,squares+root)


def metrics(y,x):
    err=cl.energy(y-x)
    sst=np.sum((x-x.mean(axis=0))**2)
    mult=(2*len(x)-1)/(2*len(x)-5)
    r2=1-err*mult/sst if sst>0 else np.full(len(y),np.nan)
    return r2,err/np.sum(x**2) if np.sum(x**2)>0 else np.full(len(y),np.nan)


def score(short,long,freq,slc):
    a,b=short[slc],long[slc]
    d=design(freq,K[slc])
    m=coeff(a,d)
    n=coeff(b,d)
    xm=np.einsum("nti,nid->ntd",d,m)
    xn=np.einsum("nti,nid->ntd",d,n)
    ra,ea=metrics(xm,a)
    rb,eb=metrics(xn,b)
    gain=np.sin(np.pi*88.57*freq)/np.sin(np.pi*2*freq)
    q=m*gain[:,None,None]
    c=cl.frac(cl.energy(n-q),cl.energy(n))
    similarity=cl.frac(np.sum(q*n,axis=(1,2)),np.sqrt(cl.energy(q)*cl.energy(n)))
    t,e=metrics(xm*gain[:,None,None],b)
    return {"short_R2":ra,"long_R2":rb,"short_axis_ratio":axes(m),
            "long_axis_ratio":axes(n),"coefficient_relative_se":c,
            "coefficient_cosine":similarity,"long_error_from_short_tone":e,
            "long_R2_from_short_tone":t,"long_optimal_error":eb,"gain":gain}


def sample_check(x,slc,f):
    d=design(f,K[slc])
    a=coeff(x[slc],d)
    b=np.linalg.lstsq(d[0],x[slc],rcond=None)[0]
    u=np.linalg.svd(b,compute_uv=False)
    z=np.einsum("ti,ij->tj",d[0],b)
    alt=1-(np.linalg.norm(x[slc]-z)/np.linalg.norm(x[slc]-x[slc].mean(axis=0)))**2*(2*len(z)-1)/(2*len(z)-5)
    diff=max(abs(alt-metrics(z[None],x[slc])[0][0]),np.max(abs(a[0]-b)),
             abs(axes(a)[0]-u[1]/u[0]))
    if not diff<1.e-8:
        raise ArithmeticError("Quadrature fit disagrees with direct least squares")
    return diff


def ends(short,long,f):
    edges=[slice(0,356),slice(-356,None)]
    result={}
    for a in [0,1]:
        train,test=edges[a],edges[1-a]
        d=design(f,K[train])
        target=design(f,K[test])
        gain=np.sin(np.pi*88.57*f)/np.sin(np.pi*2*f)
        for name,x,y,g in [("short",short,short,1),("long",long,long,1),
                           ("short_to_long",short,long,gain[0]),("long_to_short",long,short,1/gain[0])]:
            q=coeff(x[train],d)
            pred=np.einsum("nti,nid->ntd",target,q)*g
            rr,err=metrics(pred,y[test])
            result[("early_to_late_" if a==0 else "late_to_early_")+name]=err[0]
    return result


def describe(x,point_error=False):
    return dict(peaks={str(i):x[i] for i in cl.PEAKS},
         regions={name:dict(median=cl.stats(x[s])["median"],
                    **({"beats_half":int((x[s]<.5).sum()),"beats_zero":int((x[s]<1.).sum())}
                        if point_error else {})) for name,s in cl.REGIONS.items()})


def process(a,b,scale,ref,wide):
    x=cl.corrected(a["raw"][:,:,:2]) if ref else a["raw"][cl.ALL,:,:2]
    y=cl.corrected(b["raw"][:,:,:2]) if ref else b["raw"][cl.ALL,:,:2]
    x=x*a["spacing"]
    y=y*b["spacing"]
    grid=Z if wide else np.array([PRIMARY])
    anchor=ANCHOR if wide else 0
    freq=grid[None,:]*a["delta"]/scale[:,None]
    # Check interpolation on actual complex tones for all requested z.
    exact=np.sin(np.pi*88.57*freq)
    near=.715*np.sin(np.pi*88*freq)+.285*np.sin(np.pi*90*freq)
    interp=abs(near/exact-1)
    result=dict(interpolation_max_relative_gain_error=interp.max(),
           at_13p25_max_gain_error=interp[:,anchor].max(),cycles_across_1300=1300*freq[135,anchor],
           at_13p25_full_span_cycles=1700*freq[135,anchor],windows={})
    validate=[]
    for start in STARTS:
        mask=slice(start,start+1300)
        by_point=[]
        for i in range(149):
            by_point.append(score(x[i],y[i],freq[i],mask))
            if i in (101,135,143):
                for v in (x,y):
                    validate.append(sample_check(v[i],mask,freq[i,anchor:anchor+1]))
        tall={key:np.array([v[key] for v in by_point]) for key in by_point[0]}
        both=(tall["short_R2"]>0)&(tall["long_R2"]>0)&(tall["short_axis_ratio"]>.3)&(tall["long_axis_ratio"]>.3)
        entry=dict(primary={k:describe(v[:,anchor],"error" in k or k.endswith("_se")) for k,v in tall.items()},
            both_positive_and_ratio={k:int(both[s,anchor].sum()) for k,s in cl.REGIONS.items()})
        if wide:
            profiles={}
            for i in [135,143]:
                profiles[str(i)]={k:v[i].round(9) for k,v in tall.items()}
            met={}
            for name,reg in cl.REGIONS.items():
                met[name]=dict(meeting_ellipse_at_each_z=both[reg].sum(axis=0),
                      positive_prediction_per_z=(tall["long_R2_from_short_tone"][reg]>0).sum(axis=0),
                      median_vs_grid={k:np.median(v[reg],axis=0).round(8) for k,v in tall.items()})
            entry.update(peaks_vs_z=profiles,region_profiles=met)
        result["windows"][str(start)]=entry
    bothways=[ends(x[i],y[i],freq[i,anchor:anchor+1]) for i in range(149)]
    result["disjoint_ends"]={k:describe(np.asarray([p[k] for p in bothways]),True) for k in bothways[0]}
    result["max_direct_check"]=max(validate)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse",type=Path)
    parser.add_argument("--fine",type=Path)
    parser.add_argument("--iceye",type=Path,required=True)
    parser.add_argument("--case",default="raw",choices=["raw","c1","c2","noise"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--new-build",action="store_true")
    parser.add_argument("--primary-label-only",action="store_true")
    args=parser.parse_args()
    if cl.digest(cl.PLAN)!=(cl.HERE/"closure_plan.sha256").read_text().split()[0]:
        raise ValueError("Changed plan")
    if not (args.fine or args.coarse):
        parser.error("Supply at least one grid")
    sc=x50.scene(args.iceye,verify=False)
    try:
        scale=x50.scale(sc,slice_hz=-.5)
    finally:
        sc.f.close()
    res=dict(plan=cl.digest(cl.PLAN),assumed_height=PRIMARY,case=args.case,
           convention="One layer, 0.0807 m, zero Hz orbit evaluation. Squared error divided by observed energy. Both coordinates share the same clock. No detrending or phase correction.",
           windows=STARTS,grid_m=Z,first_last_indices=[[0,355],[1345,1700]],
           closest_centers_Hz=990,minimum_offset_between_requested_bins_Hz=990-849-88.57,
           scope="Non-overlap refers to requested bin centers. The two looks share one finite acquisition, geometry and controls. No independence is implied.")
    for name,folder in [("fine",args.fine),("sweep",args.coarse)]:
        if not folder:
            continue
        group=res[name]={}
        a=cl.read(folder,name,args.case,2,not args.new_build)
        b=cl.read(folder,name,args.case,88.57,not args.new_build)
        group["pins"]=[a["sha256"],b["sha256"]]
        for ref,key in [(False,"raw"),(True,"after_reference")]:
            q=process(a,b,scale,ref,not args.primary_label_only)
            group[key]=q
            anchor=q["windows"]["200"]["primary"]
            print(name,key,round(q["interpolation_max_relative_gain_error"],7),
             [round(float(anchor[k]["regions"]["T"]["median"]),5) for k in
              ["coefficient_cosine","short_R2","long_R2","long_R2_from_short_tone"]])
    args.out.write_text(json.dumps(cl.clean(res),allow_nan=False,indent=1)+"\n")
    print(cl.digest(args.out))


if __name__=="__main__":
    main()
