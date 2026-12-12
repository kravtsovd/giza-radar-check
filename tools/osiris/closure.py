"""Check whether sums of the measured two-Hz displacements predict larger displacements.

https://github.com/kravtsovd/giza-radar-check/issues/6
No input image is rescanned. Use the tracking archives created by sweep.py
and remeasure.py. Pass --exact for the even separations in the full sweep.
"""
from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
import focus
import sweep

HERE=Path(__file__).resolve().parent
PLAN=HERE/"closure_plan.json"
S=json.loads(PLAN.read_text())
N=1701
H=45
K=N-2*H
ALL=slice(0,149)
TARGET=slice(128,149)
QUIET=slice(101,122)
REGIONS={"T":TARGET,"Q":QUIET,"all":ALL}
PEAKS=(135,143)
EXACT=[4,6,8,10,12,14,16,18,20,30,40,60,80]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(folder,mode,case,gap,pin=True):
    file=folder/(mode+"_"+sweep.name(case,gap,850)+".npz")
    stamp=digest(file)
    if pin and file.name in S["input_sha256"] and stamp!=S["input_sha256"][file.name]:
        raise ValueError("Input pin changed: "+file.name)
    if mode=="fine" and stamp!=file.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Check the registration archive")
    with np.load(file,allow_pickle=False) as j:
        a=json.loads(str(j["tracking"]))
        if (a["gap_Hz"]!=gap or a["bins"]!=850 or a["pairs"]!=N or
            a["grid_disagreements"] or str(j["case"])!=case):
            raise ValueError("Unexpected input")
        raw=j["raw"]
        if raw.shape!=(169,N,5) or not np.isfinite(raw).all():
            raise ValueError("Malformed offsets")
        if mode=="fine":
            assert a["context_px"]==.0001
        np.testing.assert_allclose(j["first"],-1274.5+np.array([-gap,gap])/2,rtol=0,atol=1.e-8)
        return dict(pts=j["pts"],spacing=j["spacing"],raw=raw,prf=float(j["prf"]),s=j["s"],
                    delta=float(j["delta"]),origin=file.name,sha256=stamp)


def even(values,m):
    # analysis Each adjacent N-to-N+2 difference cancels the preceding endpoint.
    if not 1<=m<=H:
        raise ValueError("Unsafe margins")
    out=np.zeros((len(values),K,2))
    for j in range(m):
        start=H-m+1+2*j
        out+=values[:,start:start+K]
    return out


def compose(values,gap):
    if gap==88.57:
        return .715*even(values,44)+.285*even(values,45)
    if int(gap)%2 or int(gap)!=gap:
        raise ValueError("Use an even gap")
    return even(values,int(gap)//2)


def corrected(pix):
    return pix[ALL]-focus.reference(pix)[None]


def trim(values):
    return values[:,H:-H]


def frac(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)


def clean(x):
    if isinstance(x,np.ndarray):
        return clean(x.tolist())
    if isinstance(x,(tuple,list)):
        return [clean(y) for y in x]
    if isinstance(x,dict):
        return {k:clean(y) for k,y in x.items()}
    if isinstance(x,(float,np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.int64,np.int32)):
        return int(x)
    if isinstance(x,np.bool_):
        return bool(x)
    return x


def stats(x):
    good=x[np.isfinite(x)]
    return dict(valid=len(good),median=np.median(good) if len(good) else None,
                percentiles_10_90=np.percentile(good,[10,90]) if len(good) else None)


def energy(x):
    return np.einsum("itd,itd->i",x,x)


def joint(pred,obs,complete=False):
    opow=energy(obs)
    ppow=energy(pred)
    e=frac(energy(pred-obs),opow)
    rr=frac(np.einsum("itd,itd->i",obs,pred),np.sqrt(opow*ppow))
    passmask=e<.5
    result=dict(meets=passmask[TARGET].sum()>=11 and all(passmask[i] for i in PEAKS),
                peaks=[dict(position=i,error=e[i],cosine=rr[i],
                         observed_rms_mm=1000*np.sqrt(opow[i]/K),predicted_rms_mm=1000*np.sqrt(ppow[i]/K))
                         for i in PEAKS])
    for name,region in REGIONS.items():
        result[name]=dict(**stats(e[region]),count=len(e[region]),passing=int(passmask[region].sum()),
                           median_cosine=stats(rr[region])["median"])
    if complete:
        result.update(error=e,uncentered_cosine=rr,observed_rms_mm=1000*np.sqrt(opow/K),
                      predicted_rms_mm=1000*np.sqrt(ppow/K))
    return result


def component(data,name):
    total=data["raw"][:,:,:2]
    ctx=data["raw"][:,:,3:]
    return total if name=="total" else ctx if name=="context" else total-ctx


def ancillary(y,x):
    halves=(slice(0,K//2),slice(K//2+1,K))
    yc=y-y.mean(axis=1,keepdims=True)
    xc=x-x.mean(axis=1,keepdims=True)
    diag={"centered":joint(yc,xc),"negative":joint(-y,x),"time_reversed":joint(y[:,::-1],x)}
    for k in [0,1]:
        train,test=halves[k],halves[1-k]
        a,b=y[:,train],x[:,train]
        gain=frac(np.einsum("itd,itd->i",a,b),energy(a))
        residual=gain[:,None,None]*y[:,test]-x[:,test]
        err=frac(energy(residual),energy(x[:,test]))
        diag["train_half_"+str(k+1)]={name:dict(fit_gain=stats(gain[s]),error=stats(err[s]),
                       count_passing=int((err[s]<.5).sum())) for name,s in REGIONS.items()}
    return diag


def arithmetic(short,long,gap,detail=True):
    for key in ("pts","spacing","prf","s","delta"):
        np.testing.assert_array_equal(short[key],long[key])
    record=dict(gap=gap,inputs=[{k:a[k] for k in ("origin","sha256")} for a in (short,long)])
    units=short["spacing"]
    for choice in (["total","context","core"] if detail else ["total"]):
        vals=component(short,choice)
        truth=trim(component(long,choice))
        comp=compose(vals,gap)
        fixed=focus.reference(truth)
        predicted=comp[ALL]
        raw=truth[ALL]
        actual=raw-fixed[None]
        moving=compose(corrected(vals),gap)
        fields={"raw":(predicted,raw),"after_reference":(moving,actual)}
        if detail:
            fields["same_fixed_reference"]=(predicted-fixed[None],actual)
            fields["recompute_reference"]=(corrected(comp),actual)
        results=record[choice]={}
        for name,(z,w) in fields.items():
            y,x=z*units,w*units
            primary=choice=="total" and name in ("raw","after_reference")
            results[name]=joint(y,x,detail and primary)
            if detail and name in ("raw","after_reference"):
                for k,key in enumerate(["azimuth","range"]):
                    results[name][key]=joint(y[:,:,k:k+1],x[:,:,k:k+1])
                if primary:
                    results[name]["diagnostics"]=ancillary(y,x)
    record["passes"]=all(record["total"][key]["meets"] for key in ("raw","after_reference"))
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse",type=Path)
    parser.add_argument("--fine",type=Path)
    parser.add_argument("--case",choices=["raw","c1","c2","noise"],default="raw")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--exact",action="store_true")
    parser.add_argument("--new-build",action="store_true",help="Use remeasured files with their own checksums")
    args=parser.parse_args()
    if digest(PLAN)!=(HERE/"closure_plan.sha256").read_text().split()[0]:
        raise ValueError("Unexpected plan")
    if (not args.coarse and not args.fine) or (args.exact and (not args.coarse or args.case!="raw")):
        parser.error("Supply the required input directory")
    out=dict(plan_sha256=digest(PLAN),scene=S["scene"],case=args.case,
        official_snapshot=not args.new_build,scope=S["limits"],centers=[-805,805],peaks=PEAKS)
    for key,folder in [("fine",args.fine),("sweep",args.coarse)]:
        if folder is None:
            continue
        short=read(folder,key,args.case,2,not args.new_build)
        group=out[key]={}
        gaps=EXACT if key=="sweep" and args.exact else [88.57]
        for gap in gaps:
            b=read(folder,key,args.case,gap,not args.new_build)
            result=arithmetic(short,b,gap,gap==88.57)
            group[str(gap)]=result
            print(key,args.case,gap,result["passes"],
                [[v[k]["passing"] for k in REGIONS] for v in
                    (result["total"][s] for s in ("raw","after_reference"))])
    args.out.write_text(json.dumps(clean(out),indent=1,allow_nan=False)+"\n")
    print(digest(args.out))


if __name__=="__main__":
    main()
