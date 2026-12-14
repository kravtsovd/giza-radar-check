"""Transfer the previously selected Khafre shapes to the remainder of the published table.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698961813
"""
import argparse
from pathlib import Path
import json
import numpy as np
import zed_joint as j
from zed_shared import save,reg,law,z,load_trace

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698961813"
SITES=("casing_base","lower_mouth_tip")


def dataset(src):
    # no threshold on recorded events. Recover the comparison that gives Pearson 905.
    rows=[r for r in z.cells(src).values() if r["b"]>30]
    x={a:np.array([r[b] for r in rows]) for a,b in zip(("b","seen","row","col","zen"),("b","n","i","j","zen"))}
    x["idx"]=x["row"],x["col"]
    x["r"]=(x["seen"]-x["b"])/np.sqrt(x["b"])
    e,n,u=z.rays(1)[:3]
    x["e"]=(e*u)[x["idx"]]
    x["n"]=(n*u)[x["idx"]]
    x["nuisance"]={k:z.basis(x,k) for k in z.TAGS}
    m=x["zen"]<=35
    d=z.dataset(src)
    for k in ("b","seen","row","col","r","e","n"):
        np.testing.assert_array_equal(x[k][m],d[k])
    assert len(m)==750 and round(x["r"]@x["r"])==905 and m.sum()==432
    return x,d,m


def mapping(data,d,m):
    A=data['nuisance']['quad']
    P=d['nuisance']['quad']
    R=A[m]
    T=np.linalg.lstsq(R,P,rcond=None)[0]
    H=z.mm(A,T)
    np.testing.assert_allclose(H[m],P,rtol=0,atol=1e-10)
    return H


def held_out(data,d,m):
    H=mapping(data,d,m)
    fit,_=j.background(d)
    wide,_=j.background(data)
    def evaluate(v,cap):
        R=v-data["r"]
        y,peak,c=fit(R[m],cap)
        correction=z.mm(H,c)
        delta=correction/np.sqrt(data['b'])
        assert np.max(abs(correction[m]+R[m]-y))<1.e-8
        residual=correction+R
        yr,all_peak,_=wide(R,cap)
        return dict(inner=y@y,outer=residual[~m]@residual[~m],
                    raw_outer=R[~m]@R[~m],raw_total=R@R,refit=yr@yr,
                    extrapolated_min=min(delta[~m]),extrapolated_max=max(delta[~m]),
                    at_limit_outside=0 if cap is None else int((abs(delta[~m])>cap+1.e-9).sum()),
                    smallest_relative_rate=min(1+delta+v/np.sqrt(data["b"])),
                    all_bin_refit_peak=all_peak,inner_peak=peak,outer_extra=v[~m]@np.sqrt(data["b"][~m]))
    null={str(L):evaluate(np.zeros(len(m)),L) for L in j.CAPS}
    def compare(v,L):
        vals=evaluate(v,L)
        rec=null[str(L)]
        delta={k:vals[k]-rec[k] for k in ["inner","outer","raw_outer","raw_total","refit"]}
        delta["combined"]=delta["inner"]+delta["outer"]
        assert vals["smallest_relative_rate"]>0
        return dict(fit=vals,change=delta)
    return compare,null


def load(a):
    a.grid=j.GRID
    a.coverage=a.inputs/"coverage.json"
    a.registrations=a.views/"tie94/ties.json"
    src=a.inputs/"directions.csv"
    raw={}
    joint={}
    files={}
    for k,prior in [("cut","a"),("extended","b")]:
        f=a.folder/("joint180"+prior+".json")
        rec=json.loads(f.read_bytes())
        files[f.name]=reg.digest(f)
        p=a.folder/rec["witness_file"]
        assert reg.digest(p)==rec["witness_digest"]
        v=json.loads(p.read_bytes())
        for path in (src,a.coverage,a.registrations,*(a.tables/name for name in (*law.DATA,*law.FILES))):
            assert v['input_sha256'][path.name]==reg.digest(path)
        raw[k]=v
        joint[k]=rec["sites"]
    data,d,m=dataset(src)
    rows={r[1]:r for r in reg.rows(a) if r[0]=='137' and r[-1]}
    return (data,d,m),raw,joint,files,rows,law.load_tables(a.tables,False),load_trace(a)


def shapes(joint,key):
    for group in ("cut","extended"):
        for name,v in joint[group][key]["trials"].items():
            item=j.shape_projection(np.array(v['voxel_fractions']),v['allocation'],True)
            assert item.sum()==2800
            np.testing.assert_array_equal(item.reshape(100,40).sum(axis=0),v["example"]["air_per_slice"])
            yield group,name,item,v


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs","tables","folder","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--views",type=Path,default=Path(__file__).resolve().parent/"views")
    p.add_argument("--q",type=int,default=9)
    p.add_argument("--intervals",type=int,default=256)
    p.add_argument("--steps",type=int,default=75)
    p.add_argument("--sites",nargs="+",choices=SITES,default=SITES)
    p.add_argument("--replay-only",action="store_true")
    return p


def main():
    a=arguments().parse_args()
    a.extend=True
    (data,d,m),raw,joint,files,rows,tab,helper=load(a)
    compare,null=held_out(data,d,m)
    fit,_=j.background(data)
    baseline={L:null[str(L)]['refit'] for L in j.CAPS}
    report=dict(plan=PLAN,q=a.q,intervals=a.intervals,steps=a.steps,source_hash=files,
        notes="Printed B greater than 30. Past 35 degrees the extrapolated calibration is not clipped. Compare inner predictions including migration. Joint shape optimization uses the same quadratic freedom for both hypotheses throughout the union. Weights fixed to printed B. Every comparison reuses known counts.",
        observed=int(sum(data['seen'])),prediction=int(sum(data['b'])),inner=int(m.sum()),rest=int((~m).sum()),
        inner_observed=int(data['seen'][m].sum()),rest_observed=int(data['seen'][~m].sum()),null=null,sites={})
    for key in a.sites:
        g,stuff,M,fwd,bwd,actual=j.setup(a,rows[key],data,tab,helper)
        out=dict(rays=len(g["cap"]),extra=g["extra"],extrapolation=g["baseline_extrapolation"],
                 min_energy=g["min_energy"],low_support_rays=g["low"],smallest_den=min(g["den"]),cases={})
        for group,name,item,v in shapes(joint,key):
            y=actual(item)
            L=v["fit_cap"]
            record=compare(y,L)
            if group=="extended" and a.q==9:
                assert abs(record["change"]["inner"]-v["example"]["delta"][str(L)])<1.e-6
            out["cases"][group+"/"+name]=record
            if name in ('0.15/any','0.2/any','None/any','None/equal'):
                print(key,group,name,*[round(record["change"][k],3) for k in ('inner','outer','combined','refit')],
                      record["fit"]["at_limit_outside"],flush=True)
        if not a.replay_only:
            x=np.array(raw["extended"]["scores"][key]["cases"]["quad"]["x"])
            a.families=((.15,'any'),(None,'any'),(.20,'any'),(None,'equal'),(None,'floor'))
            j.solve(a,x,data,g,stuff,M,fwd,bwd,actual,fit,baseline,out,key)
        report["sites"][key]=out
        save(a.out,report)


if __name__=="__main__":
    main()
