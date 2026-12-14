"""Second estimate on all published directions with prediction above 30.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7698961813
"""
from zed_joint_check import (Path,json,argparse,hashlib,np,D,tables,projectors,design,mask,verify)


def independent(a,data,key,both,out):
    idx,B,counts,_=both
    r,c=idx
    p,q=D*(46.5+3*r),D*(46.5+3*c)
    n,e=np.cos(p),-np.sin(p)*np.cos(q)
    X=np.column_stack((1+0*n,e,n,e*n,e**2,n**2))*np.sqrt(B)[:,None]
    inner=np.sin(p)*np.sin(q)>=np.cos(35*D)
    assert inner.sum()==432
    fit1=design((r[inner],c[inner]),B[inner])[0]
    def evaluate(predict,fit):
        def losses(v,L):
            res=v-counts
            y,small,_,_,gap=fit1(res[inner],L)
            coef=np.linalg.lstsq(X[inner],y-res[inner],rcond=None)[0]
            change=np.einsum("ij,j->i",X,coef)
            np.testing.assert_allclose((res+change)[inner],y,atol=1e-9,rtol=0)
            total=fit(res,L)
            held=(res+change)[~inner]
            return np.array([small,held@held,total[1]]),max(total[-1],gap)
        for group,letter in [("cut","a"),("extended","b")]:
            path=a.result.parent/("joint180"+letter+".json")
            assert hashlib.sha256(path.read_bytes()).hexdigest()==data["source_hash"][path.name]
            for name,v in json.loads(path.read_bytes())["sites"][key]["trials"].items():
                tag=group+"/"+name
                L=v["fit_cap"]
                ref=data["sites"][key]["cases"][tag]["change"]
                z=predict(mask(np.array(v["voxel_fractions"]),v["allocation"]))
                u,gap=losses(z,L)
                base,_=losses(np.zeros_like(z),L)
                diff=u-base
                expected=np.array([ref[k] for k in ("inner","outer","refit")])
                err=max(abs(diff-expected))
                assert err<1.e-4,(key,tag,expected,diff,err)
                out[tag]=dict(inner=diff[0],outer=diff[1],refit=diff[2],max_difference=err,gap=gap)
        print(key,"transfer",max(t["max_difference"] for t in out.values()),flush=True)
    return evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["result","csv","tables","out"]:
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--intervals",type=int,default=256)
    a=p.parse_args()
    data=json.loads(a.result.read_text())
    assert data['q']==9
    ref=a.result.parent/"share178f.json"
    refhash=json.loads((a.result.parent/"joint180b.json").read_bytes())["witness_digest"]
    assert hashlib.sha256(ref.read_bytes()).hexdigest()==refhash
    raw=json.loads(ref.read_bytes())
    assert hashlib.sha256(a.csv.read_bytes()).hexdigest()==raw['input_sha256'][a.csv.name]
    tab=tables(a.tables,raw["input_sha256"])
    d=projectors(a.csv,True)
    out=dict(plan=data['plan'],input_digest=hashlib.sha256(a.result.read_bytes()).hexdigest(),
             note="Same independent slab, table, integration and calibration check as zed_joint_check. Fitted inner background continued by its six polynomial coefficients. Angular, source and geometry assumptions shared.",
             intervals=a.intervals,scores={},transfer={})
    for k,entry in data['sites'].items():
        hits=out["transfer"][k]={}
        out['scores'][k]=verify(raw,raw['scores'][k],entry,tab,d,a.intervals,independent(a,data,k,d,hits))
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
