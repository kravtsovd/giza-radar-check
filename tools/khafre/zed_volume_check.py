"""Independent replay of saved masks and secant bounds for each admissible volume.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7699184358
"""
import argparse
import base64
import json
import math
import hashlib
from pathlib import Path
import numpy as np
from zed_shared_check import geometry, projectors, integral, convert, tables, MASS


def air(s,n):
    flags=np.unpackbits(np.frombuffer(base64.b64decode(s),dtype=np.uint8),bitorder="little")
    assert flags.size==n
    return flags.astype(float)


def verify(entry,s,raw,tab,design,divisions,replay=geometry):
    A,rays,den,fwd,rev=replay(s,raw,tab)
    idx,B,counts,proj=design
    assert den[idx].min()>0
    i,j,L,cap,f0,wt,extra,u=rays
    i,j=i.astype(int),j.astype(int)
    scale=np.sqrt(B)/den[idx]
    rock,iron,curves=tab
    def change(x,where=slice(None)):
        E=convert(100*raw["rho"]*(L[where,None]-cap[where,None]*x)/u[where,None]+extra[where,None],
                  rock[::-1])+MASS
        return integral(E,np.broadcast_to(u[where,None],E.shape),curves)/f0[where,None]-1.
    def predict(x):
        mat=np.zeros((30*raw["q"],30*raw["q"]))
        np.add.at(mat,(i,j),wt*change((A@x)[:,None]).ravel())
        return scale*fwd(mat)[idx]
    reference=proj("quad",counts)
    n=A.shape[1]
    assert n==entry["n"]
    comparison=[]
    supports=[]
    # check all individual masks and derive prices from new chord secants.
    for count,record in entry["examples"].items():
        volume=int(count)
        binary=air(record['mask'],n)
        assert int(binary.sum())==volume
        residual=proj("quad",predict(binary)-counts)
        score=residual@residual-reference@reference
        np.testing.assert_allclose(score,record["binary"],atol=1.e-6,rtol=0)
        comparison.append(dict(air=volume,points=n,score=score,difference=score-record["binary"]))
        if count not in entry["supports"]:
            continue
        cells=record['cell_fractions']
        x=air(cells['solid_air'],n)
        x[cells['index']]=cells['value']
        assert abs(x.sum()-volume)<1.e-6
        y=proj("quad",predict(x)-counts)
        np.testing.assert_allclose(y,record["y"],atol=1.e-7,rtol=0)
        probe=np.zeros((30,30))
        probe[idx]=2*scale*y
        c=rev(probe)[i,j]*wt
        t=A@x
        lo,hi=np.maximum(0.,t-1./32),np.minimum(1.,t+1./32)
        V=change(np.stack([lo,hi,np.ones_like(t)],axis=1))
        m=c*np.where(c>=0,(V[:,1]-V[:,0])/(hi-lo),V[:,2])
        supports.append(dict(c=c,m=m,volume=volume,y=y,offsets=[]))
    knots=np.arange(divisions+1)[None,:]/divisions
    for k in range(0,len(i),320):
        sl=slice(k,k+320)
        F=change(knots,sl)
        assert np.min(np.diff(F,axis=1))>=-1.e-12
        for v in supports:
            c=v["c"][sl,None]
            m=v["m"][sl,None]
            a=c*np.where(c>=0,F[:,:-1],F[:,1:])
            b=m*np.where(m>=0,knots[:,1:],knots[:,:-1])
            v["offsets"].append(math.fsum(np.min(a-b,axis=1)))
    for v in supports:
        costs=np.sort(A.T@v.pop("m"))
        y=v.pop("y")
        del v["c"]
        C=math.fsum(v.pop("offsets"))-2*math.fsum(y*reference)
        W=math.fsum(y*y)
        ref=math.fsum(reference*reference)
        def linear(k):
            index=int(k)
            return C+math.fsum(costs[:index])+(k-index)*(costs[index] if index<len(costs) else 0.)
        def lower(k):
            return max(0.,linear(k))**2/(4*W)-ref
        lo,hi=0.,float(n)
        for j in range(58):
            mid=.5*(lo+hi)
            if lower(mid)>1.e-8:
                hi=mid
            else:
                lo=mid
        assert hi==n or costs[int(hi)]>0
        v.update(excluded_above=hi/n,lower70=lower(7*n//10))
        for r in comparison:
            assert lower(r["air"])<=r["score"]+1.e-6
    out=dict(tested=comparison,checks=supports,possible=max([r['air']/n for r in comparison if r['score']<0]+[0.]),
             excluded_above=min(v["excluded_above"] for v in supports),lower70=max(v["lower70"] for v in supports))
    print(s["site"],n,out["possible"],out["excluded_above"],out["lower70"],flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("result","tables","csv","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--intervals",type=int,default=512)
    a=p.parse_args()
    doc=json.loads(a.result.read_text())
    raw=json.loads((a.result.parent/"share178f.json").read_text())
    assert raw["q"]==doc["q"]==9 and raw["allow_migration"]
    assert hashlib.sha256(a.csv.read_bytes()).hexdigest()==raw["input_sha256"][a.csv.name]
    raw["grid"]=doc["grid"]
    tab=tables(a.tables,raw["input_sha256"])
    design=projectors(a.csv,True)
    out=dict(rule=doc["rule"],digest=hashlib.sha256(a.result.read_bytes()).hexdigest(),
        check="Uses slab geometry, direct sums and a fresh bisection over missing volume. Each reported layout has the indicated number of air cells. Same data, grid, orientations and material model.",
        intervals=a.intervals,sites={})
    for key,entry in doc["sites"].items():
        out["sites"][key]=verify(entry,raw["scores"][key],raw,tab,design,a.intervals)
    a.out.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
