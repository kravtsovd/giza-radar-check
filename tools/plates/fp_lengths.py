"""How many short windows reproduce a field lag? Uses fp_transfer.py and fp01.py.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7701592508
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7701822555
https://diapiro.geo3bcn.csic.es/gt/mschi/SCIENCE/2018-Romero_EbroBasin.txt
https://doi.org/10.1029/2018JB015498
Network data CC BY 4.0, https://doi.org/10.15778/RESIF.ZU2015
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import signal
import fp01 as b
import fp_transfer as t

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7701592508"
SECOND="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7701822555"
MARKS={"FP01":[55,116],"FP02":[77],"FP03":[],"FP04":[103,114]}
SETS=[1,2,4,5,10,15,20,30,60]
HOURS=[1,2,3,4,6,8,12,24]
L=b.LAGS
N=30
assert list(L)==list(range(30,130))
assert b.FILTERS[1:5]==[(4,8),(5,10),(6,12),(7,14)]


def wins(y,marks):
    if not len(y):
        return dict(n=0,hits={str(g):0 for g in marks})
    j=y.argmin(axis=-1)
    m=np.min(y,axis=-1)<0
    return dict(n=len(y),hits={str(g):int(np.sum(m & (abs(L[j]-g)<=3)))for g in marks})


def outline(y,marks):
    j=int(np.argmin(y))
    G={}
    local=L[1:-1][(y[1:-1]<0)&(y[1:-1]<y[:-2])&(y[1:-1]<=y[2:])]
    for g in marks:
        nearby=abs(L-g)<=3
        jj=int(np.argmin(np.where(nearby,y,np.inf)))
        kmin=local[abs(local-g)<=3]
        G[str(g)]=dict(lag_cs=int(L[jj]),value=float(y[jj]),wins=bool(nearby[j] and y[j]<0),
          sample_rank=int(np.sum(y<=y[jj])),local_minima_cs=kmin.tolist(),
          local_rank=(int(np.sum(y[local-N]<=np.min(y[kmin-N])))if len(kmin) else None))
    return dict(minimum_cs=int(L[j]),value=float(y[j]),windows=G,local_minima_cs=local.tolist(),curve=y.tolist())


def lengths(y,times,marks):
    # keep each averaging block on its UTC grid. Never bring disconnected hours together.
    assert len(times)==len(set(times))==len(y)
    short=y[:,1:]
    within={str(m):wins(short.reshape(-1,m,len(L)).mean(axis=1),marks)for m in SETS}
    idx=dict(zip(times,range(len(times)),strict=True))
    groups={}
    for h in HOURS:
        ids=[[idx[(k,i+u)]for u in range(h)] for k,i in times if i%h==0 and
             all((k,i+u)in idx for u in range(h))]
        groups[str(h)]={}
        for method,z in [("quarters",short.mean(axis=1)),("intact",y[:,0])]:
            v=z[ids].mean(axis=1)if ids else []
            groups[str(h)][method]=wins(v,marks)
    assert within["60"]==groups["1"]["quarters"]
    return dict(within=within,hours=groups)


def thresholds(records,marks):
    result={}
    for method in ["quarters","intact"]:
        series=[]
        if method=="quarters":
            series=[(str(m)+" snippets",[r["within"][str(m)]for r in records]) for m in SETS[:-1]]
        series += [(str(h)+" h",[r["hours"][str(h)][method]for r in records])for h in HOURS]
        result[method]={}
        for g in marks:
            for percent in (50,80):
                key=str(g)+"cs_"+str(percent)+"pct"
                result[method][key]=next((label for label,pair in series if all(
                    a["n"]>=10 and 100*a["hits"][str(g)]>=a["n"]*percent for a in pair)),None)
    return result


def summarize(x,marks):
    v={"band":x[:,:,1],"seven":x[:,:,:7].mean(axis=2),"wide":x[:,:,7],"figure6":x[:,:,1:5].mean(axis=2)}
    summary={}
    for method,y in v.items():
        summary[method]={}
        for label,chunk in (("hour",y[:,0]),("short",y[:,1:].reshape(-1,len(L)))):
            summary[method][label]=dict(stack=outline(chunk.mean(axis=0),marks),**wins(chunk,marks))
    individual=[]
    for i in range(1,5):
        individual.append(outline(x[:,0,i].mean(axis=0),marks))
    # Include all centers of the specified search. At the scan ends only interior minima are accessible.
    windows=[int(g)for g in L if all(any(abs(j-g)<=3 for j in o["local_minima_cs"])for o in individual)]
    return dict(methods=summary,hour_octaves=individual,common_centers_cs=windows)


def impulse(n):
    # Deterministic power response. Forward and reverse passes yield H times its conjugate.
    # No random records were created. This linear reference has no phase normalization.
    values=[]
    for band in b.FILTERS:
        sos=signal.butter(4,band,btype="bandpass",fs=b.FS,output="sos")
        f,h=signal.sosfreqz(sos,worN=n,whole=True,fs=b.FS)
        ac=np.fft.ifft(abs(h)**4).real
        values.append(outline(ac[L]/ac[0],[55,77,103,114,116]))
    return values

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","cache","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    pairs={}
    fast=impulse(32768)
    slow=impulse(262144)
    for x,y in zip(fast,slow,strict=True):
        np.testing.assert_allclose(x["curve"],y["curve"],atol=1.e-12,rtol=0.)
    for sta,marks in MARKS.items():
        days,tr=t.read(a.data,a.cache,sta)
        halves=[];blocks=[]
        for start in (60,75):
            times=sorted(d for d in tr if start<=d[0]<start+15)
            if len(times)<48:
                raise RuntimeError("inadequate complete hours: "+sta)
            x=np.stack([tr[d]for d in times],axis=0)
            halves.append(summarize(x,marks))
            blocks.append(lengths(x[:,:,1],times,marks))
            del x
        del tr
        pairs[sta]=dict(halves=halves,daily=[{k:v for k,v in d.items() if k!="selected"}for d in days],
                       blocks=blocks,first_both=thresholds(blocks,marks) if sta in ("FP01","FP02") else {})
        print(sta,pairs[sta]["first_both"],[o["common_centers_cs"]for o in halves],flush=True)
    ans=dict(procedure=PLAN,additional=SECOND,source="https://doi.org/10.15778/RESIF.ZU2015",script_sha256=b.digest(Path(__file__)),
        dependencies_sha256=[b.digest(Path(o.__file__))for o in (b,t)],archive_start="2016-03-15",
        split="2016-03-30",last="2016-04-13",reference_cs=MARKS,lag_cs=L.tolist(),tolerance_cs=3,
        units="cs means a hundredth of a second. Hour groups start at midnight UTC. A group with a missing hour is omitted. Quarters use the first 15 s from every minute.",
        method="The target refers to the most negative sample within the scan. A local rank uses only negative local minima. The four-band comparison also lists every center within 3 samples of a negative local minimum in each of the four bands.",
        filters_Hz=b.FILTERS,power_correlation_only=slow,stations=pairs)
    a.out.write_text(json.dumps(ans,separators=(",",":"),allow_nan=False)+"\n")


if __name__=="__main__":
    main()

