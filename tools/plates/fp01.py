"""Station FP01, first minute quarters vs hourly stacks.
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7700667926
https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2018JB015498 (figure 6)
Waveforms ZU 2015, https://doi.org/10.15778/RESIF.ZU2015 via EPOS-France.
Use Python, numpy, scipy and pymseed 1.1.0. All start times are UTC.
"""
import argparse, calendar, hashlib, json, os
from pathlib import Path
from datetime import date, timedelta
import numpy as np
from scipy import fft, signal
from pymseed import MS3RecordReader

PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7700667926"
INTERVAL=10000000
FS=100
LAGS=np.arange(30,130)
GATES=np.arange(35,126,10)
FILTERS=[(i,2*i)for i in range(3,10)]+[(3,12)]
START=date(2016,1,15)
DAYS=60
H=3600*FS


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(folder,day,station="FP01"):
    # EPOS serves whole packets across requested day boundaries. Keep only unique on-grid samples of the named day.
    begin=calendar.timegm(day.timetuple())*FS
    arr=np.full(24*H,np.nan)
    files={}
    clashes=0
    for f in sorted(folder.glob(day.strftime("%Y%m%d")+"T*.mseed")):
        meta=json.loads(f.with_suffix(".json").read_bytes())
        assert meta["sha256"]==digest(f)
        files[f.name]={k:meta[k] for k in ('url','sha256','bytes')}
        with MS3RecordReader(f,unpack_data=True)as seq:
            for r in seq:
                assert r.sourceid=="FDSN:ZU_"+station+"_00_H_H_Z" and r.samprate==FS and r.starttime%INTERVAL==0
                a=int(r.starttime//INTERVAL)-begin
                i=max(0,a)
                j=min(24*H,a+r.samplecnt)
                if j<=i:
                    continue
                now=r.np_datasamples[i-a:j-a]
                used=np.isfinite(arr[i:j])
                if np.any(used):
                    assert np.array_equal(arr[i:j][used],now[used])
                    clashes+=int(used.sum())
                arr[i:j]=now
    data=arr.reshape(24,H)
    full=np.isfinite(data).all(axis=1)
    accepted=np.flatnonzero(full)
    coverage=dict(day=str(day),stream="ZU."+station+".00.HHZ",files=files,
                  seconds=int(np.sum(np.isfinite(arr)))/FS,overlap=clashes,
                  utc_hours=accepted.tolist())
    return coverage,data[accepted]


def phase_curve(a,corners,check=False):
    sos=signal.butter(4,corners,btype='bandpass',fs=FS,output='sos')
    x=signal.sosfiltfilt(sos,a-np.mean(a,axis=-1,keepdims=True),axis=-1)
    phase=signal.hilbert(x,axis=-1)[...,100:-100]
    amp=abs(phase)
    if not np.isfinite(amp).all() or not np.min(amp)>0:
        raise ValueError("undefined phase in a complete window")
    phase/=amp
    n=phase.shape[-1]
    # Only these short lags. Padding the requested interval avoids circular wrap.
    spec=fft.fft(phase,n=fft.next_fast_len(n+int(LAGS[-1])),axis=-1,workers=1)
    num=fft.ifft(np.square(np.abs(spec)),axis=-1,workers=1).real[...,LAGS]
    score=num/(n-LAGS)
    assert np.max(abs(score))<=1.+1.e-10
    if check:
        f=phase[0]
        short=score[0]
        for j in (0,25,57,99):
            m=int(LAGS[j])
            expected=np.sum((f[:-m].conj()*f[m:]).real)/(n-m)
            np.testing.assert_allclose(short[j],expected,rtol=0,atol=2.e-12)
    return score


def day_score(day,numeric,cache,station='FP01'):
    meta,x=records(numeric,day,station)
    if not len(x):
        return meta,None
    fn=cache/(str(day)+".npz")
    key=hashlib.sha256(json.dumps([meta,PLAN,FILTERS,"PCC2v1"],sort_keys=True).encode()).hexdigest()
    if fn.exists():
        with np.load(fn,allow_pickle=False)as f:
            if str(f['key'])==key:
                return meta,f['curves']
    ans=[]
    for j,h in enumerate(x):
        sn=h.reshape(60,60*FS)[:,:15*FS]
        assert sn.shape==(60,1500)
        results=[]
        for corners in FILTERS:
            whole=phase_curve(h[None,:],corners,check=j==0)
            short=phase_curve(sn,corners,check=j==0)
            results.append(np.concatenate([whole,short]))
        ans.append(np.stack(results,axis=1))
    A=np.stack(ans)
    assert A.shape==(len(x),61,8,100)
    with fn.with_suffix(".part").open("wb")as f:
        np.savez(f,curves=A,key=key)
    os.replace(fn.with_suffix(".part"),fn)
    return meta,A

def facts(curves):
    assert curves.ndim==2 and curves.shape[-1]==len(LAGS)
    j=curves.argmin(axis=1)
    t=LAGS[j]
    low=curves[np.arange(len(curves)),j]
    ok=low<0
    wins=ok[:,None] & (np.abs(t[:,None]-GATES[None,:])<=3)
    gates=np.stack([np.min(curves[:,abs(LAGS-z)<=3],axis=1)for z in GATES],axis=1)
    # Rank 1 means all nine comparison minima are higher. Count ties against the target.
    rank=np.sum(gates<=gates[:,2:3],axis=1)
    assert np.min(rank)>=1 and np.max(rank)<=10
    total=wins.sum(axis=0)
    assert total.sum()<=len(j)
    return dict(n=len(curves),hit=int(total[2]),wins=total.tolist(),
        closer_than_each=bool(total[2]>np.max(np.delete(total,2))),
        outside=int(len(curves)-total.sum()),rank_counts=np.bincount(rank,minlength=11)[1:].tolist(),
        median_rank=float(np.median(rank)),mean_rank=float(np.mean(rank)),median_at_lag=float(np.median(curves[:,25])),
        negative=int(ok.sum()),all_minima=np.bincount(j,minlength=100).tolist())


def stack(curves,details=True):
    v=np.mean(curves,axis=0)
    t=int(np.argmin(v))
    gate=np.min(v[np.abs(LAGS-55)<=3])
    ans=dict(lag_s=float(LAGS[t])/100,minimum=float(v[t]),
             hit=bool(v[t]<0 and abs(LAGS[t]-55)<=3),target_minimum=float(gate),
             target_rank=int(sum(np.min(v[np.abs(LAGS-k)<=3])<=gate for k in GATES)))
    if details:
        ans["values"]=v.round(12).tolist()
    return ans


def describe(x,full=False):
    out={}
    for tag,curves in [("hour",x[:,0]),("short",x[:,1:].reshape(-1,100))]:
        out[tag]=dict(picks=facts(curves),stack=stack(curves,full))
    return out


def summary(x,full=False):
    return dict(primary=describe(x[:,:,:7].mean(axis=2),full),wide=describe(x[:,:,7],full),
                octave_hours=[stack(x[:,0,i],full)for i in range(7)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--days",type=int,choices=range(1,61),default=DAYS)
    a=p.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True)
    entries=[]
    halves=[[],[]]
    for k in range(a.days):
        day=START+timedelta(days=k)
        rec,curves=day_score(day,a.data,a.cache)
        if curves is not None:
            halves[k//30].append(curves)
            rec["score"]=summary(curves)
        entries.append(rec)
        print(day,len(rec["utc_hours"]),flush=True)
    if a.days<DAYS:
        return
    results=[summary(np.concatenate(arrays),True)for arrays in halves]
    adequate=all(v["primary"]["hour"]["picks"]["n"]>=48 for v in results)
    check=adequate and all(v["primary"]["hour"]["stack"]["hit"]for v in results)
    short=[v["primary"]["short"]["picks"]for v in results]
    passed=check and all(c["hit"]*2>=c["n"] and c["closer_than_each"]for c in short)
    report=dict(plan=PLAN,script_sha256=digest(Path(__file__)),publication="https://doi.org/10.1029/2018JB015498",
        archive="https://doi.org/10.15778/RESIF.ZU2015",sensor="https://ws.resif.fr/fdsnws/station/1/query?station=FP01&channel=HHZ&level=channel&format=text",
        description="100 Hz vertical velocity instrument. Times are UTC. Non-overlapping days, hours and first 15 seconds per minute. Linear mean of phase-only autocorrelations. This is a variant of the published procedure. No new absolute depth estimate.",
        filters_Hz=FILTERS,scan_s=(LAGS/100).tolist(),comparison_s=(GATES/100).tolist(),tolerance_s=.03,
        enough_data=adequate,hourly_reference_recovered=check,reliable_short=passed,by_half=results,
        pooled=summary(np.concatenate(halves[0]+halves[1]),True),days=entries)
    a.out.write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")
    for v in results:
        for m in ["hour","short"]:
            f=v["primary"][m]
            print(m,f["picks"]["n"],f["picks"]["hit"],f["stack"]["lag_s"],f["stack"]["target_rank"])
    print("adequate reference short",adequate,check,passed)


if __name__=="__main__":
    main()

