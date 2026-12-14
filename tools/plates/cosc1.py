"""Swedish borehole control. Run with source archive and an output folder. See plan:
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7702360504
Krauss, Giese, Buske and Simon (2020), https://doi.org/10.5880/GFZ.4.2.2020.010
CC BY 4.0. Uses only the decoded vertical component and final vertical gather.
"""
from pathlib import Path
import argparse,hashlib,struct,json,zipfile
import numpy as np
from scipy import signal

URL="https://datapub.gfz-potsdam.de/download/10.5880.GFZ.4.2.2020.010nuig/2020-010_Krauss-et-al_COSC-1_ZOVSP_Data.zip"
ARCHIVE="869a87bd461bdb70dad9b869e62d9f11140cbb3c9db6a799919ba586a8756f6b"
PLAN="https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7702360504"
PUBLICATION="https://tubaf.qucosa.de/api/qucosa%3A23371/attachment/ATT-0/"
CORE="https://doi.org/10.1029/2020GC009376"
SITES=[(195,32,10),(500,90,15),(1250,220,15),(2000,350,15),(2480,425,15)]
FILTER=(25,150)


def sha(a):
    return hashlib.sha256(a).hexdigest()


def ibm(a):
    # the early gather uses base-16 exponents. The final file uses IEEE.
    mant=(a&0xffffff).astype(np.float64)
    mant[(a>>31)==1]*=-1
    exp=((a>>24)&127).astype(np.int32)
    return np.ldexp(mant,(exp-64)*4-24)


def read(file):
    assert file.stat().st_size==82901428 and sha(file.read_bytes())==ARCHIVE
    assert ibm(np.array([0x41100000,0xc1200000,0x40800000],np.uint32)).tolist()==[1,-2,.5]
    with zipfile.ZipFile(file) as z:
        arrays=[];logs=[]
        for suffix,code,samples,n in [("3C_PreProc.sgy",1,3501,3708),("FinProc.sgy",5,8427,1236)]:
            name,=[a for a in z.namelist()if a.endswith(suffix)]
            buf=z.read(name)
            assert struct.unpack_from(">H",buf,3216)[0]==1000
            assert struct.unpack_from(">H",buf,3220)[0]==samples
            assert struct.unpack_from(">H",buf,3224)[0]==code
            step=240+4*samples
            assert n*step+3600==len(buf)
            def word(k,dtype):
                return np.ndarray((n,),dtype,buffer=buf,offset=3600+k,strides=(step,))
            assert np.all(word(114,">u2")==samples) and np.all(word(116,">u2")==1000)
            assert np.all(word(108,">i2")==0)
            if code==1:
                assert np.all(word(68,">i2")==-10000)
                zz=-word(40,">i4").astype(float).reshape(-1,3)/10000
                assert np.all(zz[:,1:]==zz[:,:1])
                depths=zz[:,2].copy()
                k=np.arange(2,n,3)
            else:
                k=np.arange(n)
                assert (abs(word(80,">i4")-depths)<2).all()
            assert np.array_equal(word(0,">i4")[k],np.arange(3,3709,3))
            a=np.ndarray((n,samples),">u4"if code==1 else ">f4",buffer=buf,
                         offset=3840,strides=(step,4))[k]
            x=ibm(a)if code==1 else a.astype(float)
            assert np.all(np.isfinite(x))
            arrays.append(x)
            nz=np.any(x!=0,axis=0)
            logs.append(dict(name=name,sha256=sha(buf),format=code,n=n,samples=samples,
                        first_and_last_nonzero_ms=np.flatnonzero(nz)[[0,-1]].tolist(),
                        empty_vertical_traces=int(np.sum(~np.any(x,axis=1)))))
    assert np.all(np.diff(depths)>0)
    return depths,arrays[0],arrays[1],logs


def monotonic(a):
    # Equal-weight least squares for successive medians, pooling any decreasing runs.
    blocks=[]
    for y in a:
        blocks.append([y,1])
        while len(blocks)>1 and blocks[-1][0]<blocks[-2][0]:
            b,n=blocks.pop();c,m=blocks.pop()
            blocks.append([(n*b+m*c)/(n+m),n+m])
    return np.array([p for p,n in blocks for _ in range(n)])


def first(z,x):
    y=signal.sosfiltfilt(signal.butter(4,FILTER,btype="bandpass",fs=1000,output="sos"),x,axis=1)
    env=np.abs(signal.hilbert(y,axis=1))
    t=np.arange(x.shape[1])
    dist=np.hypot(z,28.8)
    gate=(t>=dist[:,None]/7)&(t<=dist[:,None]/4.5+10)
    mx=(env*gate).max(axis=1)
    ok=mx>0
    threshold=gate&(env>=.25*mx[:,None])&ok[:,None]
    raw=np.argmax(threshold,axis=1).astype(float)
    raw[~ok]=np.nan
    def median(m):
        v=raw[(np.abs(z-m)<=10)&ok]
        return np.median(v)if len(v)else np.nan
    pooled=np.array([median(m)for m in z])
    use=np.isfinite(pooled)
    p=np.interp(z,z[use],monotonic(pooled[use]))
    train=ok&(z>=200)&(z<=900)
    slope=float(dist[train]@p[train]/(dist[train]@dist[train]))
    prediction=slope*dist
    use2=ok&(z>900)
    anchors=[]
    for m,target,tol in SITES:
        estimate=float(np.interp(m,z,p))
        anchors.append(dict(depth_m=m,expected_ms=target,tolerance_ms=tol,
            median_ms=float(median(m)),monotone_ms=estimate,hit=abs(estimate-target)<=tol,
            slope_ms=float(np.hypot(m,28.8)*slope)))
    summary=dict(depth_m=z.tolist(),first_ms=[int(a)if np.isfinite(a)else None for a in raw],
        curve_ms=p.tolist(),anchors=anchors,unusable=int((~ok).sum()),n_train=int(train.sum()),
        speed_m_s=1000/slope,n_check=int(use2.sum()),
        test_time_mae_ms=float(np.mean(abs(prediction[use2]-p[use2]))),
        test_depth_mae_m=float(np.mean(abs(np.sqrt(np.maximum(0,(p[use2]/slope)**2-28.8**2))-z[use2]))),
        anchor_hit_count=sum(a["hit"] for a in anchors))
    return y,p,summary


def distance(z,p,t):
    vals,i,n=np.unique(p,return_index=True,return_counts=True)
    mid=(z[i]+z[i+n-1])/2
    estimate=float(np.interp(t/2,vals,mid)) if vals[0]<=t/2<=vals[-1] else None
    return dict(t_ms=t,depth_m=estimate,at_6000_m_s_m=3*t,
                inside=estimate is not None and 2200<=estimate<=2300,
                within_allowance=estimate is not None and 2160<=estimate<=2340)

def scan(data,shift,start,probe=None):
    grid=np.arange(start-7,858)
    idx=grid[None,:]-shift[:,None]
    assert idx.min()>=0 and idx.max()<data.shape[1]-1
    a=np.floor(idx).astype(int)
    d=idx-a
    interp=np.take_along_axis(data,a,axis=1)*(1-d)+np.take_along_axis(data,a+1,axis=1)*d
    rms=np.sqrt(np.mean(interp[:,7:-7]**2,axis=1))
    ok=rms>0
    if not np.any(ok):
        return dict(n=0)
    stack=(interp[ok]/rms[ok,None]).mean(axis=0)
    scores=np.convolve(stack**2,np.ones(15)/15,mode="valid")
    times=grid[7:-7]
    assert times[0]==start and times[-1]==850
    best=int(times[np.argmax(scores)])
    candidate=(times>=750)&(times<=800)
    j=np.flatnonzero(candidate)[np.argmax(scores[candidate])]
    peaks=signal.find_peaks(scores,distance=15)[0]
    peaks=sorted(peaks,key=lambda k:-scores[k])
    return dict(n=int(ok.sum()),top_ms=best,top_score=float(max(scores)),hit=750<=best<=800,
        ref_max_time_ms=int(times[j]),ref_max_score=float(scores[j]),ref_sample_rank=int(np.sum(scores>=scores[j])),
        ref_peak_rank=1+sum(int(scores[k]>scores[j])for k in peaks),
        relative=float(scores[j]/max(scores)),separated_peaks_ms=[int(times[k])for k in peaks[:12]],
        start_ms=start,at_held_score=None if probe is None or probe<start else float(scores[probe-start]),
        scores=scores.tolist())


def stage(z,y,v,p,z0,z1,t0,probe=None):
    use=(z>=z0)&(z<=z1)
    q=p[use]
    return dict(z_min=z0,z_max=z1,
        up=scan(y[use],q,t0,probe),wrong=scan(y[use],-q,t0,probe),
        flat=scan(y[use],q*0,t0,probe),processed=scan(v[use],q*0,t0,probe))


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("file",type=Path)
    cmd.add_argument("dest",type=Path)
    cmd.add_argument("--check",action="store_true")
    a=cmd.parse_args()
    firstfile=a.dest/"cosc1_first.json"
    secondfile=a.dest/"cosc1_check.json"
    z,x,v,logs=read(a.file)
    y,p,info=first(z,x)
    top=stage(z,y,v,p,200,900,400)
    tau=top["up"]["top_ms"]
    answer=dict(source=URL,sha256=ARCHIVE,plan=PLAN,thesis=PUBLICATION,core=CORE,archive=logs,
            first=info,upper=top,depth=distance(z,p,tau),band=FILTER,version=1)
    body=(json.dumps(answer,separators=(",",":"),allow_nan=False)+"\n").encode()
    if not a.check:
        firstfile.write_bytes(body)
        print(sha(body),info["anchors"],info["speed_m_s"],info["test_depth_mae_m"],answer["depth"])
    else:
        assert firstfile.read_bytes()==body
        print("checking frozen result",sha(body))
        lower=stage(z,y,v,p,950,1800,700,tau)
        allowed=700<=tau<=850
        guard=allowed and lower["up"]["at_held_score"]>max(lower[k]["at_held_score"] for k in ("wrong","flat"))
        repeat=abs(lower["up"]["top_ms"]-tau)<=15
        ready=dict(plan=PLAN,first_sha256=sha(body),held_ms=tau,deeper=lower,
            lower_depth=distance(z,p,lower["up"]["top_ms"]),in_search=allowed,beats_controls=guard,
            repeats=repeat,passes=top["up"]["hit"] and guard and repeat and answer["depth"]["within_allowance"])
        secondfile.write_text(json.dumps(ready,separators=(",",":"),allow_nan=False)+"\n")
        print("decision",allowed,guard,repeat,ready["passes"])
    for k,r in (lower if a.check else top).items():
        if isinstance(r,dict):
            print(k,r["n"],r.get("top_ms"),r.get("ref_sample_rank"),r.get("separated_peaks_ms",[])[:5])


if __name__=="__main__":
    main()

