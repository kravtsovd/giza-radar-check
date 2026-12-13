"""Matched shape search in raw Italian station records. See issue 15.

Reproduce this only after vesuvius_records.py verifies the six channels.
Unknown processing or timing can destroy a match even when the source is correct.
We test plotted shapes and never infer physical displacement from the image.
"""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json
import numpy as np
from scipy.ndimage import maximum_filter1d

import vesuvius_error as chart
import vesuvius_records as src

D=Path(__file__).resolve().parent
OUT=D/'vesuvius_search.json'
N=src.N-99
F=src.HZ
CHUNK=450000
T0=datetime(2022,1,17,tzinfo=timezone.utc)


def stamp(j):
    return (T0+timedelta(seconds=float(j)/F)).isoformat(timespec='milliseconds')


def trace(raw,key,level=32):
    q=chart.profile(raw,key,'blue',level)
    report=chart.summary(q)
    select=q['has']
    offset=0 if key=='21a' else 3
    t=np.arange(offset,100)/F
    values=np.interp(t,q['t'][select],q['x'][select])
    report.update(offset=offset,values=values.round(7).tolist(),samples=len(t),
                  left_edge_clamp=int((t<q['t'][select].min()).sum()),right_edge_clamp=int((t>q['t'][select].max()).sum()))
    return offset,values,report


def corr(signal,shape):
    # correlations use full, locally centered windows. Avoid a day-sized cumulative sum of squares.
    x=np.array(signal,dtype=float)
    y=shape-shape.mean()
    m=len(shape)
    numerator=np.correlate(x,y,mode='valid')
    sums=np.r_[0.,np.cumsum(x)]
    energy=np.r_[0.,np.cumsum(x*x)]
    denom=np.linalg.norm(y)*np.sqrt(np.maximum(0.,energy[m:]-energy[:-m]-(sums[m:]-sums[:-m])**2/m))
    return np.divide(numerator,denom,where=denom>1.e-8,out=np.zeros_like(numerator))


def single(y,target,offset,tag):
    assert y.shape==(src.N,) and len(target)+offset==100
    best=(-1,None)
    out=np.empty(N,np.float32)
    err=0.
    check=0.
    for i in range(0,N,CHUNK):
        j=min(N,i+CHUNK)
        clip=y[i+offset:j+99]
        scores=corr(clip,target)
        assert len(scores)==j-i
        k=int(np.argmax(abs(scores)))
        for l in {0,k,(j-i)//2,j-i-1}:
            z=clip[l:l+len(target)]
            expected=np.corrcoef(z,target)[0,1] if np.ptp(z) else 0.
            err=max(err,abs(expected-scores[l]))
        assert err<1.e-6 and np.isfinite(scores).all() and np.max(abs(scores))<=1+1.e-6
        if i==0:
            # Exact time check with a real, unmodified record segment from this channel.
            sub=y[offset:offset+5000]
            probe=corr(sub,sub[1099:1099+len(target)].astype(float))
            assert probe.argmax()==1099 and abs(probe[1099]-1.)<1.e-7
            check=float(probe[1099])
        if abs(scores[k])>best[0]:
            best=(float(abs(scores[k])),dict(name=tag,utc=stamp(i+k),correlation=float(scores[k])))
        out[i:j]=scores
    return out,dict(**best[1],probe_r=check,max_check_error=float(err),n_ge_08=int((abs(out)>=.8).sum()))


def combine(y,shape,offset,tag,record,which,k):
    v,info=single(y,shape,offset,tag)
    for i in range(0,N,CHUNK):
        j=min(N,i+CHUNK)
        take=abs(v[i:j])>abs(record[i:j])
        record[i:j][take]=v[i:j][take]
        which[i:j][take]=k
    return info


def joint(a,b,aa,bb,lo=0,hi=N,shift=0,allow=100):
    lo=max(lo,-shift)
    hi=min(hi,N-shift)
    assert lo<hi
    best=(-1,None)
    matches=0
    for i in range(lo,hi,CHUNK):
        j=min(hi,i+CHUNK)
        l=max(0,i+shift-allow)
        h=min(N,j+shift+allow)
        upper=maximum_filter1d(abs(b[l:h]),2*allow+1,mode='constant',cval=0)
        alignment=i+shift-l
        joint_r=np.minimum(abs(a[i:j]),upper[alignment:alignment+j-i])
        k=int(np.argmax(joint_r))
        matches+=int((joint_r>=.8).sum())
        if best[0]<joint_r[k]:
            m=i+k
            r=max(0,m+shift-allow)
            s=min(N,m+shift+allow+1)
            z=r+int(np.argmax(abs(b[r:s])))
            assert min(abs(a[m]),abs(b[z]))==joint_r[k]
            best=(joint_r[k],dict(utc_first=stamp(m),utc_second=stamp(z),lag_s=(z-m)/F,
                         station_a=src.CHANNELS[aa[m]],station_b=src.CHANNELS[bb[z]],r_a=float(a[m]),r_b=float(b[z]),
                         smaller=float(joint_r[k])))
    return dict(start=stamp(lo),last=stamp(hi-1),n_first=hi-lo,n_both_ge_08=matches,
                best=best[1],shift=shift/F,tolerance_s=allow/F)


def run(folder):
    raw=chart.read()
    inventory=json.loads(src.OUT.read_text())
    passes=json.loads((D/'vesuvius_orbit.json').read_text())
    targets=[trace(raw,t) for t in ('21a','23')]
    a,b=[np.zeros(N,np.float32) for _ in range(2)]
    aa,bb=[np.zeros(N,np.uint8) for _ in range(2)]
    rec=[]
    for i,ch in enumerate(src.CHANNELS):
        y,q=src.read(folder/f'check{20+i}.mseed',ch)
        assert q['counts_sha256']==inventory['records'][i]['counts_sha256']
        u,target,_=targets[i//3]
        picked,which=(a,aa) if i<3 else (b,bb)
        h=combine(y,target,u,ch,picked,which,i)
        rec.append(h)
        print(ch,round(h['correlation'],5),h['utc'],flush=True)
        del y
    windows=[]
    for v in passes['events']:
        j=round(v['nominal']['seconds']*F)
        g=joint(a,b,aa,bb,j-90*F,j+90*F+1)
        windows.append(dict(pass_center=v['nominal']['utc'],**g))
    together=joint(a,b,aa,bb)
    same=joint(a,b,aa,bb,allow=0)
    alt=joint(a,b,aa,bb,shift=6000)
    usable=all(t[-1]['usable'] for t in targets)
    return dict(plan=raw['plan'],provider=inventory['provider'],data_source=src.OFFICIAL,
              inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (src.OUT,chart.IN,D/'vesuvius_orbit.json')},
              targets={'21a':targets[0][-1],'23':targets[1][-1]},channel_peaks=rec,
              whole_day=together,same_start=same,shifted_60s=alt,closest=windows,usable=usable,
              threshold_met_near_any=bool(usable and any(t['n_both_ge_08']>0 for t in windows)),
              explanation=['Pearson correlation with the digitized blue trace on every complete one-second grid starting at a centisecond, each station in its own window.',
                 'For Figure 23 start sampling at 0.03 s within that second. Linear interpolation uses occupied columns only.',
                 'Take the best absolute match among the three channels. Use the smaller of the two station maxima. A one second alignment allowance applies to the second station.',
                 'The shifted diagnostic looks 60 seconds later with the same tolerance. Scores are not statistical significance levels.',
                 'Closest covers 90 seconds each side of the estimated pass time. Time agreement cannot correct an incompatible look direction.',
                 'The search is on stored station counts without response correction, filtering or time stretching. A failed search leaves provenance open.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    res=run(a.folder)
    if a.check:assert json.loads(OUT.read_text())==res
    else:
        with OUT.open('x') as f:f.write(json.dumps(res,separators=(',',':'),allow_nan=False)+'\n')
    print([res[k]['best']['smaller'] for k in ('whole_day','same_start','shifted_60s')])
    print(res['threshold_met_near_any'],hashlib.sha256(OUT.read_bytes()).hexdigest())
