"""Reconcile pulse and image clocks and audit high-frequency ambiguities using time stamps, not signal values."""
from pathlib import Path
from argparse import ArgumentParser
import json
import math
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from fetch import read, digest, SOURCES, ROOT


def vectors(name,folder):
    item=read(name,folder/name,None)
    if item!=json.loads((ROOT/'pulses.json').read_bytes())[name]:
        raise ValueError('Input index differs from pulses.json')
    layout=item['layout']
    storage=np.memmap(folder/name/'pvp.bin',dtype='u1',mode='r')
    def field(k,fmt='F8'):
        info=layout['measurements'][k]
        if info['fmt']!=fmt:raise ValueError(info)
        shape=(layout['count'],)
        steps=(layout['stride'],)
        if fmt.startswith('X='):
            shape+=(3,)
            steps+=(8,)
        return np.ndarray(shape,'>i8' if fmt=='I8' else '>f8',storage,info['offset'],strides=steps)
    flag=field('SIGNAL','I8')
    assert set(np.unique(flag))<={0,1}
    ix=np.flatnonzero(flag==1)
    tx,rx=(field(k)[ix] for k in ('TxTime','RcvTime'))
    assert np.all(np.diff(tx)>0) and np.all(np.diff(rx)>0) and np.all(rx>tx)
    return item,ix,tx,rx,field


def delay(x,y):
    return float((np.datetime64(x.rstrip('Z'),'ns')-np.datetime64(y.rstrip('Z'),'ns'))/np.timedelta64(1,'s'))


def report(x):
    return dict(zip(['min','median','max'],np.quantile(x,[0,.5,1]).tolist()))


def tie(item,root,day,ix,tx,rx,field):
    # choose UTC from the pulse schedule before using any orbit comparison.
    f=SOURCES['metadata'][day]
    raw=(root/f['relative_path']).read_bytes()
    if digest(raw)!=f['sha256']:raise ValueError('SLC metadata differs')
    c=json.loads(raw)['collect']
    t0=c['start_timestamp']
    end=c['stop_timestamp']
    v=c['state']['state_vectors']
    tv=c['radar']['time_varying_parameters']
    first=min((q['start_timestamps'][0],.5*q['pulse_duration']) for q in tv)
    dt=delay(first[0],t0)+first[1]
    claim=delay(item['layout']['time_origin'],t0)
    h=CubicHermiteSpline([delay(j['time'],t0) for j in v],[j['position'] for j in v],[j['velocity'] for j in v])
    # Never extrapolate past the last velocity knot to assess an offset.
    def compare(p,t,d):
        mask=(t+d>=h.x[0])&(t+d<=h.x[-1])
        assert mask.any()
        return dict(n=int(mask.sum()),error_m=report(np.linalg.norm(p[mask]-h(t[mask]+d),axis=1)))
    def test(k,t):
        coords=field(k+'Pos','X=F8;Y=F8;Z=F8;')[ix]
        out={j:compare(coords,t,d) for j,d in zip(['from_xml','from_image','from_pulse_center'],[claim,0.,dt])}
        velocity=h(t+dt,1)
        variance=(velocity*velocity).sum(axis=1)
        out['pulse_center_remaining_along_ns']=report(1e9*((coords-h(t+dt))*velocity).sum(axis=1)/variance)
        return out
    prfs=np.unique([q['prf'] for q in tv])
    observed=np.diff(ix)/np.diff(tx)
    u=np.searchsorted(prfs,observed)
    dev=np.minimum(abs(prfs[np.maximum(u-1,0)]-observed),abs(prfs[np.minimum(u,len(prfs)-1)]-observed))
    return dict(metadata=f,collection_start=t0,stop=end,tx_reference=item['layout']['time_origin'],
                s_image_to_xml=claim,first_scheduled_pulse=first[0],half_duration_s=first[1],
                s_image_to_pulse_center=dt,Tx=test('Tx',tx),Rcv=test('Rcv',rx),
                slc_listed_prf_count=len(prfs),slc_prf_range_hz=report(prfs),
                distance_to_nearest_listed_prf_hz=report(dev))


def coherence(t,f):
    return float(abs(np.exp(2j*np.pi*f*t).mean()))


def aliases(t,base,n,width):
    # a fine frequency grid without time rounding. Bound and cross-check gridding error at the winning frequency.
    carrier=n*base
    rate=1000.
    order=11
    assert width<=260
    a=t-t[0]
    size=int(2**np.ceil(np.log2((a[-1]*rate+1)*8)))
    bins=np.rint(a*rate).astype(np.int64)
    residual=a-bins/rate
    steps=int(width*size/rate)
    indexes=np.arange(-steps,steps+1)
    nu=indexes*(rate/size)
    weights=np.exp(-2j*np.pi*carrier*a)
    s=np.zeros(len(nu),complex)
    for k in range(order+1):
        packed=np.bincount(bins,weights.real)+1j*np.bincount(bins,weights.imag)
        s+=np.fft.fft(packed,n=size)[indexes]*(-2j*np.pi*nu)**k
        weights*=residual/(k+1)
    mag=abs(s)/len(t)
    j=np.argmax(mag)
    guess=carrier+nu[j]
    check=coherence(a,guess)
    err=abs(check-mag[j])
    assert err<1e-7
    # Exact evaluation at a quadratic interpolation inside the winning bin, when better.
    trial=guess
    if 0<j<len(mag)-1:
        l,c,r=mag[j-1:j+2]
        trial=guess+(rate/size)*.5*(l-r)/(l-2*c+r)
    best=max((check,guess),(coherence(a,trial),trial))
    return dict(harmonic=n,central_hz=carrier,half_width_hz=width,grid_hz=rate/size,grid_points=len(nu),
                grid_coherence=check,grid_error=float(err),taylor_bound=(np.pi*width/rate)**(order+1)/math.factorial(order+1),
                representative_separation_hz=float(best[1]),coherence=best[0],unexplained_power_fraction=1-best[0]**2)


def local(t,ix,intervals,harmonic):
    c=[]
    for a,b in intervals:
        if b-a<20:continue
        r=(ix[b]-ix[a])/(t[b]-t[a])
        c.append(coherence(t[a:b+1]-t[a],harmonic*r))
    return report(c)


def measure(name,folder,root):
    item,ix,tx,rx,field=vectors(name,folder)
    tm=(tx+rx)*.5
    pr=np.diff(ix)/np.diff(tx)
    cap=name.startswith('capella')
    if cap:
        edges=np.r_[0,np.where(abs(np.diff(pr))>.2)[0]+1,len(pr)]
        day='20240916' if 'sep' in name else '20241004'
        check=tie(item,root,day,ix,tx,rx,field)
    else:
        edges=np.r_[np.arange(0,len(pr),min(len(pr)//4+1,1000)),len(pr)]
        check=None
    intervals=list(zip(edges[:-1],edges[1:]))
    segments=[dict(first=int(ix[a]),last=int(ix[b]),dt=float(tx[b]-tx[a]),pulses=int(b-a+1),
                   mean_tx_hz=float((ix[b]-ix[a])/(tx[b]-tx[a]))) for a,b in intervals]
    span=tx[-1]-tx[0]
    hz=(ix[-1]-ix[0])/span
    tones=[]
    for f in [10000.,11000.,12500.,22000.,25000.]:
        n=int(round(f/hz))
        tones.append(dict(tone_hz=f,nearest_harmonic=n,constant_rate_alias_hz=float(f-n*hz),
                          same_harmonic_local_alias_hz=report([f-n*k['mean_tx_hz'] for k in segments])))
    a=[]
    for n in sorted(set(k['nearest_harmonic'] for k in tones)):
        row=aliases(tm,hz,n,240 if cap else 30)
        row['local_tx_coherence']=local(tx,ix,intervals,n)
        row['local_midpoint_coherence']=local(tm,ix,intervals,n)
        row['tx_at_midpoint_winner']=coherence(tx,row['representative_separation_hz'])
        row['uniform_at_integer_multiple']=coherence(ix/hz,hz*n)
        row['true_midpoint_at_integer_multiple']=coherence(tm,hz*n)
        a.append(row)
    return dict(url=item['url'],count=item['layout']['count'],valid=len(ix),start=int(ix[0]),end=int(ix[-1]),
                duration_s=float(span),average_hz=float(hz),effective_interval_rate_hz=report(pr),
                block_definition='TX rate changes above 0.2 Hz' if cap else 'consecutive 1000 intervals plus remainder',
                block_count=len(segments),blocks=segments,clock_tie=check,tones=tones,ambiguity=a)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True,help='directory with original SLC metadata named in sources.json')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    report_data=dict(schema=1,source='fetch.py + sources.json + pulses.json',
        question='Can an ideal stable tone and its lower alias give identical complex samples at these pulse times?',
        statistic='Absolute normalized inner product for frequency separation d, abs(mean(exp(2 pi i d t))). 1 means identical up to complex scaling.',
        conventions='Only SIGNAL=1. Bounce time near the reference location estimated as half the sum of TxTime and RcvTime. TX reported separately. Signed local aliases use one fixed integer per candidate. A sign change is allowed.',
        scope='Tests the clock only. No echo samples, transfer function, signal power, projected vibration or depth estimated. One ideal scatterer with known phase history. Full-aperture peak search is local to each rounded harmonic. It does not exclude other frequencies, time-varying tones or a continuum of aliases.',
        timing_note='Compare positions without fitting an offset. The pulse-center hypothesis uses the earliest nominal PRF schedule time plus half the listed pulse duration. Orbit checks only within the recorded state vectors. No inference about how the vendor processor used UTC.',
        inputs={})
    for key in SOURCES['pulse']:
        v=measure(key,args.work,args.root)
        print(key,v['valid'],v['block_count'],[round(u['coherence'],5) for u in v['ambiguity']],flush=True)
        report_data['inputs'][key]=v
    args.out.write_text(json.dumps(report_data,indent=2,allow_nan=False)+'\n')

