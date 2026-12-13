"""Exploratory spectra and phase patterns, issue 20. These cannot change the primary outcome.
https://github.com/kravtsovd/giza-radar-check/issues/20#issuecomment-7666603524
"""
from bridge_tandem_scores import (Path,np,dump,sha,read,argparse,PAIRS,SINGLES,timing,RULE,inputs,
                                    STATIONS,SITES,ORDER,get)
from bridge_ground_modes import HZ,shapes
from bridge_modes import phasors,signed
from bridge_primary import harmonic

FREQ=np.arange(250,3101,5)*.001
PRIOR=shapes(STATIONS,SITES)


def ranks(x):
    assert x.shape==(65,)
    return dict(value=float(x[0]),wins=[int(np.sum(u<x[0])) for u in np.split(x[1:],2)],
                median=[float(np.median(q)) for q in np.split(x[1:],2)])


def diagnostics(y,t):
    # at four increments a frequency scan overfits. Keep the raw median traces for that pair.
    y=y-np.mean(y,axis=-1,keepdims=True)
    traces=np.median(y,axis=(0,1))
    rms=np.median(np.mean(y*y,axis=-1)**.5,axis=(0,1))
    out=dict(times=t,velocity=traces[0],control_velocity=[np.median(z,axis=0) for z in np.split(traces[1:],2)],
             median_rms_mm_s=ranks(rms),n=len(t),span_s=float(np.ptp(t)),usable=bool(len(t)>=12))
    if not out['usable']:
        out['reason']='Only four velocities. Time-domain comparison only.'
        return out
    x=y.reshape(-1,65,len(t))
    spec=np.array([np.median(harmonic(x,t,q),axis=0) for q in np.split(FREQ[:-1],19)])
    full=np.column_stack([*spec,np.median(harmonic(x,t,FREQ[-1:]),axis=0)])
    assert full.shape==(65,len(FREQ)) and full.min()>-1.e-8 and full.max()<1.000001
    which=int(full[0].argmax())
    peak=dict(hz=FREQ[which],relative=ranks(np.max(full,axis=1)),same_bin=ranks(full[:,which]))
    mid=[np.median(q,axis=0) for q in np.split(full[1:],2)]
    tests=np.r_[HZ,1.771]
    vals=np.median(harmonic(x,t,tests),axis=0)
    co=phasors(y,t,HZ)
    strength=np.array([signed(co,p) for p in PRIOR])
    mark=np.array([signed(co[ORDER],p[ORDER]) for p in PRIOR])
    assert strength.shape==(9,65,9)
    modes=[]
    for i,f in enumerate(HZ):
        u=strength[:,0,i]
        modes.append(dict(Hz=f,cycles=float(f*np.ptp(t)),power=ranks(vals[:,i]),match=ranks(strength[i,:,i]),
                stations_only=ranks(mark[i,:,i]),leading_mode=1+int(np.argmax(u)),shape_scores=u,
                leading=bool(np.argmax(u)==i)))
    out.update(curve=full[0],control_curves=mid,peak=peak,ground_modes=modes,point_1771=ranks(vals[:,-1]))
    return out


def run(d):
    inputs(d)
    clocks=timing(d)
    out={}
    for k in PAIRS+SINGLES:
        c=clocks[k]
        for s in ([k] if k in SINGLES else [k+'U07',k+'U08']):
            r=get(d,s,c)
            for mode in sorted(r):
                a=np.array(c[mode])
                t=(a[:-1]+a[1:])/2
                z=diagnostics(r[mode]['phase'],t)
                out[s+'_'+mode]=z
                if z['usable']:
                    p=z['peak']
                    best=[j+1 for j,x in enumerate(z['ground_modes']) if x['leading']]
                    high=[j+1 for j,x in enumerate(z['ground_modes']) if min(x['match']['wins'])>=31]
                    print(s,mode,len(t),p['hz'],round(p['relative']['value'],6),p['relative']['wins'],best,high,flush=True)
            del r
    dump(d/'bridge_tandem_modes.json',dict(plan=sha(RULE.read_bytes()),freq=FREQ,mode_Hz=HZ,
          templates=PRIOR[:,ORDER],x_m=STATIONS,sets=out,
          notes='Ground modes 2-9 use diagram estimates. Mode one is a lateral half sine proxy. Positive real scales per site are discarded for the phase match. Controls are translation then brightness. A low number of cycles limits frequency separation. U08 has two overlapping schedules.'))
    print('receipt',sha((d/'bridge_tandem_modes.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    run(p.parse_args().folder)

