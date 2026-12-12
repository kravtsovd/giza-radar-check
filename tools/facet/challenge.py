"""Sensitivity on the actual test frequencies. See calibration-plan.json and issue 9."""
from __future__ import annotations
from response import *
from gram import load_products,numerator
import argparse,time

def tally(values):
    tests=values['tests']
    passed=values['all_four']
    p=values['P']>2.164
    m=values['M']>2.850
    assert np.array_equal(tests[0],p|m)
    assert np.array_equal(passed,tests.all(axis=0))
    flags=dict(P=p,M=m,first=tests[0],growth=tests[1],higher=tests[2],halves=tests[3],
               except_growth=tests[[0,2,3]].all(axis=0),complete=passed)
    return {k:np.sum(f.reshape(-1,len(PHASE)),axis=1) for k,f in flags.items()}

def block(t,products,det,selected,amp,scale_by,whole):
    # pool by final template energy. Reusing the baseline energy changes the four-part rule.
    inputs={}
    for k,ratio in zip(NAMES,scale_by):
        d=np.hstack([wave(t,h,amp*ratio) for h in selected])-1
        inputs[k]=numerator(products[k],d,whole)
    v=pooled(inputs)
    high=det.excess(scale(inputs['N4']))
    low=det.excess(scale(inputs['N2']))
    metrics=det.metrics(v,high,low)
    metrics.update(N4=high[0],N2=low[0])
    return metrics

def summarize(counts,f):
    d={}
    for label,x in counts.items():
        i=int(np.argmin(x))
        d[label]=dict(nfreq=len(x),success=int(np.sum(x>=19)),passes=int(x.sum()),worst=int(x[i]),best=int(x.max()),
                      first_worst_Hz=float(f[i]),frequency_counts=x.tolist())
    return d

def challenge(work):
    check=read(HERE/'validate.json')
    assert check['accepted'] and check['code']==sha(HERE/'validate.py') and check['tile']==sha(work/'tile.json')
    assert check['detector']==sha(HERE/'response.py')
    trial=read(HERE/'calibration-plan.json')
    assert check['plan']==sha(HERE/'calibration-plan.json')
    t,products=load_products(work)
    det=Detector(t)
    step=trial['inputs_peak_um']
    actual=det.f[det.w]
    f=np.sort(np.r_[actual,trial['extra_frequencies_hz']])
    assert len(f)==len(np.unique(f))==75 and len(PHASE)==20
    weights=np.array([read(work/'tile.json')['bands'][k]['watt'] for k in NAMES])
    weights/=sum(weights)
    ramp=np.arange(1,5)/4
    mean=ramp.dot(weights)
    cases=[('rigid_'+str(amp),amp,np.ones(4),False) for amp in step]
    cases.extend([('common_60',60,np.ones(4),True),('ramp_top_60',60,ramp,False),('ramp_mean_60',60,ramp/mean,False)])
    basis=dict(code=sha(Path(__file__)),plan=sha(HERE/'calibration-plan.json'),products=sha(work/'products.json'),detector=check['detector'],
            validate=sha(HERE/'validate.json'),input=check['inputs'],frequencies_Hz=f,extra=trial['extra_frequencies_hz'],phases=PHASE,
            strip_image_power_fractions=weights,names=NAMES,shape="Each full vector uses frequency in ascending order then phase. Four rows of tests give individual conditions. The 75 by 20 grid is deterministic. Nearby trials are dependent.",
            counts_definition="Number at or above 19 of 20 phases. Complete uses all four criteria in the same phase. The control rotations also change reflected clutter.",
            source=trial['sources'][1:],cases={})
    begin=time.monotonic()
    for tag,amp,factor,whole in cases:
        chunks=[]
        for j in range(0,len(f),5):
            chunks.append(block(t,products,det,f[j:j+5],amp,factor,whole))
        full={key:np.concatenate([d[key] for d in chunks],axis=-1) for key in chunks[0]}
        counts=tally(full)
        summary=summarize(counts,f)
        print(tag,round(time.monotonic()-begin,2),{k:[v['success'],v['passes'],v['worst']] for k,v in summary.items()},flush=True)
        basis['cases'][tag]=dict(applied_peak_um=amp*factor,whole_echo=whole,decisions=summary,detail=full)
    return simple(basis)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    save(args.out,challenge(args.work))

