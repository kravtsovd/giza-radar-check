"""Check original control values before carrying the rule into the test band."""
from response import *
import argparse

def transfer(V,base,t):
    # independent side estimates without assuming symmetric visibility of both signs.
    v=mask_band(V,t)
    v0=mask_band(base,t)
    modes={}
    for direction in (1,-1):
        phase=np.exp(-2j*np.pi*direction*3.3*t)
        ratio=phase.dot(v-v0)*np.exp(-1j*direction*PHASE)/(direction*100/(2*UM))
        modes[str(direction)]=dict(real=ratio.real,imag=ratio.imag,median_abs=np.median(abs(ratio)),
            mean_re=ratio.real.mean(),mean_im=ratio.imag.mean())
    return modes

def compare(work):
    ref=read(HERE/'input.json')
    parts={}
    tests={}
    for i,name in enumerate(NAMES):
        t,S,R=series(work,name)
        if i==0:
            det=Detector(t)
            m=wave(t,3.3,100)
        assert np.array_equal(det.t,t)
        parts[name]=direct(S,R,np.zeros((len(t),1)))
        v0=scale(parts[name])
        off=det.offband(v0)
        measured=[float(v['floor_um'][0]) for v in off.values()]
        assert np.max(abs(np.array(measured)-ref['previous_noise'][name]))<.25,(name,measured)
        control=tests[name]=dict(noise=measured,baseline=off)
        if name not in ['N2','N3']:continue
        add0=scale(direct(S,R,np.ones((len(t),1))))
        orig=ref['previous_3p3'][name]
        control['added_stationary']=det.offband(add0)
        for kind,d,sub,stationary in [('body',m-1,R,v0),('addition',m,R,add0),('common',m-1,S,v0)]:
            u=scale(direct(S,sub,d))
            metrics=det.offband(u)
            p=metrics['positive']['P'];q=metrics['positive']['M']
            count=[int(np.sum(p>orig['p_threshold'])),int(np.sum(q>orig['m_threshold']))]
            control[kind]=dict(data=metrics,passed=count,complex_response=transfer(u,stationary,t))
            print(name,kind,count,round(float(np.median(p)),4),round(float(np.median(q)),4),flush=True)
            if kind=='body':
                err=max(np.max(abs(p-orig['p_by_phase'])),np.max(abs(q-orig['m_by_phase'])))
                print('difference from original 100 micron rows',err,flush=True)
                assert err<.02 and count==[20,20]
                control['max_error']=float(err)
    combo=pooled(parts)
    base=det.metrics(combo,det.excess(scale(parts['N4'])),det.excess(scale(parts['N2'])))
    pooled_noise=[float(d['floor_um'][0]) for d in det.offband(combo).values()]
    assert max(abs(np.array(pooled_noise)-ref['previous_noise']['N all']))<.25
    print('primary',simple(base),flush=True)
    for key,value in dict(P=.735,M=1.38,P3=.678,M3=1.38,H1=.601,K1=2.097,H2=.638,K2=1.830).items():
        assert abs(float(base[key][0])-value)<.02
    assert abs(base['delta'][0]-2.687e-6)<5.e-8 and abs(base['limit'][0]-8.982e-6)<5.e-8
    assert not base['tests'].any()
    return simple(dict(inputs=sha(HERE/'input.json'),plan=sha(HERE/'calibration-plan.json'),tile=sha(work/'tile.json'),
                 code=sha(Path(__file__)),detector=sha(HERE/'response.py'),reference=tests,
                 zero=dict(primary=base,pooled_offband_noise=pooled_noise),accepted=True,
                 note="The controls evaluate processing of one acquired tile and a matched numerical body response. No independent geophone, motion or second scene is used."))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    save(args.out,compare(args.work))

