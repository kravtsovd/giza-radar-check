"""Read-only replay of noise-results.json. See noise-plan.json and input.json."""
from noise import *
from response import NAMES, series
import tempfile
def audit(work,out):
    # check the source of the time axis independently of the products, then revisit the closest miss without them.
    tile=read(work/'tile.json')
    digits={k:sha(work/(k+'.npz')) for k in NAMES}
    assert all(digits[k]==tile['bands'][k]['history_sha256']for k in NAMES)
    back=HERE/'noise-results.json'
    db=read(back)
    t,products=load_products(work)
    det=Detector(t)
    osc=Oscillators(t,det)
    p=argparse.Namespace(work=work,control=HERE/'noise-control.json')
    replay=exercise(p,t,products,det,osc)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'replay.json'
        save(path,simple(replay))
        identical=sha(path)==sha(back)
    assert identical
    cases=[]
    for v in db['replication']:
        for item in v['first_rule_misses']:
            stream=np.random.default_rng(v['seed'])
            i=item['i']
            for _ in range(i//100+1):
                waveforms=osc.gen(2.3,v['q'],stream,100)
            move=phase(waveforms[:,[i%100]],150.)
            parts={}
            for k in NAMES:
                time,s,r=series(work,k)
                assert np.array_equal(time,t)
                parts[k]=direct(s,r,move)
                del s,r
            V=pooled(parts).ravel()
            # Explicit Blackman-windowed sums in the positive projection. Check the cut in the absence of pooled product roundoff.
            tone=np.array([abs(np.sum(V*np.blackman(len(t))*np.exp(-2j*np.pi*f*t)))**2 for f in det.f])
            power=tone[det.w]/tone[det.ctrl].mean()
            P=power.mean()
            M=np.sqrt(power.max())
            assert P<=2.164 and M<=2.85 and abs(P-item['P'])<1e-7 and abs(M-item['M'])<1e-7
            cases.append(dict(seed=v['seed'],index=i,maximum_um=150*np.max(abs(waveforms[:,i%100]))/np.sqrt(2),P=P,M=M))
    save(out,simple(dict(inputs=digits,matching_time_axes=True,result=sha(back),same_bytes=identical,program=sha(Path(__file__)),direct_misses=cases)))
    print(sha(out),cases)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.work,a.out)

