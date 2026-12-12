"""Exploratory checks only. Score locked before comparing peaks or allowing any phase changes."""
# a spectrum can agree in frequency even when the tracked velocity and sign are wrong.
from spot import Path, np, config, read, dump, sha, digitize, argparse
from scipy.signal import lombscargle
from itertools import product

def peak(t,v,f):
    p=lombscargle(t, v-np.mean(v), f*2*np.pi, normalize=True)
    j=p.argmax()
    return dict(hz=f[j], power_fraction=p[j])

def explore(d,pdf):
    plan,settings,_=config(d)
    tr=read(d/'spot_selection.json')
    te=read(d/'spot_transfer.json')
    assert te['training_sha256']==sha((d/'spot_selection.json').read_bytes())
    assert te['selected']==tr['selected']
    checks={}
    for i,q in settings.items():
        e=(tr if i in plan['training'] else te)['tests'][str(i)]
        t,v=digitize(pdf,q)
        y=np.array(e['predicted'])
        assert abs(np.corrcoef(y,v)[0,1]-e['r'])<1e-9
        f=np.arange(10,int(.5/np.diff(t).mean()*100)+1)/100
        observed=peak(t,v,f)
        model=peak(t,y,f)
        sh=sorted([(float(np.corrcoef(v[max(0,h):len(v)+min(0,h)],r[max(0,-h):len(r)-max(0,h)])[0,1]),h,reverse)
                   for h,reverse in product(range(-3,4),(False,True)) for r in [y[::-1] if reverse else y]],
                  key=lambda row:abs(row[0]),reverse=True)
        checks[i]=dict(markers=len(y),frequency_max_hz=f[-1],paper=observed,replay=model,
                       gap_hz=abs(observed['hz']-model['hz']),r=e['r'],rmse_ratio=e['error'],
                       rms_ratio=e['rms_ratio'],best_free_r_lag_steps_reversed=sh[0])
        print(i,observed['hz'],model['hz'],round(e['r'],4),sh[0])
    return dict(scope="After scoring. Unweighted Lomb-Scargle on the red points and the fixed predictions, 0.10 Hz to the marker Nyquist rate by 0.01 Hz. The step is grid spacing. It is finer than the data resolution. The extra timing and sign search is exploratory.",training=tr['judgment'],transfer=te['judgment'],tests=checks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--pdf',type=Path,required=True)
    a=p.parse_args()
    dump(a.folder/'marker_peaks.json',explore(a.folder,a.pdf))

