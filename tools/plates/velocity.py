"""Conditional scale examples, including a read of the measured one-way pulse.

Sources and predeclared digitization choices are in velocity_plan.json.
No timing in this file is a measured two-way echo from a deep cavity.
"""
from pathlib import Path
import argparse
import hashlib
import json
from PIL import Image
import numpy as np
from scipy.signal import detrend, find_peaks

ROOT=Path(__file__).parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibration(a,plan):
    # ticks at y 313..320 are below the dark scope and above their printed numbers.
    loc=[]
    for approx in plan['tick_centers_approx_px']:
        x=np.arange(approx-4,approx+5)
        weights=np.maximum(0.,190.-a[313:320,x]).sum(axis=0)
        assert weights.sum()>0
        loc.append(float(np.average(x,weights=weights)))
    m,c=np.polyfit(plan['ticks_ms'],loc,1)
    predicted=m*np.array(plan['ticks_ms'])+c
    assert max(abs(predicted-loc))<1.
    labels=[float(m*t+c) for t in plan['t_ms']]
    return dict(ticks=loc,pixels_per_ms=float(m),x_at_zero=float(c),
                errors_px=(np.array(loc)-predicted).tolist(),label_positions_px=labels)


def period(a,threshold,m):
    x=np.arange(225,366)
    y=np.arange(35,299)
    weights=np.maximum(0.,a[y[:,None],x]-threshold)
    ok=weights.sum(axis=0)>0
    z=np.array([np.average(y,weights=w) for w in weights[:,ok].T])
    amplitude=-detrend(np.interp(x,x[ok],z))
    high=find_peaks(amplitude,distance=10,prominence=10)[0]
    low=find_peaks(-amplitude,distance=10,prominence=10)[0]
    dt=np.r_[np.diff(high),np.diff(low)]/m
    spectrum=abs(np.fft.rfft(amplitude*np.hanning(len(amplitude)),n=4096))
    freq=np.fft.rfftfreq(4096,1.e-3/m)
    return dict(threshold=threshold,used_columns=int(sum(ok)),range_columns=len(x),
                peak_x=x[high].tolist(),trough_x=x[low].tolist(),periods_ms=dt.tolist(),
                mean_cycle_ms=float(dt.mean()),reciprocal_mean_hz=float(1000/dt.mean()),
                peak_hz=float(freq[spectrum.argmax()]),nominal_bin_hz=float(m*1.e3/len(x)))


def run(args):
    digest,name=(ROOT/'velocity_plan.sha256').read_text().split()
    assert sha(ROOT/name)==digest
    p=json.loads((ROOT/name).read_text())
    s,b=p['sri'],p['specimens']
    assert sha(args.trace)==s['sha256'] and sha(args.laboratory)==b['sha256']
    image=np.asarray(Image.open(args.trace).convert('L'),dtype=float)
    assert image.shape==(402,415)
    scale=calibration(image,s)
    waves=[period(image,t,scale['pixels_per_ms']) for t in [110,140,170]]
    v=s['path_m']*1.e3/np.array(s['t_ms'])
    assert (abs(v-np.array(s['reported_m_s']))<1).all()
    r=np.array(b['vp_km_s'])*1.e3
    wavelength=r/b['transducer_khz']
    scenario=[]
    for speed in [2020,3000,3124,6000]:
        item=dict(speed_m_s=speed,two_way_s_at_648_m=1296/speed,at_fixed_phase_and_frequency_m=648*speed/6000,
                  wavelengths_m={str(f):speed/f for f in (12500,25000)})
        scenario.append(item)
    out=dict(protocol=digest,checker=sha(Path(__file__)),calibration=scale,trace_readouts=waves,
             pulse_label_speeds_m_s=v.tolist(),specimen_speeds_m_s=r.tolist(),specimen_wavelength_mm=wavelength.tolist(),
             height_to_wavelength=(np.asarray(b['height_mm'])/wavelength).tolist(),conditional_predictions=scenario,
             constraints=['The visible oscillation is a short ringing train. Its period need not equal the drive period or an ambient resonance.',
                          'The operator labels pick P and S arrivals. No independent event picks are made here.',
                          'The specimen heights are a length scale only. The experiment does not specify the probe orientation for each specimen.',
                          'A numerical wavelength is a conditional ratio, not evidence that those frequencies propagated to the surface.',
                          'The conditional equivalence requires an unchanged phase, one constant speed, an unchanged mode and an unchanged frequency.'])
    args.out.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print('scale',scale)
    print('late trace',[(a['threshold'],a['used_columns'],a['peak_hz'],a['reciprocal_mean_hz']) for a in waves])
    print('labels',v,'sample height/wavelength',out['height_to_wavelength'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--trace',type=Path,required=True)
    ap.add_argument('--laboratory',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())

