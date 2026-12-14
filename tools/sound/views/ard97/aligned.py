"""Source and corrected interval in phase.py and seek.py. Analyze the Bayern 2 broadcast cue only. It is not instrument telemetry."""
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

HERE = Path(__file__).resolve().parent
RADIO_FILE = HERE.parent / 'ard96' / 'bayern2-2026-12-09.mp4'
START_S = 1249.5
DURATION_S = 15.0
RATE_HZ = 8000

raw = subprocess.check_output(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1','-i',str(RADIO_FILE),'-ss',str(START_S),'-t',str(DURATION_S),'-ac','1','-ar',str(RATE_HZ),'-f','f32le','-'])
audio = np.frombuffer(raw,dtype='<f4')
freq,time,spec=stft(audio,fs=RATE_HZ,nperseg=2048,noverlap=1792)
mag=np.abs(spec)
plot_limit = freq <= 900
relative_db = 20 * np.log10(np.clip(mag/np.max(mag),1e-7,1.0))
fig,axis=plt.subplots(figsize=(10.4,4.0),layout='constrained')
axis.pcolormesh(time+START_S,freq[plot_limit],relative_db[plot_limit],shading='auto',cmap='inferno',vmin=-52,vmax=0)
axis.set(xlim=(START_S, START_S+DURATION_S),xlabel='Time in the local radio episode (s)',ylabel='Frequency in the radio mix (Hz)',title='Broadcast audio around the ElViS demonstration')


def fit_harmonic(order):
    points = []
    for index, absolute_time in enumerate(time + START_S):
        if not 1253.6 < absolute_time < 1262.9:
            continue
        approximate_hz = order * (20 + 22 * (absolute_time - 1253.0))
        bins = np.flatnonzero(np.abs(freq - approximate_hz) < 9 + 3 * order)
        best = bins[np.argmax(mag[bins,index])]
        left, peak, right = np.log(np.maximum(mag[best - 1:best + 2, index], 1e-9))
        curvature = left - 2 * peak + right
        shift = np.clip(0.5 * (left - right) / curvature, -0.5, 0.5) if curvature < 0 else 0
        measured_hz = (freq[best] + shift * (freq[1] - freq[0])) / order
        points.append((absolute_time - 1253.0, measured_hz))
    x, y = np.array(points).T
    line = np.polyfit(x,y,1)
    residual = np.abs(y - np.polyval(line,x))
    kept = residual < max(1.5,4*np.median(residual))
    line = np.polyfit(x[kept],y[kept],1)
    return {'harmonic':order, 'slope_hz_per_s':float(line[0]), 'intercept_hz_at_1253':float(line[1]), 'points_retained':int(np.sum(kept)), 'median_absolute_residual_hz':float(np.median(np.abs(y[kept] - np.polyval(line,x[kept])))), 'estimated_hz_at_1253_25':float(np.polyval(line,0.25)), 'estimated_hz_at_1263_00':float(np.polyval(line,10.0))}


fits = [fit_harmonic(order) for order in (1,2,3)]
axis.plot([1253.25,1263.00],[fits[0]['estimated_hz_at_1253_25'],fits[0]['estimated_hz_at_1263_00']],color='cyan',linewidth=0.7,linestyle='--',label='Fundamental ridge fit')
axis.legend(loc='upper left',fontsize=8)
fig.savefig(HERE/'aligned-cue-spectrum.png',dpi=120)
(HERE/'aligned-cue-fit.json').write_text(json.dumps({'start_s':START_S,'duration_s':DURATION_S,'frequency_bin_hz':RATE_HZ/2048,'fit_window_s':[1253.6,1262.9],'fits':fits,'limit':'The sound aired as an ElViS example. This fit applies to the edited broadcast cue. It is not an exported source pilot, force signal or geophone trace.'},indent=2)+'\n')

