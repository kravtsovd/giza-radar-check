#!/usr/bin/env python3
"""Digitize published Collins/Hale acoustic curves; pixels give plotting precision only."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

# selected pixels refer to the original article images, not a browser rendering.

PLOTS={
    "chamber_quiet":{
        "file":"collins-spectra.jpg",
        "url":"https://www.ancient-origins.net/sites/default/files/Plotted-frequency-spectra-.jpg",
        "article":"https://www.ancient-origins.net/artifacts-other-artifacts/great-pyramid-0012166",
        "fig":"3 top left",
        "x_ticks":[[0,39.],[50,161.],[100,283.],[150,405.],[200,526.]],
        "y_ticks":[[-60,31.5],[-70,90.5],[-80,149.8],[-90,209.2],[-100,267.9]],
        "crop":[40,44,526,269],
        "notes":"Selected Kings Chamber v2 trace from five quiet recordings. Axis says Amplitude dB; reference and mic calibration are unspecified."
    },
    "coffer_toning":{
        "file":"collins-toning.jpg",
        "url":"https://www.ancient-origins.net/sites/default/files/The-range-of-frequencies-.jpg",
        "article":"https://www.ancient-origins.net/artifacts-other-artifacts/great-pyramid-0012179",
        "fig":"1",
        "x_ticks":[[0,61.],[50,243.],[100,425.],[150,607.],[200,790.]],
        "y_ticks":[[0,38.5],[-20,100.7],[-40,162.4],[-60,224.6],[-80,286.1],[-100,348.6]],
        "crop":[62,45,790,347],
        "notes":"Single in-coffer vocal experiment. Source spectrum, source location, stone coupling and receiver response are confounded."
    }
}


def axis(ticks):
    values,pixels=np.asarray(ticks).T
    coef=np.polyfit(pixels,values,1)
    return coef,float(np.max(np.abs(np.polyval(coef,pixels)-values)))


def run(plot,source):
    path=source / plot['file']
    image=np.array(Image.open(path).convert('RGB'),dtype=float)
    faxis,fres=axis(plot['x_ticks'])
    dbaxis,dbres=axis(plot['y_ticks'])
    x0,y0,x1,y1=plot['crop']
    panel=image[y0:y1+1,x0:x1+1]
    response=panel[:,:,2]-panel[:,:,0]
    xx=np.arange(x0,x1+1)
    columns=[]
    for index,x in enumerate(xx):
        p=response[:,index]
        cutoff=max(9.,float(p.max())*.55)
        mask=p>=cutoff
        if not mask.any():
            columns.append(np.nan);continue
        weights=np.clip(p[mask]-cutoff,1,None)
        columns.append(float(np.average(np.arange(y0,y1+1)[mask],weights=weights)))
    columns=np.asarray(columns)
    usable=np.isfinite(columns)
    yf=np.interp(xx,xx[usable],columns[usable])
    f=np.polyval(faxis,xx)
    amp=np.polyval(dbaxis,yf)
    peak_ids,p=find_peaks(amp,prominence=2.2,distance=4)
    out_peaks=[]
    for i,pr in zip(peak_ids,p['prominences']):
        if f[i]>140 or f[i]<9.5:
            continue
        nearby=range(max(0,i-1),min(len(yf),i+2))
        highest=float(np.min(yf[list(nearby)])) # centerline near peak, discretized
        out_peaks.append({'Hz':float(f[i]),'dB_read':float(np.polyval(dbaxis,highest)),
                          'prominence_dB_figure':float(pr),'source_x_px':int(xx[i])})
    readout={str(k):dict(amplitude_dB_read=float(np.interp(k,f,amp)))
             for k in [15.,16.45,29.5,30.5,32.9,33,35.3,49.5,50,58.9]}
    result={
        **plot,'source_image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'linear_frequency_calibration_Hz_per_pixel':float(faxis[0]),
        'linear_frequency_calibration_max_tick_fit_error_Hz':fres,
        'linear_dB_calibration_per_pixel':float(dbaxis[0]),
        'linear_dB_calibration_max_tick_fit_error_dB':dbres,
        'readout_accuracy_about_Hz':.9 if plot['fig']=='3 top left' else .6,
        'readout_accuracy_about_dB':2.0,
        'fraction_columns_directly_read':float(usable.mean()),
        'peaks':out_peaks,
        'requested_frequency_points':readout,
    }
    return result


def quiet_spectrogram(source):
    path = source /  'collins-natural.jpg'
    luma = np.array(Image.open(path).convert('L'))
    ticks = list(zip(range(20, 181, 10), [546.5, 519.5, 492.2, 465, 438, 411,
                    384, 356, 328.8, 300.5, 274.3, 247.4, 219.8, 192.5, 165, 137.8, 110.4]))
    hertz, error = axis(ticks)
    profiles = {}
    for name, (x1, x2) in {
        'King': (96,239), 'Queen': (265,413),
        'Subterranean_dead_end': (440,568), 'Subterranean_chamber': (600,757)
    }.items():
        darkness = 255 - np.median(luma[439:578, x1:x2], axis=1)
        peaks, properties = find_peaks(darkness, prominence=8, distance=4)
        profiles[name] = {
            'x_px': [x1,x2],
            'peaks': [{'y_px': int(439+i), 'Hz': float(np.polyval(hertz, 439+i)),
                       'darkness_8bit': float(darkness[i]), 'prominence_8bit': float(p)}
                      for i,p in zip(peaks, properties['prominences'])]
        }
    return {
        'figure': 'Collins / Hale 2019 Part I Fig. 2',
        'image_url': 'https://www.ancient-origins.net/sites/default/files/Spectrograms-of-natural-sound-resonance-.jpg',
        'article': PLOTS['chamber_quiet']['article'],
        'source_image_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'axis_ticks_Hz_then_px': ticks,
        'axis_max_residual_Hz': error,
        'frequency_readout_accuracy_about_Hz': 1.5,
        'profiles': profiles,
        'note': 'Median pixel darkness across time. No calibrated amplitude; repeated horizontal rows can be a common source, shared recording or processing artifacts, or overlapping modes. Fig. 2 and Fig. 3 are from one campaign.'
    }


# Fetch these files from the article links and preserve original bytes.
SOURCES = {
    "collins-spectra.jpg": [
        "https://www.ancient-origins.net/sites/default/files/Plotted-frequency-spectra-.jpg",
        "0722aeebf3d660b8af2ea4e2a203fa89d22c454a956cf7c4371e82d9d64291fc"
    ],
    "collins-toning.jpg": [
        "https://www.ancient-origins.net/sites/default/files/The-range-of-frequencies-.jpg",
        "e01e36ebdbc0f115e9bc42c366a529e7a784916ddd6e6a7cc8a89985281cd701"
    ],
    "collins-natural.jpg": [
        "https://www.ancient-origins.net/sites/default/files/Spectrograms-of-natural-sound-resonance-.jpg",
        "a524df9ba5d76d0f17b5563fa8d1b0e2f2cdc29ee776d7b42997956718e8643f"
    ]
}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Directory with collins-spectra.jpg, collins-toning.jpg and collins-natural.jpg')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    for name,(url,expected) in SOURCES.items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Source mismatch for "+name+". Check "+url)
    final={tag:run(plot,args.source) for tag,plot in PLOTS.items()}
    final['quiet_spectrogram']=quiet_spectrogram(args.source)
    report=json.dumps(final,indent=2,allow_nan=False)+'\n'
    if args.out:
        args.out.write_text(report,encoding='utf8')
    else:
        print(report,end='')


if __name__ == '__main__':
    main()

