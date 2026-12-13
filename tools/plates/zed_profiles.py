"""Measure display color profiles on the unoverlaid Turin slide.

Input: 1920 by 1080 PNGs named 0092.png and 0096.png from the linked
presentation. FFmpeg or PyAV can give slightly different frame samples.
Compare RGB digests before exact numerical replay. No images are exported.
"""
import argparse
import hashlib
import json
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from PIL import Image
from matplotlib import colormaps

OUT=Path(__file__).with_name('zed_profiles.json')
Y0,Y1=205,875
X0,X1=962,1818
DX=list(range(-370,361,10))
STRIPS=[(1333,1393),(1418,1455)]


def profiles(frames):
    # the excluded center contains the slide editing handle in both views.
    checks={}
    for t in [92,96]:
        rgb=np.asarray(Image.open(frames/f'{t:04d}.png').convert('RGB'))
        assert rgb.shape==(1080,1920,3)
        checks[str(t)]=hashlib.sha256(rgb.tobytes()).hexdigest()
    palette=colormaps['jet'](np.linspace(0,1,256))[:,:3]*255
    center=rgb[Y0:Y1,X0:X1]
    dist,value=cKDTree(palette).query(center,workers=1)
    def part(bounds,dx=0):
        a,b=bounds
        assert a+dx>=X0 and b+dx<=X1
        return np.s_[:,a+dx-X0:b+dx-X0]
    def average(bounds,dx):
        return np.concatenate([value[part(b,dx)] for b in bounds],axis=1).sum(axis=1).tolist()
    focus=np.concatenate([dist[part(b)][375-Y0:725-Y0] for b in STRIPS],axis=1)
    return dict(source='https://youtu.be/fVsOidEbDYI?t=96',reference='https://youtu.be/fVsOidEbDYI?t=92',rgb_sha256=checks,
                y0=Y0,y_stop=Y1,strips=STRIPS,shifts=DX,distance_percentiles_50_90=np.percentile(focus,[50,90]).round(5).tolist(),
                unit='Sums of palette indices 0 to 255 over each horizontal strip. Coordinates are zero based. Stop is exclusive.',
                method='Nearest RGB in 256 samples from jet. Positions are on the display only. No legend-to-sensor conversion is assumed.',
                sums=[average(STRIPS,dx) for dx in DX],sides=[average([b],0) for b in STRIPS])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    obj=profiles(a.frames)
    if a.check:
        assert json.loads(OUT.read_text())==json.loads(json.dumps(obj))
    else:
        with OUT.open('x') as f:f.write(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print(len(obj['shifts']),len(obj['sums'][0]),obj['distance_percentiles_50_90'])

