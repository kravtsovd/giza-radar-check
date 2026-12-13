"""Sensitivity to selection handles in the frame from https://youtu.be/fVsOidEbDYI?t=96 .

Write aggregate profiles only. No image is redistributed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import colormaps
from scipy.spatial import cKDTree

import zed_profiles as zp

OUT=Path(__file__).with_name('zed_clean.json')


def read(path):
    rgb=np.asarray(Image.open(path).convert('RGB'))
    expected=json.loads(OUT.with_name('zed_profiles.json').read_text())
    digest=hashlib.sha256(rgb.tobytes()).hexdigest()
    assert digest==expected['rgb_sha256']['96']
    x=np.arange(zp.X0,zp.X1)
    y=np.arange(zp.Y0,zp.Y1)
    values=cKDTree(colormaps['jet'](np.linspace(0,1,256))[:,:3]*255).query(rgb[zp.Y0:zp.Y1,zp.X0:zp.X1],workers=1)[1]
    # apply the exclusion over full columns so the effective x footprint stays fixed with height.
    blocks=[(1204,1248),(1393,1418),(1479,1508),(1561,1600)]
    keep=np.ones_like(x,bool)
    for a,b in blocks:keep&=~((x>=a)&(x<b))
    sums=[]
    widths=[]
    for i,dx in enumerate(zp.DX):
        m=np.logical_or.reduce([(x>=a+dx)&(x<b+dx) for a,b in zp.STRIPS])
        assert values[:,m].sum(axis=1).tolist()==expected['sums'][i]
        counts=values[:,keep&m]
        widths.append(counts.shape[1])
        sums.append(counts.sum(axis=1).tolist())
    assert min(widths)>0 and widths[zp.DX.index(0)]==97
    return dict(source=expected['source'],rgb_sha256=digest,column_exclusions_stop_exclusive=blocks,
                row_interpolation_exclusive=[304,322],widths=widths,sums=sums,shifts=zp.DX,y0=zp.Y0,y_stop=zp.Y1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    result=read(a.frame)
    if a.check:assert json.loads(OUT.read_text())==json.loads(json.dumps(result))
    else:
        with OUT.open('x') as f:f.write(json.dumps(result,separators=(',',':'))+'\n')
    print('clean profiles',len(result['widths']),min(result['widths']),max(result['widths']))
