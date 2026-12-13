"""Replay the primary screen comparison from the row means alone using the Python standard library.

Source https://www.youtube.com/watch?v=wH792ihvbhk&t=8848s, from 8848 to 8851 seconds.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/23. See REPLICATION.md for extraction.
These are observations of the public graphic. The three channels are not raw radar data.
"""
import argparse
from cmath import exp
from math import pi,fsum,isclose
from pathlib import Path
import json
import hashlib
HERE=Path(__file__).resolve().parent
META=HERE/'display_pair_plan.json'
SUMMARY=HERE/'pitch_grid.json'

# row reduction lets a reader recompute peaks without the artwork or matching a changing video encoding.
def reduce(path):
    import numpy as np
    from PIL import Image
    from display import palette
    plan=json.loads(META.read_bytes())
    p=plan['Khafre']
    ref=plan['sources'][p['hvo']]
    img=Image.open(path).convert('RGB')
    assert list(img.size)==ref['frame']
    im=np.asarray(img,float)
    curves={}
    for i,ch in enumerate('HVO'):
        v=palette(im,p['channel'][i],p['bars'][i])[0][0]
        curves[ch]=[float(s) for s in v.mean(axis=1)]
    mark=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(frame=ref['url'],offset_s=ref['offset_sec'],png_sha256=mark,reference_bytes=mark==ref['sha256'],
                rgb_sha256=hashlib.sha256(img.tobytes()).hexdigest(),mean_display_per_row=curves)

def measure(curve,target):
    n=len(curve)
    x=[j-(n-1)/2 for j in range(n)]
    mean=fsum(curve)/n
    slope=fsum(a*b for a,b in zip(x,curve))/fsum(a*a for a in x)
    y=[v-mean-slope*a for v,a in zip(curve,x)]
    p={k:abs(sum(t*exp(-2j*pi*k*j/n) for j,t in enumerate(y)))**2 for k in range(12,31)}
    z=p[target]
    rival=max(v for k,v in p.items() if k!=target)
    return dict(top=max(p,key=p.get),rank=1+sum(v>z for v in p.values()),relative_power=z/rival)

def process(record,strict):
    expected=json.loads(SUMMARY.read_bytes())
    for ch,k in [('H',26),('O',18),('V',14)]:
        v=measure(record['mean_display_per_row'][ch],k)
        if strict:
            assert record['reference_bytes'] and record['png_sha256']==expected['screen']['source']['sha256']
            ref=expected['screen']['primary'][ch]
            assert all(isclose(v[key],ref[key],rel_tol=1e-10) for key in v)
        print(ch,'target',k,'top',v['top'],'rank',v['rank'],'relative power',round(v['relative_power'],6))
    return record

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--frame',type=Path)
    a.add_argument('--save',type=Path)
    opt=a.parse_args()
    if opt.frame:
        sample=reduce(opt.frame)
        print('Reference PNG bytes:',sample['reference_bytes'])
        process(sample,sample['reference_bytes'])
        if opt.save:
            with opt.save.open('x',encoding='utf-8') as stream:
                json.dump(sample,stream,indent=1,allow_nan=False)
                stream.write('\n')
    else:
        if opt.save:a.error('Supply a frame when saving a new reduction')
        process(json.loads((HERE/'pitch_rows.json').read_bytes()),True)

if __name__=='__main__':main()
