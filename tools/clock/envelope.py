"""Bound complex single-tone ambiguity over the full signed baseband for each high tone in timing.json."""
from pathlib import Path
from argparse import ArgumentParser
import json
import math
import numpy as np
from timing import vectors, ROOT, digest, coherence


def far_bound(t,ix,segments,interval):
    # disjoint chords cover each valid row once. Fill missing rows only for the geometric bound, then subtract with unit worst case.
    a,b=interval
    assert b>=a>0
    ideal=omissions=curvature=0.
    count=0
    for i,u in enumerate(segments):
        lo=np.searchsorted(ix,u['first'])
        hi=np.searchsorted(ix,u['last'])+int(i==len(segments)-1)
        v=ix[lo:hi]
        w=t[lo:hi]
        assert lo==count and len(w)>=2
        count=hi
        x=v-v[0]
        slope=(w[-1]-w[0])/x[-1]
        omissions+=x[-1]+1-len(v)
        curvature+=2*np.pi*b*np.sum(abs((w-w[0])-x*slope))
        l,r=a*slope,b*slope
        if math.ceil(l)<=r:
            add=x[-1]+1
        else:
            minimum=min(abs(math.sin(math.pi*l)),abs(math.sin(math.pi*r)))
            add=min(x[-1]+1,1/minimum)
        ideal+=add
    assert count==len(t)
    return dict(range_hz=[a,b],uniform_block_sum=float(ideal/count),omitted=float(omissions/count),
        curvature=float(curvature/count),upper=float(min(1,(ideal+omissions+curvature)/count)))


def audit(t,ix,info,f):
    # Direct Fourier sums and one-dimensional convex interpolation through the consecutive tested grid points.
    limit=info['average_hz']*.5
    a,b=f-limit,f+limit
    pos=a
    out=[]
    full_grid=[]
    witness=[]
    for entry in info['ambiguity']:
        step=entry['grid_hz']
        w=step*((entry['grid_points']-1)//2)
        center=entry['central_hz']
        left=max(a,center-w)
        right=min(b,center+w)
        if left>right:continue
        if left>pos:out.append(far_bound(t,ix,info['blocks'],[pos,left]))
        pos=right
        # Remove a common phase by centering at the sample mean, which preserves absolute value.
        # Linear interpolation of each projected component has error at most h^2 sup|s''|/8.
        interp=float(math.pi**2*.5*np.var(t)*step**2)
        margin=entry['taylor_bound']*2+1e-7
        near=entry['grid_coherence']+interp+margin
        full_grid.append(dict(range_hz=[left,right],sample=entry['grid_coherence'],
            difference_hz=step,interpolation=interp,grid_margin=margin,upper=min(near,1.)))
        peak=entry['representative_separation_hz']
        alias=f-peak
        if abs(alias)<=limit:
            # independent direct high and low exponentials
            score=abs(np.vdot(np.exp(2j*np.pi*f*t),np.exp(2j*np.pi*alias*t)))/len(t)
            assert abs(score-entry['coherence'])<1.e-8
            witness.append([float(score),float(alias)])
    if pos<b:out.append(far_bound(t,ix,info['blocks'],[pos,b]))
    upper=max(k['upper'] for k in full_grid+out)
    lower,at=max(witness)
    assert lower<=upper
    return dict(high_hz=f,tested_low_hz=[-limit,limit],alias_witness_hz=at,
                lower=lower,upper=upper,max_fraction_power=upper**2,grids=full_grid,complement=out)


def main(folder):
    raw=(ROOT/'timing.json').read_bytes()
    results={'source_sha256':digest(raw),'equations':[
        'Check a stationary complex exponential against any one stationary complex exponential in the signed baseband of the mean pulse rate. The optimal complex scale explains the squared normalized inner product.',
        'For positive separation d, C(d) = abs(sum_j exp(2 pi i d t_j))/N. The bound covers d in [f-H/2,f+H/2] continuously, where H is the pulse count span divided by elapsed TX time.',
        'Within a tested grid use linear interpolation on the complex sum with times centered on their mean. The modulus of the interpolant is at most its larger endpoint. The interpolation error is at most pi^2 var(t) h^2 / 2 with h the frequency grid step.',
        'Grid error allows twice the exponential Taylor remainder and 1e-7 numerical slack. This is a numerical bound, not interval arithmetic.',
        'For the complement, fit a line between the first and last time in each disjoint block. The geometric sum magnitude for step p is bounded by min(block size, 1/abs(sin(pi p d))). If p times the interval crosses an integer, keep the block size. Otherwise the smallest absolute sine is at an endpoint.',
        'Add one per missing pulse and 2 pi max(d) times the sum of absolute time residuals from the chord. Triangle inequality across blocks. Count only valid vectors in the denominator.',
        'The bound assumes coherent phase throughout, one tone per model, known geometry and no noise. The schedule does not identify arbitrary mixtures or power spectra. No observed radar response is used.'],
        'inputs':{}}
    for name,info in json.loads(raw)['inputs'].items():
        _,ix,tx,rx,_=vectors(name,folder)
        t=.5*(tx+rx)
        table=[audit(t,ix,info,tone['tone_hz']) for tone in info['tones']]
        results['inputs'][name]=table
        print(name,' '.join('%d:%.5f..%.5f'%(row['high_hz'],row['lower'],row['upper']) for row in table),flush=True)
    return results


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.write_text(json.dumps(main(args.work),indent=2,allow_nan=False)+'\n')

