"""Shift the full height window and count matches on the display.

See https://github.com/kravtsovd/giza-radar-check/issues/14 for the order of tests.
All shifts are descriptions. The curves share pixels and nearby positions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d

import zed_test as z

OUT=Path(__file__).with_name('zed_extra.json')
MASKED=OUT.with_name('zed_clean.json')
NOMINAL=OUT.with_name('zed_test.json')
DY=np.arange(-70,71)
NAMES=['east','west']


def apply_shift(ys,bounds,tol=0.):
    # keep identities. Counting peaks alone can accept the same pattern at a neighboring level.
    counts=[]
    for i in range(2):
        lo=bounds[:,i,:,0,None]+DY
        hi=bounds[:,i,:,1,None]+DY
        indices=np.searchsorted(ys[i],hi+tol,side='right')>np.searchsorted(ys[i],lo-tol)
        counts.append(indices.sum(axis=1))
    return np.stack(counts,axis=1).transpose(2,0,1)


def detailed(ys,bounds,d):
    return {name:z.membership(b+d,ys,0.,False)['positions'] for name,b in zip(NAMES,bounds)}


def read_matrix(path,clean):
    raw=json.loads(path.read_text())
    dx=np.array(raw['shifts'])
    y=np.arange(raw['y0'],raw['y_stop'])
    if clean:width=np.array(raw['widths'])
    else:width=np.full(len(dx),np.diff(raw['strips'],axis=1).sum())
    p=np.array(raw['sums'])/width[:,None]*100/255
    if clean:
        l,r=raw['row_interpolation_exclusive']
        u,v=l-y[0],r-y[0]
        p[:,u+1:v]=p[:,u,None]+(p[:,v,None]-p[:,u,None])*np.arange(1,v-u)/(v-u)
    return dx,y,p


def positions(xs):
    out=[]
    for a in xs:
        if not out or a>out[-1][1]+1:out.append([int(a),int(a)])
        else:out[-1][1]=int(a)
    return out


def sweep(dx,axis,profiles,bands,pp,comparator,all_x=False):
    pos=np.flatnonzero(dx==0).item()
    windows=z.FLOOR-bands[:,:,:,::-1]*pp
    core=z.extrema(profiles[pos],axis)
    matrix=apply_shift(core,windows)
    near=apply_shift(core,windows,.1*pp)
    assert matrix.shape==(len(DY),2,2)
    better=np.all(matrix>=comparator,axis=(1,2))
    loose=np.all(near==5,axis=(1,2))
    full=np.all(matrix==5,axis=(1,2))
    strict=np.all(matrix>=comparator,axis=(1,2))&np.any(matrix>comparator,axis=(1,2))
    check=[0,58]+([int(DY[full][0])] if full.any() else [])
    a=dict(pixels_per_m=float(pp),counts=matrix[70].tolist(),counts_margin=near[70].tolist(),
           equal_or_better=positions(DY[better]),improve=positions(DY[strict]),full=positions(DY[full]),
           full_with_margin=positions(DY[loose]),picks={str(d):detailed(core,windows,d) for d in check},
           counts_by_dy=matrix.tolist())
    if all_x:
        # This two-axis grid was added after seeing a one-level displacement. It is exploratory.
        groups=[]
        for xi,p in zip(dx,profiles):
            cc=apply_shift(z.extrema(p,axis),windows)
            passed=(cc==5).all(axis=(1,2))
            if passed.any():groups.append([int(xi),positions(DY[passed])])
        a['two_axis_full']=groups
        a['two_axis_total']=sum(end-start+1 for _,shifts in groups for start,end in shifts)
    return a


def tests(path,clean,bands,baseline):
    dx,y,matrix=read_matrix(path,clean)
    pos=np.flatnonzero(dx==0).item()
    filters={}
    for s in z.SCALES:
        smooth=gaussian_filter1d(matrix,s,axis=-1)
        filters['sigma_'+str(s)]=smooth
        if s==6:
            filters['highpass']=smooth-gaussian_filter1d(smooth,25.,axis=-1)
    res={}
    for label,p in filters.items():
        ranks={}
        for name,b in zip(NAMES,bands):
            c=z.contrasts(b,y,p,DY).mean(axis=1)
            ranks[name]={'x':z.ranked(c[:,70],dx),'y':z.ranked(c[pos],DY)}
        res[label]=dict(contrast=ranks,
            floor_ceiling=sweep(dx,y,p,bands,z.ruler()['pixels_per_m'],baseline,True),
            floor_ridge=sweep(dx,y,p,bands,(z.FLOOR-z.RIDGE)/z.ruler()['reference_m'],baseline))
    return res


def run():
    assert z.digest(NOMINAL)=='f5b3c266243120c6c7a002186a12bb84f4dc2035cb05848ae844ba3b2589c5bf'
    study=json.loads(NOMINAL.read_text())
    bands=np.array([study['cuts'][k]['bands_m'] for k in NAMES])
    comparator=np.array([study['cuts'][k]['nominal']['displayed']['counts'] for k in NAMES])
    a=tests(z.PROFILES,False,bands,comparator)
    b=tests(MASKED,True,bands,comparator)
    for v in (a,b):
        assert v['sigma_6']['floor_ceiling']['counts']==comparator.tolist()
    for key,i in zip(NAMES,range(2)):
        s=study['cuts'][key]['scale_changes'][0]
        for k,j in [('x','horizontal'),('y','vertical')]:
            np.testing.assert_allclose(a['sigma_6']['contrast'][key][k]['values'],s[j]['values'],atol=1.1e-6)
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7663061092',
        baseline_sha256=z.digest(NOMINAL),masked_sha256=z.digest(MASKED),
        labels=study['labels'],cuts=NAMES,original_criterion=comparator.tolist(),dy=DY.tolist(),original=a,masked=b,
        reading=['Each pair counts stone peaks and void dips. The cuts look east and west.',
                 'First shift the room template down by dy. The measured profile does not move.',
                 'Offsets are inclusive ranges. Zero is included where applicable. Compare each of four counts to the original nominal profile.',
                 'The ridge changes the scale. Contrast ranks retain the original scale in every case.',
                 'Two-axis search spans the 74 x offsets and the 141 y offsets. This extra diagnostic was selected after inspection.',
                 'The high-pass diagnostic subtracts a broad Gaussian from the once smoothed curve. No probability is assigned to a shift.',
                 'Column exclusions reduce width at some shifts. Horizontal comparison is diagnostic only. The interpolated guide crosses near the upper limit of the upward shifts.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    result=run()
    if a.check:assert json.loads(OUT.read_text())==result
    else:
        with OUT.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    for k,w in result['original'].items():
        g=w['floor_ceiling']
        print(k,g['counts'],g['full'],g['improve'],w['floor_ridge']['counts'],g['two_axis_total'])
    print(z.digest(OUT))
