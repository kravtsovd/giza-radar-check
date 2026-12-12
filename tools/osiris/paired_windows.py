"""After seeing both peak histograms, check how close the peaks really are.

Read this as a sensitivity table. The paired outcomes share nearly all
samples and measure one acquisition. Nothing here is a new survey test.
Sources: common_window.py and the public package linked in precision_map.py.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import common_window as fixed
from precision_map import raw, geometry, DEPTH, field, record
from focus import fits, support


def endpoints(a,case,k,s,check):
    # pair by central frequency, not by an outer edge. The two banks have different gaps.
    data,y,_=raw(a,k,case)
    assert data['input_sha256']==check['input_sha256']
    dt=data['step_s']
    cube=np.empty((149,98,402),np.float32)
    for i,trace in enumerate(y):
        phi=np.outer(DEPTH/s[i],np.arange(-850.,851.)*(2*np.pi*dt*.0807/.0807))
        v,c=fits(trace,phi,1300)
        cube[i]=np.where((v>0)&(c>.30),v,0)
    m=fixed.synchronized(cube,10)
    assert fixed.metrics(m.max(axis=-1))['mass']==check['same_start_in_run']['mass']
    cells=[field(x,101) for x in np.moveaxis(m,-1,0)]
    ok=[r for r in cells if r['passes']]
    expected=check['same_start_in_field']
    assert len(ok)==expected['passing_count']
    assert sum(x['depth_m']==13.25 for x in ok)==expected['passes_at_13d25']
    assert cells[200]==expected['fixed_start_200']
    return [[+x['passes'],x['position'],x['depth_m'],x['above_zero']] for x in cells],m


def compare(a,case,ref,s):
    rows1,m1=endpoints(a,case,'G',s,ref['G'])
    rows2,m2=endpoints(a,case,'F',s,ref['F'])
    pairs=[f+g for f,g in zip(rows1,rows2)]
    usable=[(i,k) for i,k in enumerate(pairs) if k[0] and k[4]]
    counts=[]
    for tol in (0.,.5,1.,2.,3.):
        # Compare the highest cell in each independently scored field. Shared lower support is a separate question.
        subset=[(i,k) for i,k in usable if abs(k[2]-k[6])<=tol]
        both=[i for i,k in usable if max(abs(k[2]-13.25),abs(k[6]-13.25))<=tol]
        counts.append(dict(tolerance_m=tol,any_label=len(subset),around_13d25=len(both),
                           same_point=sum(k[1]==k[5] for i,k in subset),
                           within_one_point=sum(abs(k[1]-k[5])<=1 for i,k in subset),
                           within_three_points=sum(abs(k[1]-k[5])<=3 for i,k in subset)))
    joint=(m1>0)&(m2>0)
    total=(m1>0)|(m2>0)
    col=joint[128:149,24]
    opening=support(col,10)>0
    pass_mask=np.array([bool(t[0] and t[4]) for t in pairs])
    return dict(passing_both=len(usable),by_depth=counts,
                overlap_cells_13d25=int(col.sum()),overlap_starts_13d25=int(col.any(axis=0).sum()),
                ten_shared_points_13d25=int(opening.any(axis=0).sum()),
                ten_shared_points_13d25_both_pass=int((opening.any(axis=0)&pass_mask).sum()),
                intersection=int(joint[128:].sum()),union=int(total[128:].sum()),
                columns='start index from 0. G pass, position, label, cell count, then F in the same order',
                rows=pairs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ('iceye','coarse','fine','reference','out'):
        parser.add_argument('--'+opt,type=Path,required=True)
    a=parser.parse_args()
    scalars=geometry(a)
    base=json.loads(a.reference.read_text())
    cases={k:compare(a,k,r,scalars) for k,r in base['cases'].items()}
    with a.out.open('x') as f:
        f.write(json.dumps(dict(script=record(Path(__file__)),reference=record(a.reference),cases=cases),
                           separators=(',',':'),allow_nan=False)+'\n')
    print(record(a.out))

