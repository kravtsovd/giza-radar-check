"""Equality checks and extra sensitivity cases for check_survey_bounds.py.

Source: https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663743623
The signed scores and surveyed labels are fixed. No recovery of map position
is implied by a hypothetical perfect replacement of a subset of forecasts.
"""
import argparse,json
from pathlib import Path
import warnings
from hashlib import sha256

import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from check_survey import METHODS,SIGNED,read,digest,verify
from check_survey_bounds import monotone


def loss_program(x,y,mode):
    # independent linear program allowing *any* real assigned level. A step need not occur at an observed y.
    size=len(y)
    if mode in ('increasing','decreasing'):
        levels,index=np.unique(x,return_inverse=True)
        n=len(levels)
        base=np.eye(n)[index]
        boundary=[(None,None)]*n
    else:
        n=2
        base=np.column_stack([x,np.ones(size)])
        boundary=[(0.,None),(0.,0.) if mode=='scale' else (None,None)]
    design=np.vstack((np.hstack((base,-np.eye(size))),np.hstack((-base,-np.eye(size)))))
    rhs=np.r_[y,-y]
    if mode in ('increasing','decreasing'):
        step=np.diff(np.eye(n),axis=0)*(-1 if mode=='increasing' else 1)
        design=np.vstack((design,np.hstack((step,np.zeros((n-1,size))))))
        rhs=np.r_[rhs,np.zeros(n-1)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        sol=linprog(np.r_[np.zeros(n),np.ones(size)],A_ub=design,b_ub=rhs,
                    bounds=boundary+[(0.,None)]*size,method='highs',options=dict(threads=1))
    verify(sol.success,mode)
    prediction=np.einsum('ij,j->i',base,sol.x[:n])
    verify(abs(sol.fun-sum(abs(y-prediction)))<1.e-7,mode+' objective')
    return dict(min_mae=float(sol.fun/size),estimated_range=[float(prediction.min()),float(prediction.max())])


def run(bound):
    base=read(bound)
    results={}
    for label in METHODS:
        data=read(SIGNED/label/'score.json')
        rows=data['rows']
        x=np.array([r['estimates_m']['center'] for r in rows])
        y=np.array([r['measured_m'] for r in rows])
        t=base['results'][label]
        programs={name:loss_program(x,y,name) for name in ['scale','affine','increasing','decreasing']}
        expect=[t['paired_fit'][k]['mae'] for k in ('scale_only','scale_and_offset')]
        expect.extend([t['free_nondecreasing_mae'],monotone(-x,y)])
        for q,u in zip(programs.values(),expect):verify(abs(q['min_mae']-u)<1.e-9,'independent calibration')
        loss=np.sort(abs(x-y))
        f=[float(np.sum(loss[:len(loss)-i])/len(loss)) for i in range(len(loss)+1)]
        count=next(j for j,u in enumerate(f) if u<=t['frozen_target_m']+1.e-12)
        results[label]=dict(linear_programs=programs,required=t['frozen_target_m'],
                            perfect_replacements_needed=count,error_after_k_perfect_replacements=f)
    return dict(source=digest(bound),results=results,
                rule='The paired error cannot fall faster than replacing the largest absolute errors by zero, with all labels and group assignments unchanged.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1]/'data'/'survey_bounds.json')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=run(args.source)
    for k,row in result['results'].items():
        print(k,row['linear_programs'],row['perfect_replacements_needed'])
    if args.out:
        with args.out.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
        print(digest(args.out))

