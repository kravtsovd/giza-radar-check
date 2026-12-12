"""Endpoint movement necessary for drawing agreement, allowing bounded marker error.

Uses oriented determinants to bound the inverse homography independently
of the least-squares code. It also reproduces support for every permutation
and every side orientation by threshold matching.
"""
# interval estimates over shared corners deliberately relax dependencies to favor the proposed fit.
from itertools import product
import numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from termini import HERE,DEEP,BASE,SIDE,top,digest,save,json,unpack,U,project,TMP,ROWS,SYMS,fit

SIGN=np.array(list(product([-1,1],repeat=2)),float)

def cross(u,v):
    return u[...,0]*v[...,1]-u[...,1]*v[...,0]

def determinant(a,b,c):
    # Each determinant is multi-affine in six independent scalar variables,
    # so its extrema over a box occur at vertices.
    v=cross(b[None,:,None]-a[:,None,None],c[None,None,:]-a[:,None,None])
    return v.min(),v.max()

def first(c,p):
    # Ratio of left and right edge lines, scaled by other triangle areas.
    a,b,d,e=c
    factors=[[determinant(e,a,p),determinant(d,e,b),determinant(b,d,a)],
             [determinant(b,d,p),determinant(d,e,a),determinant(e,a,b)]]
    sign=np.sign(np.mean(factors[0][1]))
    if np.min(sign*np.array(factors)[:,1:,:])<=0:raise ValueError('A corner ordering is indeterminate')
    terms=[np.prod(sign*np.array(list(product(*f))),axis=1) for f in factors]
    left,right=terms
    if left.min()+right.min()<=0:raise ValueError('Denominator interval crosses zero')
    ratio=left[:,None]/(left[:,None]+right)
    return [float(ratio.min()),float(ratio.max())]

def inverse_bounds(c,p,dc,dp):
    corners=c[:,None,:]+SIGN[None]*np.broadcast_to(np.asarray(dc).reshape(-1,1,1),(len(c),1,1))
    return np.array([[first(np.roll(corners,-i,axis=0),q+SIGN*dp) for i in [0,1]] for q in p])*SIDE

def threshold_match(d):
    s=np.unique(d)
    def ok(value):
        i,j=linear_sum_assignment((d>value).astype(int))
        return (d[i,j]<=value).all()
    lo,hi=-1,len(s)-1
    while hi-lo>1:
        m=(lo+hi)//2
        if ok(s[m]):hi=m
        else:lo=m
    return s[hi]

def pairing(a,b):
    gap=np.maximum(np.maximum(a[:,None,:,0]-b[None,:,:,1],b[None,:,:,0]-a[:,None,:,1]),0.)
    d=np.linalg.norm(gap,axis=2)
    bottleneck=threshold_match(d)
    coords=linear_sum_assignment(d*d)
    return dict(bottleneck_m=float(bottleneck),rms_m=float(np.mean(d[coords]**2)**.5),
                max_hits_10=int((d[linear_sum_assignment((d>10).astype(int))]<=10).sum()),
                max_hits_20=int((d[linear_sum_assignment((d>20).astype(int))]<=20).sum()),
                best_rms_pairing=coords[1]+1)

def boxes(screen,d1,d2,d3):
    a=inverse_bounds(top.C,top.tips,d1,d1)
    turns=[]
    for g in SYMS:
        q=inverse_bounds(DEEP[g],screen,np.broadcast_to(d2,(4,))[g],d3)
        turns.append(pairing(a,q))
    result=dict(plan_shift_px=d1,wire_shift_px=d2,observed_shift_px=d3,
             lower_bound_worst_m=min(t['bottleneck_m'] for t in turns),
             lower_bound_rms_m=min(t['rms_m'] for t in turns),
             upper_max_hits_10=max(t['max_hits_10'] for t in turns),
             upper_max_hits_20=max(t['max_hits_20'] for t in turns),turns=turns)
    return result

def projection_checks(screen):
    # With a single central projection, the homologous rows for translation
    # along the vertical axis imply H(z)[:,0:2] identical up to a common scale.
    from scipy.optimize import least_squares
    base,deep=[fit(U,x,'projective') for x in (BASE,DEEP)]
    p0=np.r_[base[:,:2].ravel(),base[:2,2],deep[:,2]]
    def matrices(p):
        a=p[:6].reshape(3,2)
        return np.column_stack([a,np.r_[p[6:8],1.]]),np.column_stack([a,p[8:11]])
    def residual(p):
        m,n=matrices(p)
        return np.r_[(project(m,U)-BASE).ravel(),(project(n,U)-DEEP).ravel()]
    r=least_squares(residual,p0,max_nfev=2000,x_scale='jac')
    a,b=matrices(r.x)
    dd=residual(r.x).reshape(2,4,2)
    den=np.array([(U@m[2,:2]+m[2,2]) for m in [a,b]])
    assert den.min()>0
    uv=top.project(top.C,top.tips)
    fits=[cdist(uv*SIDE,project(np.linalg.inv(b@fit(U,U[g])),screen)*SIDE) for g in SYMS]
    return dict(upper=a,lower=b,denominators=den,corner_adjustments_px=dd,
                rms_px=float(np.sqrt(np.mean(np.sum(dd**2,axis=2)))),
                max_px=float(np.linalg.norm(dd,axis=2).max()),
                best_bottleneck_m=float(min(map(threshold_match,fits))),
                best_rms_m=float(min(np.mean(d[linear_sum_assignment(d*d)]**2)**.5 for d in fits)),
                note='Least squares on all eight wireframe corners alone. Makes the upper and lower squares share a common pair of projected directions. No fit to the circled marks. The residual is a diagnostic, not a lower bound on all possible graphics.')

def main():
    result=json.loads((HERE/'termini_result.json').read_text())
    screen=np.array(result['observed_centers_px'])
    verified=[]
    for cases in [(0,0,0),(2,0,0),(2,2,0),(2,2,2),(2,2,4),(2,4,4),(2,[3,3,3,8],4),(2,5,6),(5,5,5)]:
        try:v=boxes(screen,*cases)
        except ValueError:
            print(cases,'not bounded')
            verified.append(dict(bounds_px=cases,unbounded=True))
            continue
        print(cases,round(v['lower_bound_worst_m'],3),round(v['lower_bound_rms_m'],3),
             v['upper_max_hits_10'],v['upper_max_hits_20'])
        verified.append(v)
    compare=result['models']['main_projective']['summary']
    assert abs(verified[0]['lower_bound_worst_m']-compare['metres_worst']['value'])<1e-5
    assert abs(verified[0]['lower_bound_rms_m']-compare['metres_rms']['value'])<1e-5
    camera=projection_checks(screen)
    print('camera fit',camera['rms_px'],camera['max_px'],camera['best_bottleneck_m'],camera['best_rms_m'])
    return dict(result_sha256=digest(HERE/'termini_result.json'),code_sha256=digest(Path(__file__)),
       proof='Unit square coordinates equal a ratio of triangle-area products. Every area is affine in each scalar coordinate separately. Extremal areas on a box occur at vertices. Take the most favorable independent interval endpoints and box-to-box distances for every pair. Then solve one-to-one assignments over all eight orientations. This relaxation can understate the displacement. Input tolerances are per coordinate. The zero-error limit was checked with an independent homography and exhaustive permutation code. Double-precision arithmetic. Round lower bounds downward for interpretation.',
       qualifications='The coordinates of a leader tip or an ellipse may mean something else. Neither physical placement nor pixel errors are known. This analysis asks only about the stated geometry under illustrative limits on picking error.',
       bounds=verified,camera=camera)

if __name__=='__main__':
    save(HERE/'termini_bounds.json',main())
