"""Geometric clearance test. No inference of actual underground structures.

Sources and analytical choices: clearance_plan.json. The axes here are the eight
left leader ends of a presentation graphic. A homography models a horizontal
view, with an independent triangle-based projection as a sensitivity check.
"""
from pathlib import Path
from itertools import product, combinations
import hashlib
import argparse
import json
import numpy as np
from scipy.spatial import ConvexHull
from scipy.special import expit, logit

HERE=Path(__file__).resolve().parent
digest=lambda file: hashlib.sha256(file.read_bytes()).hexdigest()
PLAN,NAME=(HERE/'clearance_plan.sha256').read_text().split()
assert digest(HERE/NAME)==PLAN
SRC=json.loads((HERE/NAME).read_text())['sources']
data=HERE.parent/'khafre'/'protocol.json'
assert digest(data)==SRC['marks_sha256']
marks=json.loads(data.read_text())['coordinates']
C=np.array(marks['image_corners_in_order'],float)
tips=np.array(marks['numbered_pixels'],float)
U=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
A=np.array([489.,283.])
SIDE=8474.9*.0254
ALL=(1<<8)-1


def project(C,tips):
    system=[]
    for (x,y),(u,v) in zip(C,U):
        system.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
    h=np.r_[np.linalg.solve(system,U.ravel()),1.].reshape(3,3)
    weight=np.column_stack([tips,np.ones(len(tips))]) @ h.T
    return weight[:,:2]/weight[:,2:]


def roof():
    result=[]
    for p in tips:
        possible=[]
        for i in range(4):
            corners=[i,(i+1)%4]
            basis=C[corners]-A
            w=np.linalg.solve(basis.T,p-A)
            if (w>=-1.e-12).all() and sum(w)<=1+1.e-12:
                possible.append(.5 + w@(U[corners]-.5))
        assert len(possible)==1
        result.append(possible[0])
    return np.array(result)


def area(t):
    a,b,c=np.moveaxis(t,-2,0)
    return (b[...,0]-a[...,0])*(c[...,1]-a[...,1])-(b[...,1]-a[...,1])*(c[...,0]-a[...,0])


def logarea_bounds(points,ids,eps):
    # twice the oriented triangle area is separately affine in six coordinates.
    p=points[list(ids)]
    corners=p+eps*np.array(list(product((-1,1),repeat=6))).reshape(-1,3,2)
    a=area(corners)
    assert a.min()>0.
    lo=np.zeros_like(points)
    hi=np.zeros_like(points)
    for j,i in enumerate(ids):
        delta=p[(j+1)%3]-p[(j-1)%3]
        g=np.array([delta[1],-delta[0]])
        interval=np.stack([(g+d)/bottom for d in (-2*eps,2*eps) for bottom in (a.min(),a.max())])
        lo[i]=interval.min(0)
        hi[i]=interval.max(0)
    return np.log(area(p)),lo,hi


def digitization(p,eps):
    # log(u/(1-u)) and log(v/(1-v)) are signed sums of log areas.
    # Bound derivatives before taking absolute values to retain cancellation
    # when the same corner is present in several of the factors.
    points=np.vstack([C,p])
    def bound(plus,minus):
        predicted=0.
        low=np.zeros_like(points)
        high=np.zeros_like(points)
        for sign,terms in [(1,plus),(-1,minus)]:
            for indices in terms:
                x,a,b=logarea_bounds(points,indices,eps)
                predicted+=sign*x
                low+=a if sign>0 else -b
                high+=b if sign>0 else -a
        radius=eps*np.maximum(abs(low),abs(high)).sum()
        val=expit(predicted)
        return float(val),float(max(val-expit(predicted-radius),expit(predicted+radius)-val))
    uv=[
        bound([(0,4,3),(0,1,2),(1,2,3)],[(1,2,4),(0,2,3),(0,1,3)]),
        bound([(0,1,4),(0,2,3),(1,2,3)],[(2,3,4),(0,1,2),(0,1,3)])]
    uv=np.array(uv)
    np.testing.assert_allclose(uv[:,0],project(C,p[None,:])[0],atol=1.e-11,rtol=0)
    return uv[:,1]*SIDE


def square(points,scan=None):
    if len(points)<2:
        return dict(size=0.,angle=0.,witness_diameter=0.,grid_gap=0.,grid_error=0.)
    d=points[:,None,:]-points[None,:,:]
    d=d.reshape(-1,2)
    support=np.vstack([d,d[:,::-1]*[1,-1]])
    hull=ConvexHull(support)
    # For a direction n, max dot product with the combined differences
    # is the longer width. Its global minimum is the centered inradius.
    normals=hull.equations[:,:2]
    sizes=-hull.equations[:,2]/np.linalg.norm(normals,axis=1)
    k=np.argmin(sizes)
    angle=float(np.degrees(np.arctan2(*normals[k,::-1]))%90)
    v=np.radians(angle)
    rot=np.array([[np.cos(v),-np.sin(v)],[np.sin(v),np.cos(v)]])
    measured=np.ptp(points@rot,axis=0).max()
    assert abs(measured-sizes[k])<1.e-9
    diameter=np.linalg.norm(d,axis=1).max()
    assert diameter<=np.sqrt(2)*measured+1.e-9
    error=diameter*np.radians(.005)
    check=0.
    if scan is not None:
        q,t=scan
        a=points[:,0,None]*q+points[:,1,None]*t
        b=-points[:,0,None]*t+points[:,1,None]*q
        check=float(np.maximum(np.ptp(a,axis=0),np.ptp(b,axis=0)).min()-measured)
        assert -1.e-10<=check<=error+1.e-10
    return dict(size=float(measured),angle=angle,witness_diameter=float(diameter),
                grid_gap=check,grid_error=float(error))


def enumerate_all(points):
    angles=np.radians(np.arange(9001)*.01)
    scan=(np.cos(angles),np.sin(angles))
    ids={i:[k for k in range(8) if i&(1<<k)] for i in range(1,ALL)}
    score={i:square(points[rows],scan) for i,rows in ids.items()}
    divisions=[]
    for i in range(1,ALL,2):
        a,b=score[i],score[i^ALL]
        u,v=ids[i],ids[i^ALL]
        scale=max(a['size'],b['size'])
        divisions.append(dict(left=[k+1 for k in u],right=[k+1 for k in v],
            support_m=[a['size'],b['size']],angles_deg=[a['angle'],b['angle']],
            largest_span_m=max(a['witness_diameter'],b['witness_diameter']),
            side_for_centers_m=scale,side_for_20m_m=scale+20.))
    divisions.sort(key=lambda d:d['side_for_centers_m'])
    four=[p for p in divisions if len(p['left'])==4]
    assert len(divisions)==127 and len(four)==35
    best=divisions[0]
    w=best['side_for_centers_m']
    displacement=max(0.,(w+20.-80.)/2)
    by_id={tuple(x['left']):x for x in divisions}
    return dict(points_m=points.tolist(),best=best,paired_rows=by_id[(1,3,5,7)],
        adjacent_fours=by_id[(1,2,3,4)],best_four=four[0],
        passing_centers=sum(p['side_for_centers_m']<=80. for p in divisions),
        passing_entirety=sum(p['side_for_20m_m']<=80. for p in divisions),
        minimum_diameter_at_fixed_ratio_m=w/3.,maximum_diameter_at_80m_m=max(0.,80.-w),
        centers_fit_80=w<=80.,nominal_shift_lower_m=displacement,
        mean_path_tilt_lower_deg=float(np.degrees(np.arctan2(displacement,648.))),
        only_contact_necessary_side_m=max(0.,w-20.),
        max_check_disagreement_m=max(row['grid_gap'] for row in score.values()),
        max_grid_bound_m=max(row['grid_error'] for row in score.values()),
        partitions=divisions)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slide',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'clearance_results.json')
    args=parser.parse_args()
    if args.slide:
        assert digest(args.slide)==SRC['plan_sha256']
    mapped=project(C,tips)
    np.testing.assert_allclose(mapped,marks['unit_square_uv'],atol=1.e-7,rtol=0)
    d=np.array([digitization(x,2) for x in tips])
    e=np.linalg.norm(d,axis=1)
    report=dict(plan=PLAN,script=digest(Path(__file__)),side_m=SIDE,tip_bound_xy_m=d.tolist(),
                tip_bound_radial_m=e.tolist(),yellow_intersection_in_plane=project(C,A[None])[0].tolist(),
                plane=enumerate_all(SIDE*(mapped-.5)),roof=enumerate_all(SIDE*(roof()-.5)))
    # Under a radial uncertainty e, a projected width changes by at most
    # the two largest individual errors in each group. This holds for any rotation.
    limits=[]
    for row in report['plane']['partitions']:
        margins=[]
        for group,w in zip((row['left'],row['right']),row['support_m']):
            margin=sum(sorted(e[np.array(group)-1])[-2:])
            margins.append(max(0.,w-margin))
        limits.append(max(margins))
    report.update(necessary_width_m_after_digitization=float(min(limits)),
                  necessary_side_m_after_digitization=float(min(limits)+20.))
    for key in ['plane','roof']:
        ds=report[key]
        points=np.array(ds['points_m'])
        for ids,s in zip([ds['best']['left'],ds['best']['right']],ds['best']['support_m']):
            transformed=points[np.array(ids)-1]@np.array([[.8,.6],[.6,-.8]])+np.array([51.,-40.])
            assert abs(square(transformed)['size']-s)<1.e-9
        print(key,ds['best'],ds['passing_centers'],ds['passing_entirety'])
    print('movement envelope',e,'side lower bound',report['necessary_side_m_after_digitization'])
    args.out.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
