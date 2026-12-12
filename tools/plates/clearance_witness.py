"""Proof and a nearly matching counterexample for reading off-axis labels.

Sources: clearance_plan.json, clearance_results.json and the numbered slide
they cite. This is a follow-up to the exhaustive enumeration. No radar data.
Coordinates come from the plane interpretation only. Each mouth must pass
fully through a square top. A leader tip may lie anywhere in its disk.
"""
import json, hashlib
from itertools import product, combinations
from pathlib import Path
import numpy as np
import clearance as test

HERE=Path(__file__).resolve().parent
sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
SIDE=80.
D=20.
R=(SIDE-D)/2.
# fixed rounded witness, no optimization solver needed to check the claim.
CENTER=np.array([8.384238,41.351099])
PHI=.10026639
rot=lambda t:np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])


def certificate(points,theta=PHI,center=CENTER):
    """Lower bound for disks of radius r around 5,6,8 to meet one 60 m box.

    Any zero-sum vector triple of total length one supplies a lower bound.
    Dot each mark with its vector, then sum. The unknown room translation
    disappears. The error term is at most r, by the triangle inequality.
    A linear functional of each in-box point is maximized at a corner.
    Rotating the box makes the corner sum A cos(t) + B sin(t), bounded by
    hypot(A,B) for every t. Enumerate all 4^3 triples, including repeated
    corners. This bound does not assume those corners or the fitted angle.
    """
    p=points[[4,5,7]]
    ax=rot(theta)
    normals=(p-center)@ax-np.array([[-R,-R],[R,-R],[R,R]])
    normals=normals@ax.T
    normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    weights=np.linalg.solve(np.vstack([normals.T,np.ones(3)]),[0,0,1])
    assert min(weights)>0.
    vectors=weights[:,None]*normals
    vectors[-1]=-vectors[0]-vectors[1]
    length=np.linalg.norm(vectors,axis=1).sum()
    assert length>0.
    fixed=np.sum(vectors*p)
    bounds=[]
    for corners in product(list(product((-R,R),repeat=2)),repeat=3):
        q=np.array(corners,dtype=float)
        a=(vectors*q).sum()
        b=(vectors*q[:,::-1]*[-1,1]).sum()
        bounds.append(float(np.hypot(a,b)))
    assert len(bounds)==64
    return dict(mark_ids=[5,6,8],vectors=vectors.tolist(),total_length=float(length),
                fixed=float(fixed),support_upper=float(max(bounds)),
                free_lower_m=float((fixed-max(bounds))/length),
                same_drawing_axes_lower_m=float((fixed-R*abs(vectors).sum())/length))


def witness(points,edge_gap):
    ax=rot(PHI)
    q=points@ax
    centers=np.stack([(q[:4].max(0)+q[:4].min(0))/2.,CENTER@ax])
    room=np.array([0]*4+[1]*4)
    parent=centers[room]
    centers2d=parent+np.clip(q-parent,-R+edge_gap,R-edge_gap)
    ground=centers2d@ax.T
    dist=np.linalg.norm(ground-points,axis=1)
    wall=R-np.max(abs(centers2d-parent))
    room_gap=max(abs(centers[0]-centers[1]))-SIDE
    # Independent check in ground coordinates, including the whole linear
    # path between the marks and the alternative centers. Its nearest
    # approach for a pair lies at a clamped stationary point.
    pair=[]
    for i,j in combinations(range(8),2):
        diff=points[i]-points[j]
        move=ground[i]-ground[j]-diff
        k=np.clip(-(move@diff)/(move@move),0,1) if move@move else 0.
        pair.append(float(np.linalg.norm(diff+k*move)))
    assert min(pair)>D and room_gap>0. and wall>=edge_gap-1.e-10 and max(dist)<D/2
    out=dict(aligned_angle_deg=float(np.degrees(PHI)),room_centers_m=(centers@ax.T).tolist(),
             axes_m=ground.tolist(),displacement_m=dist.tolist(),most_m=float(max(dist)),
             gap_between_roofs_projected_m=float(room_gap),minimum_edge_clearance_m=float(wall),
             minimal_axis_distance_along_linear_path_m=min(pair),
             nominal_mean_tilt_over_648_deg=float(np.degrees(np.arctan2(max(dist),648.))))
    return out


def main():
    path=HERE/'clearance_results.json'
    data=json.loads(path.read_text())
    assert data['script']==sha(HERE/'clearance.py') and data['plan']==test.PLAN
    points=(test.project(test.C,test.tips)-.5)*test.SIDE
    state=data['plane']
    np.testing.assert_allclose(state['points_m'],points,rtol=0,atol=1.e-9)
    # A bound for any division other than 1-4 against 5-8.
    rest=[]
    combinations_checked=0
    for i in range(1,255,2):
        sides=[]
        for mask in (i,255-i):
            rows=[k for k in range(8) if mask>>k&1]
            sides.append(test.square(points[rows])['size'])
        combinations_checked+=1
        if i!=15: rest.append((max(sides)-2*R)/2)
    prop=certificate(points)
    best=witness(points,0.)
    slack=witness(points,.01)
    lower=min(min(rest),prop['free_lower_m'])
    upper=best['most_m']
    assert combinations_checked==127 and 0.<=upper-lower<1.e-5 and 9.9625<lower<upper<9.9626
    scale=prop['fixed']/prop['total_length']
    support=prop['support_upper']/prop['total_length']
    report=dict(source=sha(path),script=sha(Path(__file__)),model='Plane, leader tips, two free square roofs, circular mouths',
        other_partitions_lower_m=min(rest),proof=prop,numerical_bounds_m=[float(lower),upper],
        best_example=best,one_cm_slack_example=slack,
        tolerance_cap_for_all_marks_m=D/2,
        margin_at_10m_m=float(D/2-upper),
        confidence='These are numerical inequalities on the plotted coordinates, not survey accuracy.',
        sensitivity=dict(necessary_extra_room_side_if_fixed_centers_m=state['best']['side_for_20m_m']-80.,
            minimum_horizontal_base_scaling_that_rules_out_10m=(10.+support)/scale,
            diameter_of_disks_centered_at_this_witness_that_cover_all_marks_m=2*upper),
        conclusion='The axes cannot all coincide with these leader tips. All eight marks can still lie in their disks. Both roofs can even be parallel. The small residual margin is below the precision of the illustration. This is a geometric example, not evidence of actual displacement, underground dimensions or openings.')
    print('bounds m',lower,upper,'slack m',slack['most_m'],'other splits',min(rest),'gap',best['gap_between_roofs_projected_m'])
    (HERE/'clearance_witness.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()

