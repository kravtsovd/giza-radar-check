"""How far can an alternate perspective reconcile the plan and the circles?

See termini_rescue_plan.json. The objective is to find a feasible alternative
and to describe the sensitivity to treating a whole ellipse as a target.
"""
# a fitted homography is a geometric counterexample, never independent confirmation.
import warnings
from scipy.optimize import linprog, OptimizeWarning
from termini import *

PLAN2=locked('termini_rescue_plan')
EXTRACT,EL,MAPS=unpack(HERE/'termini_transfer.json')
T=MAPS['affine']
INV=np.linalg.inv(T)
Q=top.project(top.C,top.tips)

def trial_orders():
    for columns in (range(4),range(3,-1,-1)):
        for k in (0,4):
            yield np.ravel([[i+k,i+4-k] for i in columns])

def corners(points):
    return np.column_stack([points,np.ones(len(points))])

def inequality(pos,axes,bounds):
    # Every row is h -> (n . h_01(x) - cap*h_2(x)) <= 0.
    normals=np.concatenate((axes,-bounds[...,None]),axis=2)
    return np.einsum('mki,mj->mkij',normals,corners(pos)).reshape(-1,9)

def solve(g,order,limit,scale=1.,n=32,inner=True):
    a=np.arange(n)*(2*np.pi/n)
    axes=np.column_stack([np.cos(a),np.sin(a)])
    fac=np.cos(np.pi/n) if inner else 1.
    axes1=np.broadcast_to(axes,(4,n,2))
    corner_constraints=inequality(U,axes1,DEEP[g]@axes.T+limit*fac)
    phi=EL[order,4]
    normalized=np.array([[np.cos(phi),np.sin(phi)],[-np.sin(phi),np.cos(phi)]]).transpose(2,0,1)
    normalized=normalized/EL[order,2:4,None]
    ax=np.einsum('ki,mij->mkj',axes,normalized)
    axes2=np.einsum('mki,ij->mkj',ax,INV[:2,:2])
    ell_constraints=inequality(Q,axes2,np.einsum('mki,mi->mk',ax,EL[order,:2]-INV[:2,2])+scale*fac)
    z=np.zeros((4,9))
    z[:,6:9]=corners(U)
    A=np.vstack([corner_constraints,ell_constraints,-z,z])
    b=np.r_[np.zeros(len(A)-8),-np.full(4,.025),np.full(4,3.925)]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
        result=linprog(np.zeros(9),A,b,z.mean(0,keepdims=True),np.ones(1),
            bounds=(None,None),method='highs',options=dict(threads=1,primal_feasibility_tolerance=1.e-8))
    if not result.success:
        if result.status==2:return None
        raise ValueError(result.message)
    m=result.x.reshape(3,3)
    delta=project(m,U)-DEEP[g]
    rect=project(m,U)
    norms=ellipse_norm(inverse(T,project(m,Q)),EL)[ROWS,order]
    disp=np.linalg.norm(delta,axis=1)
    det=np.linalg.det(m)
    actual=project(m,Q)
    assert abs(det)>1.e-5 and np.all(corners(U)@m[2]>.024)
    assert norms.max()<=scale*(1. if inner else 1/np.cos(np.pi/n))+1.e-6
    assert disp.max()<=limit*(1. if inner else 1/np.cos(np.pi/n))+1.e-5
    return dict(input_limit_px=limit,order_1_to_8=order+1,symmetry=g,inner=inner,ellipse_scale=scale,
                projection=m,determinant=det,changed_wireframe=rect,per_corner_px=disp,
                max_drawn_displacement_px=disp.max(),corner_shifts_px=delta,den=corners(U)@m[2],
                predictions_screen_px=actual,ellipse_radii=norms,
                center_distances_px=np.linalg.norm(actual-project(T,EL[order,:2]),axis=1))

def search(scale):
    limit=130.
    feasible=[]
    for g in SYMS:
        for order in trial_orders():
            if solve(g,order,limit,scale,n=16,inner=False):
                feasible.append((g,order))
    if not feasible:return dict(witness=None,conditional_on_limit_px=limit)
    def minimum(g,order,inner):
        high=limit
        low=0.
        record=solve(g,order,high,scale,n=64,inner=inner)
        if not record:return (limit,None)
        for _ in range(14):
            mid=(low+high)/2
            val=solve(g,order,mid,scale,n=64,inner=inner)
            if val:
                high=mid
                record=val
            else:low=mid
        return low,record
    test=[minimum(g,o,False) for g,o in feasible]
    minimal=min(r[0] for r in test)
    eligible=[t for t in test if t[1] is not None and t[0]<minimal+8.]
    upper=[]
    for lo,item in eligible:
        g=item['symmetry']
        order=item['order_1_to_8']-1
        _,hit=minimum(g,order,True)
        if hit is not None:upper.append(hit)
    return dict(witness=min(upper,key=lambda v:v['max_drawn_displacement_px']) if upper else None,
                feasible_screening_pairs=len(feasible),outer_lower_bound_within_set_px=minimal)

def main():
    report={}
    for s in (1.,.75,.5,.25):
        r=search(s)
        report[str(s)]=r
        w=r['witness']
        print(s, r.get('feasible_screening_pairs',0),r.get('outer_lower_bound_within_set_px'),
              (w['max_drawn_displacement_px'],w['per_corner_px'],w['ellipse_radii'],w['order_1_to_8']) if w else '-')
    return dict(source=digest(Path(__file__)),plan=digest(HERE/'termini_rescue_plan.json'),
            treatment='Use four orders preserving the apparent two-row sequence up to row and column reversal. Each can take any of the eight orientations. Fit one perspective map, normalized to unit mean denominator with each corner denominator >= 0.025. Test containment with regular polygons, outer and inner. The outer bound concerns only the listed order and projection family. The inner witness is read back in the original elliptic coordinates. If no witness is reported, other assignments or other camera models remain open.',
            fits=report)

if __name__=='__main__':save(HERE/'termini_rescue.json',main())
