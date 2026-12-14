"""Physical tolerances needed for interpreting the four printed vertical guides.
Input coordinates are image readings, never measured geology. See khafre_book_plan.json.
"""
from pathlib import Path
import hashlib, json, sys
import numpy as np
from PIL import Image
from itertools import product
from khafre_book import HERE,X,MODELS,R,SIDE,GUIDES,read


def ends(path):
    inputs=json.loads((HERE/'lateral32/points.json').read_bytes())
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    assert h==inputs['frames']['3460']['sha256']
    d=np.array(Image.open(path).convert('RGB'),float)
    # The right and left versions differ by an integer registration and added ink.
    z=np.linalg.norm(d[:,855:1165]-d[:,348:658],axis=2)
    out={}
    for t in (60,80,100):
        limits=[]
        for k in np.rint(X).astype(int)-855:
            col=z[112:944,k-1:k+2].mean(axis=1)
            ys=np.flatnonzero(col>t)+112
            limits.append([ys[0],ys[-1]])
        length=np.diff(limits,axis=1).ravel()
        out[t]=dict(y=limits,length=length,ratio=length[-1]/length[0])
    l=out[80]['length']
    # Project equal horizontal steps. r = predicted scale at fourth vs first column.
    def perspective(u):
        a,b,c,d=u
        return [(d-b)/(2*(b-a)),2*(d-c)/(c-a)]
    r=np.array([perspective(X+v) for v in product((-2.,2.),repeat=4)])
    return dict(sha256=h,limits=out,endpoint_jitter_px=6,
                last_over_first_with_jitter=[(l[-1]-12)/(l[0]+12),(l[-1]+12)/(l[0]-12)],
                projection_scale_from_second_and_third=perspective(X),
                necessary_projection_range_with_2px_column_error=[r.min(axis=0).max(),r.max(axis=0).min()])


def tolerance(x,n=4096):
    # Solve in the inverse direction. For each angle, projected values y are sorted.
    # To cover every value with tolerance e, all pairs i,j require
    # dy-2e <= k*dx <= dy+2e, where k>=0 converts screen pixels to plan units.
    # Thus duplicates cost dy/2. Other pairs define intervals of feasible k.
    # A common k exists iff the largest lower bound is <= the smallest upper.
    # Take their pairwise differences to solve for the least feasible e.
    u=x-x.mean(axis=0)
    phis=np.arange(n)*(2*np.pi/n)
    y=np.sort(np.cos(phis)[:,None]*u[:,0]+np.sin(phis)[:,None]*u[:,1],axis=1)
    a,b=np.triu_indices(8,1)
    dx=np.repeat(X,2)[b]-np.repeat(X,2)[a]
    dy=y[:,b]-y[:,a]
    cost=np.max(dy[:,dx==0],axis=1)/2
    p=dy[:,dx>0]
    h=dx[dx>0]
    for row,col in zip(p.T,h):
        cost=np.maximum(cost,np.max((row[:,None]*h-p*col)/(2*(h+col)),axis=1))
    j=cost.argmin()
    e=cost[j]
    lo=max(0,((p[j]-2*e)/h).max())
    hi=((p[j]+2*e)/h).min()
    assert hi+1e-10>=lo
    d=y[j]-lo*np.repeat(X,2)
    assert abs((d.max()-d.min())/2-e)<1e-8
    # Rotating by half a grid step moves any projection by at most radius*pi/n.
    # Sorting is non-expansive for the maximum component norm.
    bound=np.max(np.linalg.norm(u,axis=1))*np.pi/n
    return dict(angle_sample_count=n,worst_angular_rounding=bound,
                minimum_max_motion_in_sides=[max(e-bound,0),e],
                equivalent_m_if_on_ground=[max(0,e-bound)*SIDE,e*SIDE],
                direction_degrees=phis[j]*180/np.pi,
                implied_m_per_bar_with_this_fit=lo*SIDE*GUIDES['ruler_span_screen_px'])


if __name__=='__main__':
    xy,_=read(R['corners'],R['caps'])
    probe=tolerance(np.repeat(np.c_[X,np.zeros(4)],2,axis=0))
    assert probe['minimum_max_motion_in_sides'][1]<1e-10
    out=dict(ink=ends(Path(sys.argv[1])),
             interpretation='If the marks were the same four equal-length verticals, equally spaced in plan, perspective with verticals parallel in the image would require the same distance-dependent scale. Their near-equal drawn lengths violate that joint model. Editorial guides need not obey this relation.',
             sensitivity='Alternative linear projection of eight marks onto repeated columns. Minimum allowed plan motion per mark, any direction, scale and translation, holding guide x positions fixed. Cap measurements are conditional, and plan registration and orientation remain open.',
             displacement={k:tolerance(x) for k,x in dict(MODELS,book=xy).items()})
    print(json.dumps(out,default=lambda a:a.tolist(),allow_nan=False,indent=2))

