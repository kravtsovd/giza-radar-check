"""Compare the public book preview with the wire and marker readings, without inferring a survey.
The marks and links are in khafre_book_plan.json. These calculations need no video files.
"""
from pathlib import Path
from itertools import product
import json, hashlib
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog, OptimizeWarning
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads.*',category=OptimizeWarning)
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent
FILES=['khafre_book_plan.json','khafre_views.json','../khafre/protocol.json','lateral32/geometry.json']
P,V,K,G=[json.loads((HERE/f).read_bytes()) for f in FILES]
HASH={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in FILES}
assert HASH[FILES[0]]=='2317939dd8193481459cab68e059b66629d5e67d2aec01f9c4709de2ad775131'
R=P['readout']
C=V['drawing']['contacts']
SIDE=C['side_m']
MODELS={'march':np.array(K['coordinates']['unit_square_uv'])-.5,
        'rim':np.array(C['rim']['wire_uv']),'lift':np.array(C['center']['wire_uv']),
        'rim_on_map':np.array(C['rim']['contacts'])/SIDE}
GUIDES=G['panes']['3460_b']
X=np.array(GUIDES['guide_centres_x'])
SQUARE=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])


def rectify(corners,xy):
    # Four point projective rectification. No cap, apex or observed target is used here.
    a=[]
    for (u,v),(x,y) in zip(corners,SQUARE):
        a.extend([[u,v,1,0,0,0,-x*u,-x*v],[0,0,0,u,v,1,-y*u,-y*v]])
    h=np.r_[np.linalg.solve(a,SQUARE.ravel()),1].reshape(3,3)
    pts=np.c_[xy,np.ones(len(xy))]@h.T
    return pts[:,:2]/pts[:,2:]


def stats(xy):
    mat=xy.reshape(4,2,2)
    width=np.linalg.norm(mat[:,0]-mat[:,1],axis=-1)
    spacing=np.linalg.norm(np.diff(mat,axis=0),axis=-1)
    return dict(width=width,spacing=spacing,ratio=width.mean()/spacing.mean(),
                apparent_center=xy.mean(axis=0),sides_across=np.linalg.norm(mat[-1]-mat[0],axis=-1))


def bases(src):
    # Apply the eight symmetries to coordinates AND to the endpoint indexing.
    for flip,first,second in product((False,True),(1,-1),(1,-1)):
        x=(src[:,::-1] if flip else src)*[first,second]
        m=x.reshape(4,2,2)
        if m[-1,:,0].mean()<m[0,:,0].mean():m=m[::-1]
        if m[:,1,1].mean()<m[:,0,1].mean():m=m[:,::-1]
        yield ('vu' if flip else 'uv')+('+' if first==1 else '-')+('+' if second==1 else '-'),m.reshape(8,2)


def compare(xy,apex,src,extra=True):
    best={}
    dst=xy-xy.mean(axis=0)
    for code,x in bases(src):
        def get(label,y,**info):
            residual=np.linalg.norm(xy-y,axis=1)
            rms=np.sqrt((residual**2).mean())
            if label not in best or best[label]['rms']>rms:
                best[label]=dict(sym=code,rms=rms,max=residual.max(),rms_m_if_on_ground=rms*SIDE,**info)
        xc=x-x.mean(axis=0)
        scale=max(0,(xc*dst).sum()/(xc**2).sum())
        offset=xy.mean(axis=0)-scale*x.mean(axis=0)
        get('fixed',x)
        get('centered',xc+xy.mean(axis=0))
        get('uniform',scale*x+offset,scale=scale,offset=offset)
        if extra:
            # On a horizontal plane in one pinhole camera, rectification of the ground
            # changes XY to s*XY + c*apex. A free 2D offset is a relaxation of this.
            mat=np.column_stack([x.ravel(),np.tile(apex,len(x))])
            s,c=np.linalg.lstsq(mat,xy.ravel(),rcond=None)[0]
            if s>0 and abs(c)>1e-8:
                sh=1+(s-1)/c
                if sh>0:
                    get('apex_parallel',s*x+c*apex,scale=s,c=c,scale_at_apex=sh,
                        height_if_vertical_in_apex_heights=(s+c-1)/s)
            for name,y in [('fixed_free',x),('centered_free',xc+xy.mean(axis=0))]:
                ii,jj=linear_sum_assignment(cdist(xy,y)**2)
                assert (ii==np.arange(8)).all()
                get(name,y[jj],permutation=jj)
    return best


def guides(xy):
    # For a scalar projection, pairing sorted coordinates to sorted labels minimizes
    # every maximum absolute error. Order changes only at perpendiculars to differences.
    n=len(xy)
    labels=np.repeat(X,n//4)
    ii,jj=np.triu_indices(n,k=1)
    d=xy[ii]-xy[jj]
    a=np.arctan2(d[:,1],d[:,0])+np.pi/2
    knots=np.unique(np.remainder(np.r_[a,a+np.pi],2*np.pi))
    dirs=(knots+np.r_[knots[1:],knots[0]+2*np.pi])/2
    orders=set(tuple(np.argsort(xy@[np.cos(phi),np.sin(phi)])) for phi in dirs)
    vals=[]
    for order in sorted(orders):
        t=np.array(order)
        A=np.c_[xy[t],np.ones(n)]
        # No orientation constraint is needed within one assignment. Even a change
        # in order is a feasible match, so the minimum over this set remains exact.
        fit=linprog([0,0,0,1],A_ub=np.c_[np.r_[A,-A],-np.ones(2*n)],b_ub=np.r_[labels,-labels],
                    bounds=[(None,None)]*3+[(0,None)],method='highs',options={'threads':1})
        assert fit.success
        u=fit.x[:3]
        pred=(np.c_[xy,np.ones(n)]@u)
        err=max(abs(np.sort(pred)-labels))
        vals.append(dict(worst_px=err,order=np.argsort(pred),scale_px_per_side=np.linalg.norm(u[:2]),
                         implied_bar_m=SIDE*GUIDES['ruler_span_screen_px']/np.linalg.norm(u[:2]),
                         projected_px=pred))
    best=min(vals,key=lambda q:q['worst_px'])
    best['orders']=len(orders)
    return best


def guide_set(x):
    return {k:guides(y) for k,y in [
        ('all_twice',x),('first_row',x[::2]),('second_row',x[1::2]),('pair_means',x.reshape(4,2,2).mean(axis=1))]}


def cross(x):
    return (x[2]-x[0])*(x[3]-x[1])/((x[3]-x[0])*(x[2]-x[1]))


def projection(x):
    # A 1D projectivity has three degrees of freedom. Each fit holds one guide out.
    i=np.arange(4.)
    def estimate(x,k):
        use=i!=k
        a,b,c=np.linalg.solve(np.c_[np.ones(4),i,-i*x][use],x[use])
        return (a+b*k)/(1+c*k)-x[k],(1+3*c)**-1
    out=[estimate(x,k) for k in range(4)]
    return dict(value=cross(x),equal_steps_projective=cross(i),
                reading_pm_2px_at_corners=extent([cross(x+q) for q in product((-2,2),repeat=4)]),
                held_residual_px=[z[0] for z in out],fourth_to_first_vertical_scale_if_perspective=[z[1] for z in out],
                affine_equal_steps=guides(np.c_[i,np.zeros(4)]/3))


def extent(x):
    return np.min(x,axis=0),np.max(x,axis=0)

def read(corners,caps):
    xy=rectify(corners,np.vstack([caps,R['apex']]))
    return xy[:-1],xy[-1]


def sensitivity():
    rng=np.random.default_rng(R['seed'])
    out=[]
    def move(field):
        width=R['jitter_zoom_px'][field]
        x=np.array(R[field])
        return x+rng.uniform(-width,width,x.shape)
    def simulate(corners,caps):
        x,apex=read(corners,caps)
        scores={k:compare(x,apex,v,False) for k,v in MODELS.items()}
        d={k+'_'+name:v[name]['rms'] for k,v in scores.items() for name in v}
        d['ratio']=stats(x)['ratio']
        return d
    for i in range(R['draws']):out.append(simulate(move('corners'),move('caps')))
    return dict(pick_stress_extrema={k:extent([d[k] for d in out]) for k in out[0]},
                inset_first_pair=simulate(R['corners'],R['alternative_inset_left']+R['caps'][2:]),
                rim_beats_march={m:sum(d['rim_'+m]<d['march_'+m] for d in out) for m in ['fixed','centered','uniform']})


def main():
    x,apex=read(R['corners'],R['caps'])
    assert np.allclose(rectify(R['corners'],R['corners']),SQUARE)
    assert abs(cross(np.arange(4.))-4/3)<1e-12
    assert guides(np.c_[X,np.zeros(4)])['worst_px']<1e-6
    out=dict(hashes=HASH,units='Coordinates and distances in base sides. Apparent meters conditional on the wire square. Guides use native 1920x1080 image pixels.',
           meaning='A cap is not the base contact. Neither the assigned location nor the physical scale of this explanatory rendering is established by this comparison. Pick stress is not a confidence interval.',
           caps=x,apex=apex,cap_layout=stats(x),side_layouts={k:stats(v) for k,v in MODELS.items()},
           fits={k:compare(x,apex,v) for k,v in MODELS.items()},sensitivity=sensitivity(),
           guides=projection(X),projected_layouts={k:guide_set(v) for k,v in dict(MODELS,book=x).items()})
    print(json.dumps(out,default=lambda a:a.tolist(),allow_nan=False,indent=2))


if __name__=='__main__':
    main()

