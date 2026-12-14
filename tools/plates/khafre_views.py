"""Two projected Malta poses, several recordings. A projection is not a survey.
Sources: khafre_views_plan.json, khafre_views_marks.json. Image coordinates are hand readings.
Outputs use decoded image pixels and a separate 1280-wide equivalent for comparison.
"""
from pathlib import Path
import numpy as np
import json, hashlib
from argparse import ArgumentParser
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
HERE=Path(__file__).resolve().parent
MARKS=json.loads((HERE/'khafre_views_marks.json').read_bytes())
RULE=HERE/'khafre_views_plan.json'
assert hashlib.sha256(RULE.read_bytes()).hexdigest()==MARKS['plan_sha256']
PLAN=json.loads(RULE.read_bytes())
ORDER=MARKS['order']
WIDTH=np.array(MARKS['screen_width_lower_bound_px'])
standard=1280/WIDTH

def hp(x):
    x=np.array(x)
    return np.concatenate((x,np.ones((*x.shape[:-1],1))),-1)


def un(x):
    return x[...,:-1]/x[...,[-1]]


def warp(p,H):
    return un(hp(p)@H.T)


def norm(x):
    return np.linalg.norm(x,axis=-1)


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def center(x):
    scale=np.sqrt(2.)/np.mean(norm(x-x.mean(axis=0)))
    return np.array([[scale,0,0],[0,scale,0],[0,0,1.]])@np.array([[1.,0,-x[:,0].mean()],[0,1,-x[:,1].mean()],[0,0,1]])


def fit(A,B):
    # normalize both views before the algebraic seed and optimize error in destination pixels.
    assert len(A)==len(B) and len(B)>=4
    u,v=center(A),center(B)
    x=hp(warp(A,u))
    y=warp(B,v)
    m=np.concatenate((np.einsum('ji,ab->jaib',x,np.eye(2)).transpose(0,1,3,2).reshape(-1,2,6),-y[:,:,None]*x[:,None,:]),axis=2)
    init=np.linalg.svd(m.reshape(-1,9),full_matrices=len(x)==4)[2][-1]
    seed=init[:-1]/init[-1]
    def pred(z):return un(x@np.r_[z,1].reshape(3,3).T)
    def jac(z):
        d=x@np.r_[z[-2:],1.]
        a=x/d[:,None]
        j=np.zeros((len(x),2,8))
        j[:,0,:3]=a
        j[:,1,3:6]=a
        j[:,:,6:]=-pred(z)[:,:,None]*a[:,None,:2]
        return j.reshape(-1,8)
    opt=least_squares(lambda z:(y-pred(z)).ravel(),seed,jac=jac,method='lm',ftol=1.e-12,xtol=1.e-12)
    H=np.linalg.inv(v)@np.r_[opt.x,1.].reshape(3,3)@u
    return H/H[2,2]


def array(rows):
    return np.array([[p if p is not None else [np.nan,np.nan] for p in values] for values in rows.values()],float).transpose(1,0,2)


def checks(data):
    ground=data['ground']
    names=np.array(list(ground))
    a=array(ground)
    tips=array(data['tips'])
    results={}
    matrices={}
    for i,j in [(0,1),(2,3),(0,2),(1,3),(1,0),(3,2),(2,0),(3,1)]:
        key=ORDER[i]+'_'+ORDER[j]
        ok=np.isfinite(a[[i,j]]).all(axis=(0,2))
        A,B=a[i,ok],a[j,ok]
        n=names[ok]
        h=fit(A,B)
        matrices[key]=h
        e=warp(A,h)-B
        loo=[]
        for ix in range(len(A)):
            keep=np.arange(len(A))!=ix
            loo.append(warp(A[ix],fit(A[keep],B[keep]))-B[ix])
        err=norm(loo)
        d=norm(warp(tips[i],h)-tips[j])
        extra={}
        for group in ('icons_and_texture','m','k','u'):
            test=np.array(['_' in name and (len(name.split('_')[0])>1 if group=='icons_and_texture' else name.startswith(group+'_')) for name in n])
            train=~test
            if train.sum()<4:continue
            residuals=norm(warp(A[test],fit(A[train],B[train]))-B[test])
            extra[group]=dict(n=int(test.sum()),rms_at_1280=rms(residuals)*standard[j],errors_px=residuals)
        results[key]=dict(names=n.tolist(),H=h,fit_px=norm(e),held_out_px=err,held_out_rms_px=rms(err),
                             held_out_rms_at_1280=rms(err)*standard[j],max_at_1280=err.max()*standard[j],
                             width_lower_bound=WIDTH[j],held_percent=100*rms(err)/WIDTH[j],
                             worst=str(n[err.argmax()]),apex_error_at_1280=d*standard[j],without=extra,
                             retained=bool(len(n)>=8 and rms(err)<=WIDTH[j]*.01))
    chain=matrices['b1_b4']@matrices['a1_b1']@matrices['a4_a1']
    alternate=norm(warp(a[0],chain)-a[1])*standard[1]
    return results,dict(via_other_camera_at_1280=alternate,rms_at_1280=rms(alternate),
                        met=bool(all(v['retained'] for v in results.values()) and rms(alternate)<=12.8))


def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))

# A single tip fixes a vertical *at one depth*.
# It cannot fix its projective denominator. Use the long axes for this extra constraint.
VERT=json.loads((HERE/'khafre_vertical_marks.json').read_bytes())
G=np.array(VERT['texture']['frame_xy_to_en_homography'])
OLDER=json.loads((HERE.parent/'khafre'/'protocol.json').read_bytes())['coordinates']['unit_square_uv']
GROUND=array(MARKS['ground'])[:2]
INDEX={n:i for i,n in enumerate(MARKS['ground'])}
TIPS=array(MARKS['tips'])[:2]
SIDES=np.array(list(VERT['lines'].values()),float).transpose(1,0,2).reshape(2,-1,2,2)
CORNERS=array(VERT['corners'])
MINUS=np.diag([-1,1])


def anchor(A,G):
    K=warp(A[[INDEX['k_fl'],INDEX['k_rr']]],G).mean(0)
    t=np.eye(3)
    t[:2,-1]=-K
    j=np.linalg.inv(t@G)
    return j/j[2,2],K


def slope(C,T,lines,control):
    a,b=lines[:,0],lines[:,1]
    u=hp(a)
    v=hp(b)
    l=np.cross(u,v)
    r,s=l@C,l@T
    def miss(w):
        q=T*w-C
        d=q[:2]-a*q[2]
        return (w*s-r)/np.maximum(1.,norm(d))
    # One-dimensional Gauss-Newton update. Use a fixed seed because the unconstrained vanishing point may be at infinity.
    w=1.
    for _ in range(12):
        m=miss(w)[control]
        jac=((miss(w+1.e-6)-miss(w-1.e-6))/2.e-6)[control]
        step=-(jac@m)/(jac@jac)
        w+=np.clip(step,-.08,.08)
        if abs(step)<1e-10:break
    return w,T*w-C,miss(w),r/s


def projection(G,H,A,tips,lines,control):
    J,origin=anchor(A,G)
    h=H@J
    j=np.stack([J,h/h[2,2]])
    out=[]
    P=[]
    for i in range(2):
        C=j[i,:,2]
        T=hp(tips[i,1])
        w,q,r,s=slope(C,T,lines[i],control)
        P.append(np.column_stack((j[i,:,:2],q,C)))
        out.append(dict(w=w,q=q,axis_miss_px=r,axis_rms_px=rms(r),individual_w=s))
    return np.stack(P),origin,out


def cast(P,d):
    val=np.einsum('kij,lj->kli',P,hp(d))
    return un(val)


def tri(P,points):
    # Stereo triangulation plus image-space iterations. Return the error even on poorly matched points.
    M=(P[:,None,:2]-points[...,None]*P[:,None,2:]).transpose(1,0,2,3)
    A=M.reshape(-1,4,4)
    x=-(np.linalg.pinv(A[:,:,:3])@A[:,:,3:])[:,:,0]
    for _ in range(6):
        den=np.einsum('kij,lj->kli',P[:,2:3,:],hp(x))
        y=cast(P,x)
        jac=(P[:,None,:2,:3]-y[...,None]*P[:,None,2:,:3])/den[...,None]
        step=(np.linalg.pinv(jac.transpose(1,0,2,3).reshape(-1,4,3))@(points-y).transpose(1,0,2).reshape(-1,4,1))[:,:,0]
        x+=step
        if np.max(norm(step))<1.e-8:break
    return x,cast(P,x)-points


def evaluate(G,H,A,tips,lines,corners,control=slice(None)):
    P,origin,fit0=projection(G,H,A,tips,lines,control)
    names=list(MARKS['tips'])+list(VERT['lines'])+list(VERT['corners'])
    points=np.concatenate((tips,lines[:,:,1],corners),axis=1)
    x,residual=tri(P,points)
    xi={n:p for n,p in zip(names,x)}
    positions={n:dict(e_n_rel_to_k=z[:2],rise_in_k_units=z[2],miss_by_view_px=norm(r),residual_px=r) for n,z,r in zip(names,x,residual.transpose(1,0,2))}
    dims={}
    for n in ['22','27','28']:
        u,v,w,e=[xi[n+d] for d in ['TL','TR','BL','BR']]
        dims[n]=dict(top_width=norm(v[:2]-u[:2]),base_width=norm(e[:2]-w[:2]),
                     left_down=u[2]-w[2],right_down=v[2]-e[2],
                     horizontal_shift_down_left=norm(u[:2]-w[:2]),horizontal_shift_down_right=norm(v[:2]-e[:2]),
                     top_depth=-.5*(u[2]+v[2]),bottom_depth=-.5*(w[2]+e[2]))
    dims['21']=dict(top_depth=-xi['21TR'][2],bottom_depth=-xi['21BR'][2])
    for k,a,b in [('27','TRback','TR'),('28','TRback','TR'),('22','BRback','BR')]:
        dims[k]['side']=norm((xi[k+a]-xi[k+b])[:2])
    for n in ['green','pale']:
        dims[n]=dict(base_width=norm((xi[n+'BL']-xi[n+'BR'])[:2]),bottom_depth=-.5*(xi[n+'BL']+xi[n+'BR'])[2])
    shafts={}
    for n,o in [('m','27'),('k','22')]:
        p,q=xi[n+'L'],xi[n+'F']
        shafts[n]=dict(front_span=norm((p-q)[:2]),projected_top_depth=-.5*(p+q)[2],
                       center_front_rel_to_box=((p+q)-(xi[o+'TL']+xi[o+'TR']))[:2]/2)
    corners=xi['kF']-xi['kL']
    shafts['k']['second_step']=norm((xi['kNext']-xi['kF'])[:2])
    shafts['k']['second_angle_deg']=np.degrees(np.arccos(np.clip(np.dot(corners[:2],(xi['kNext']-xi['kF'])[:2])/shafts['k']['second_step']/shafts['k']['front_span'],-1.,1.)))
    ground=warp(A,G)-origin
    wire={}
    for n in ('m','k','u'):
        a,b=ground[INDEX[n+'_fl']],ground[INDEX[n+'_fr']]
        if n=='u':ct=(a+b)/2+np.array([a[1]-b[1],b[0]-a[0]])/2
        else:ct=(a+ground[INDEX[n+'_rr']])/2
        wire[n]=dict(base_front=norm(a-b),center=ct,apex_rise=xi[n][2],
                     tip_offset_from_center=norm(xi[n][:2]-ct),
                     center_method='assume square from front edge' if n=='u' else 'diagonal')
    return dict(projection=P,origin_en=origin,vertical=fit0,positions=positions,
                rms_pixel_at_1280=rms(norm(residual)*standard[:2,None]),pyramids=wire,blocks=dims,shafts=shafts)



REPEAT=json.loads((HERE/'khafre_repeat.json').read_bytes())
UNITY=HERE/'khafre_unity.json'
assert hashlib.sha256(UNITY.read_bytes()).hexdigest()=='76a7aae361d406e3a17c165ab51d21596cae049a993ade1648943e2f1a5e6939'
U=json.loads(UNITY.read_bytes())
TEX=json.loads((HERE/'khafre_texture.json').read_bytes())
CONDITION=np.array([0,1,2,6])


def texfit(skip=''):
    rows=[r for r in TEX['control_points'] if r['use']!='rejected']
    ix=np.array([r['use']=='fit' and r['sector']!=skip for r in rows])
    pts=np.array([r['frame_xy'] for r in rows])
    ref=TEX['optical_reference']
    box=ref['extent']
    native=np.array([r['optical_native_xy'] for r in rows])
    delta=np.array([(box['xmax']-box['xmin'])/ref['width'],(box['ymin']-box['ymax'])/ref['height']])
    ll=np.array([box['xmin'],box['ymax']])+(native+.5)*delta
    dest=(ll-np.array(TEX['origin_lon_lat']))*np.array(TEX['metres_per_degree_lon_lat'])
    en=np.array([r['optical_en_m'] for r in rows])
    assert np.max(np.abs(dest-en))<.00002
    sd=np.array([r['pick_uncertainty_m'] for r in rows])
    src=pts[ix]
    A=np.diag([*list(1/src.std(axis=0)),1.])
    A[:2,2]=-src.mean(axis=0)/src.std(axis=0)
    a=warp(src,A)
    init=fit(a,en[ix]).ravel()[:-1]
    def mat(p):return np.r_[p,1.].reshape(3,3)
    def fun(p):return ((warp(a,mat(p))-en[ix])/sd[ix,None]).ravel()
    H=mat(least_squares(fun,init,loss='soft_l1',f_scale=1.5).x)@A
    H/=H[2,2]
    e=norm(warp(pts,H)-en)
    if not skip:assert np.max(np.abs(warp(pts,H)-warp(pts,G)))<.003
    return H,dict(ids=[r['id'] for r in rows],errors=e,fit=rms(e[ix]),check=rms(e[~ix]),worst=e[~ix].max(),n_check=int(sum(~ix)))


def dlt(A,B):
    u,v=center(A),center(B)
    x=hp(warp(A,u))
    y=warp(B,v)
    m=np.zeros((len(B),2,9))
    m[:,0,:3]=x
    m[:,1,3:6]=x
    m[:,:,6:9]=-x[:,None,:]*y[:,:,None]
    h=np.linalg.inv(v)@np.linalg.svd(m.reshape(-1,9))[2][-1].reshape(3,3)@u
    return h/h[2,2]


def unity():
    rows=U['ground']
    both=array({r['id']:[r['a2'],r['b2']] for r in rows})
    ix=np.array([r['tier']=='primary' for r in rows])
    groups=np.array([r['group'] for r in rows])
    summary=[]
    for a,b in (both,both[::-1]):
        H=dlt(a[ix],b[ix])
        loo=[]
        for i in np.where(ix)[0]:
            keep=ix&(np.arange(len(a))!=i)
            loo.append(norm(warp(a[i],dlt(a[keep],b[keep]))-b[i]))
        omit={}
        for g in sorted(set(groups[ix])):
            test=ix&(groups==g)
            keep=ix&~test
            if sum(keep)>=4:omit[g]=norm(warp(a[test],dlt(a[keep],b[keep]))-b[test])
        summary.append(dict(loo_px=loo,loo_rms_px=rms(loo),loo_median_px=np.median(loo),
                            matched_ids=[r['id'] for r in rows],miss_px=norm(warp(a,H)-b),group_out=omit,H=H))
    return summary


def other_camera(key,H4,results,u):
    if key=='k4':
        A=GROUND[0]
        F=G
        H=H4
        tips=TIPS
        sid=SIDES[:,CONDITION]
        corners=CORNERS[:,:4]
    elif key=='k1':
        A=array(MARKS['ground'])[2]
        F=G@results['a1_a4']['H']
        H=results['a1_b1']['H']
        tips=array(MARKS['tips'])[2:]
    elif key=='k2':
        M=REPEAT[key]['matches']
        rows=[r for r in U['ground'] if r['id'] in M]
        lookup={M[r['id']]:r for r in rows}
        A=np.array([lookup[k]['a2'] if k in lookup else [np.nan,np.nan] for k in MARKS['ground']])
        ok=np.isfinite(A).all(axis=1)
        F=G@fit(A[ok],GROUND[0,ok])
        H=u[0]['H']
        tips=array({r['id']:[r['a2'],r['b2']] for r in U['off_plane'][:3]})
    if key!='k4':
        sid=np.array(list(REPEAT[key]['lines'].values()),float).transpose(1,0,2).reshape(2,-1,2,2)
        corners=array(REPEAT[key]['box22'])
    P,origin,v=projection(F,H,A,tips,sid,slice(None))
    keep=np.isfinite(corners).all(axis=(0,2))
    xyz,miss=tri(P,corners[:,keep])
    d=np.full(4,np.nan)
    d[keep]=-xyz[:,2]
    return dict(depth_units_by_corner={n:float(di) for n,di in zip(['TL','TR','BL','BR'],d) if np.isfinite(di)},
                depth_top=np.nanmean(d[:2]),depth_bottom=np.nanmean(d[2:]),left_ratio=d[0]/(d[2]-d[0]),residual_px=norm(miss),
                mean_miss_px=rms(norm(miss)),projection=P,vertical=v)


# Four parallel levels have a projective invariant even if the drawing has an unknown vertical scale.
def invariant(d,b):return (b-d)/(b*(1.+d))


def summary22(P,corners):
    xyz,r=tri(P,corners[:,:4])
    d,b=-xyz[:,2].reshape(2,2).mean(axis=1)
    return dict(roof=d,base=b,height=b-d,depth_over_height=d/(b-d),cross_complement=invariant(d,b),
                left=invariant(-xyz[0,2],-xyz[2,2]),right=invariant(-xyz[1,2],-xyz[3,2]),
                width=norm(xyz[0,:2]-xyz[1,:2]),miss_at_1280=rms(norm(r)*standard[:2,None]))


def proposals():
    from itertools import product
    cases={}
    for mode,f in [('roof',0.),('center',.5),('bottom',1.)]:
        ranges=[]
        for r,h,m in product([.95,1.,1.05],repeat=3):
            depth=648*r
            height=80*h
            tip=137*m
            d=(depth-f*height)/tip
            b=d+height/tip
            ranges.append([d,b,invariant(d,b),d/(b-d)])
        ar=np.array(ranges)
        cases[mode]=dict(axes=['roof','base','cross_complement','ratio'],nominal=ar[13],low=ar.min(0),high=ar.max(0))
    return cases


def perturb():
    # Each reading has independent bounded jitter in both coordinates. Quantiles describe this stress run only.
    rng=np.random.default_rng(321806)
    def j(x):
        return x+rng.uniform(-1,1,x.shape)*(3./standard[:2]).reshape((2,)+(1,)*(x.ndim-1))
    rows=[]
    for k in range(256):
        AB,t,L,B=j(GROUND),j(TIPS),j(SIDES),j(CORNERS[:,:4])
        H=fit(*AB)
        P,o,w=projection(G,H,AB[0],t,L,slice(None))
        rows.append(summary22(P,B))
    return dict(rule='Independent uniform perturbation of each coordinate in both 4K frames. Plus or minus 3 screen pixels at width 1280. Registration of the ground photograph held fixed. Not confidence intervals.',n=len(rows),seed=321806,
                q=[0,.05,.5,.95,1],values={k:np.quantile([r[k] for r in rows],[0,.05,.5,.95,1]) for k in rows[0]})


def sensitivity(results):
    H=results['a4_b4']['H']
    def read(h=H,g=G,channel=slice(None)):
        P,_,w=projection(g,h,GROUND[0],TIPS,SIDES,channel)
        return summary22(P,CORNERS)
    bypoint={}
    for k,i in INDEX.items():
        keep=np.arange(len(INDEX))!=i
        bypoint[k]=read(fit(*GROUND[:,keep]))
    tex={}
    for sector in sorted(set(r['sector'] for r in TEX['control_points'] if r['use']=='fit')):
        f,z=texfit(sector)
        tex[sector]=read(g=f)
    aggregate={}
    for name,keep in [('omit_icons',[i for k,i in INDEX.items() if 'icon' not in k]),
                      ('pyramids_only',[i for k,i in INDEX.items() if len(k.split('_')[0])==1]),
                      ('no_pyramids',[i for k,i in INDEX.items() if len(k.split('_')[0])>1])]:
        aggregate[name]=read(fit(*GROUND[:,keep]))
    aggregate['reverse']=read(np.linalg.inv(results['b4_a4']['H']))
    aggregate['through_lowres']=read(results['b1_b4']['H']@results['a1_b1']['H']@results['a4_a1']['H'])
    byline={}
    for i,n in enumerate(VERT['lines']):
        byline[n]=read(channel=np.arange(SIDES.shape[1])!=i)
    return dict(drop_tie=bypoint,drop_optical_sector=tex,drop_line=byline,sets=aggregate,perturbation=perturb())


def change_gauge(P,d,b):
    # h'=a*h/(1+t*h) with a=1+t. All ground points and Khafre tip stay fixed.
    # Transform cameras by the inverse. Horizontal planes stay parallel, but vertical lines need not.
    out={}
    X,_=tri(P,CORNERS)
    from scipy.optimize import brentq
    def depth(h,t):
        return (1.+t)*h/(1.-t*h)
    # A nonlinear remapping does not preserve the box height or the midpoint of its edges.
    for name,f in [('roof648',0.),('mid648',.5),('bottom648',1.)]:
        t=brentq(lambda t:(1.-f)*depth(d,t)+f*depth(b,t)-648./137.,-.9,.9999/max(d,b),xtol=1e-14)
        newd=depth(d,t)
        T=np.eye(4)
        T[3,2]=t
        T[2,2]=1.+t
        P2=P@np.linalg.inv(T)
        X2=un(hp(X)@T.T)
        delta=norm(cast(P2,X2)-cast(P,X))
        newb=(1.+t)*b/(1.-t*b)
        assert abs(((1.-f)*newd+f*newb)*137.-648.)<1.e-6
        misses=[]
        for pi,lines in zip(P2,SIDES):
            q=pi[:,2]
            a,e=lines[:,0],lines[:,1]
            mis=np.cross(hp(a),hp(e))@q/norm(q[:2]-q[2]*a)
            misses.append(mis)
        out[name]=dict(t=t,resulting_roof=newd,resulting_base=newb,height_equivalent_if_137=(newb-newd)*137,
                       max_reprojection_change_px=delta.max(),invariant=invariant(newd,newb),
                       line_miss_if_vertical_px=misses,miss_rms_at_1280=rms(np.stack(misses)*standard[:2,None]))
        assert delta.max()<1e-7 and abs(invariant(newd,newb)-invariant(d,b))<1.e-9
    return out


def minerr(P,points,lo,hi):
    # At a fixed error allowance the positive-denominator image constraints are linear in e,n,z.
    from scipy.optimize import linprog
    def ok(t):
        ub=[]
        for i,p in enumerate(P):
            for j in (0,1):
                for sign in (1,-1):
                    ub.append(sign*(p[j]-p[2]*points[i,j])-p[2]*t/standard[i])
            ub.append(-p[2]+[0.,0.,0.,1.e-5])
        M=np.array(ub)
        return linprog([0.,0.,0.],A_ub=M[:,:3],b_ub=-M[:,3],bounds=[(None,None),(None,None),(-hi,-lo)],method='highs-ds').success
    a,b=0.,2048.
    assert ok(b)
    for _ in range(20):
        mid=.5*(a+b)
        if ok(mid):b=mid
        else:a=mid
    return [a,b]


def image_bounds(P):
    pr=proposals()
    out={}
    for mode,a in [('exact','nominal'),('independent_plusminus_5pct','low')]:
        b=a if a=='nominal' else 'high'
        ranges=[[min(v[a][i] for v in pr.values()),max(v[b][i] for v in pr.values())] for i in range(2)]
        out[mode]=dict(depth_ranges=ranges,minimax_coordinate_error_at_1280=[
            minerr(P,CORNERS[:,j],*ranges[j//2]) for j in range(4)])
    return dict(rule='Fixed cameras. Free horizontal position and depth for each of TL, TR, BL, BR inside the depth interval. No coupling of corners required. Bound is maximum absolute coordinate error over both views per point. The depth range covers roof, midpoint and bottom interpretations.',bounds=out)


def correspondence(P):
    # The correspondence constraint in the second image is det(p2,H p1,e)=0. The common epipole is e.
    J=P[:,:,[0,1,3]]
    H=J[1]@np.linalg.inv(J[0])
    tips=TIPS[:,1]
    t0,t1=hp(tips)
    w=P[:,2,2]+1.
    indices=np.arange(9,len(VERT['corners'])) # 27, 28, green and pale boxes, no 21 or 22
    r=np.concatenate([TIPS[:,::2],CORNERS[:,indices]],axis=1)
    x,y=hp(r[0])@H.T,hp(r[1])
    l=np.cross(x,y)
    alpha,beta=l@(H@t0),l@t1
    def err(rho):
        e=t1*rho-H@t0
        return (beta*rho-alpha)/norm(np.cross(x,e)[:,:2])
    out={}
    for k,ix in [('tips_only',slice(0,2)),('outer_objects_only',slice(2,None)),('together',slice(None))]:
        opt=least_squares(lambda z:err(z[0])[ix],np.ones(1),bounds=(.72,1.30))
        rho=opt.x[0]
        P2=P.copy()
        P2[1,:,2]=w[0]*rho*t1-P[1,:,3]
        out[k]=dict(rho=rho,rms_distance_to_epipolar_line_in_second_view_px=rms(err(rho)[ix]),
                    held_box=summary22(P2,CORNERS))
    return dict(w_ratio_from_axes=w[1]/w[0],fits=out)

def layout(P,AB,source=GROUND[0],G=G,lift=0):
    A=np.asarray([t[0] for t in AB if t[0] is not None],float)
    B=np.asarray([t[1] for t in AB],float)
    if lift:
        A[:,1]-=lift
        B[:,1]-=lift
    x,r=tri(P,np.stack([A,B[:len(A)]]))
    d=-x[:,2].mean()
    p=P[1]
    H=p[:,[0,1,3]].copy()
    H[:,2]-=d*p[:,2]
    low=warp(B,np.linalg.inv(H))
    contacts=np.vstack([x[:,:2],low[len(A):]])
    K=warp(source[[INDEX[k] for k in ('k_fl','k_fr','k_rr')]],G)
    zero=(K[0]+K[2])*.5
    basis=np.stack([K[1]-K[0],K[2]-K[1]])
    uv=contacts@np.linalg.inv(basis)
    return dict(rise_of_six=x[:,2],common_depth=d,triangulation_miss_px=norm(r),
                inferred_from_lower_alone=low,contacts=contacts,wire_basis=basis,wire_uv=uv,wire_center=zero,
                spread_low_vs_both=norm(low[:len(x)]-x[:,:2]))


def geometry(uv):
    from scipy.optimize import linear_sum_assignment
    # A free assignment is conservative about the unknown correspondence of the eight leaders.
    def stats(q):
        q=q.reshape(4,2,2)
        spans=norm(q[:,1]-q[:,0])
        steps=norm(np.diff(q,axis=0))
        return dict(pair_width=spans,steps_each_side=steps,
                    mean_width_over_mean_step=spans.mean()/steps.mean(),center=q.mean(axis=(0,1)))
    def reg(a,b):
        i,j=linear_sum_assignment(cdist(a,b)**2)
        err=norm(a[i]-b[j])
        return dict(rms=rms(err),worst=err.max(),residual=err,permutation=j)
    older=np.array(OLDER)-.5
    result={}
    for trans in (False,True):
        for e in [-1,1]:
            for n in [-1,1]:
                p=(older[:,::-1] if trans else older)*[e,n]
                lbl=('vu' if trans else 'uv')+('+' if e==1 else '-')+('+' if n==1 else '-')
                shift=uv.mean(axis=0)-p.mean(axis=0)
                result[lbl]=dict(fixed=reg(uv,p),centered=reg(uv,p+shift),shift=shift)
    best={k:min(result,key=lambda r:result[r][k]['rms']) for k in ['fixed','centered']}
    return dict(new=stats(uv),older=stats(older),tested=result,best=best,
                in_plan_orientation='uv-+',min_fixed=result[best['fixed']]['fixed']['rms'],min_centered=result[best['centered']]['centered']['rms'])


def contact_test(P):
    k=json.loads((HERE/'khafre_contacts.json').read_bytes())
    rows=layout(P,k['ab'])
    centered=layout(P,k['ab'],lift=7)
    fit1=geometry(rows['wire_uv'])
    fit2=geometry(centered['wire_uv'])
    old=np.array(OLDER)-.5
    a=rows['contacts'].reshape(4,2,2)
    e=norm(a[:,0]-a[:,1])
    n=norm(np.diff(a,axis=0))
    ideal=geometry(rows['contacts']/k['side_m'])
    return dict(units='Map metres in the model only. Wire coordinates and fits in sides of Khafre centered at zero. The nearest-to-farthest and left-to-right groupings are based on the picture. The unseen final pair uses only the lower view with depth set by the six visible contacts.',
                rim=rows,center=centered,wire_fit=fit1,shifted_to_center=fit2,ideal_side=ideal,side_m=k['side_m'],
                model_pair_separations=e,model_steps=n,ratio=e.mean()/n.mean(),old_ratio=fit1['older']['mean_width_over_mean_step'],
                equivalent_m_for_fit=k['side_m']*np.array([fit1['min_fixed'],fit1['min_centered']]))

def diagnostic(results):
    H=results['a4_b4']['H']
    calc=evaluate(G,H,GROUND[0],TIPS,SIDES,CORNERS)
    _,tex=texfit()
    u=unity()
    other={k:other_camera(k,H,results,u) for k in ['k4','k1','k2']}
    print('Check optical',tex['fit'],tex['check'])
    print('Unity',[(a['loo_median_px'],a['loo_rms_px']) for a in u])
    for n,m in other.items():print(n,m['depth_units_by_corner'],m['left_ratio'],m['mean_miss_px'])
    P=calc['projection']
    d=calc['blocks']['22']
    gauge=change_gauge(P,d['top_depth'],d['bottom_depth'])
    sensitivity_run=sensitivity(results)
    image=image_bounds(P)
    epi=correspondence(P)
    for n,q in other.items():q['cross_complement']=invariant(q['depth_top'],q['depth_bottom'])
    print('Jitter',sensitivity_run['perturbation']['values']['cross_complement'])
    print('Forced',image['bounds']['independent_plusminus_5pct'])
    return dict(contacts=contact_test(P),gauge=gauge,stress=sensitivity_run,image=image,epipolar=epi,proposals=proposals(),primary=calc,other_camera=other,texture=tex,unity=u)

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    results,alternate=checks(MARKS)
    counts=dict(plan=MARKS['plan_sha256'],ground=results,transfer=alternate)
    for k,v in results.items():print(k,len(v['names']),round(v['held_out_rms_at_1280'],3),v['worst'],round(v['max_at_1280'],2),np.round(v['apex_error_at_1280'],1))
    print('cross',alternate['met'],round(alternate['rms_at_1280'],3))
    counts["drawing"]=diagnostic(results)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(counts,ensure_ascii=False,indent=1,allow_nan=False,default=plain)+'\n')

