"""Multi-view reconstruction of the separate 2015 Hawara drawing.
Sources in hawara_movie_plan.json and point picks in hawara_movie_marks.json.
No samples, code or measurements were supplied by the drawing's authors.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
plan=json.loads((HERE/'hawara_movie_plan.json').read_text())
data=json.loads((HERE/'hawara_movie_marks.json').read_text())
names=list(data)[1:]
base=np.array([[-.5,-.5,0],[.5,-.5,0],[.5,.5,0],[-.5,.5,0]])
frames=data['frames']
marks=np.array([[p if p else [np.nan,np.nan] for p in data[nm]] for nm in names],float).transpose(1,0,2)
seen=np.isfinite(marks[:,:,0])
index=np.arange(len(names))
blue=np.array([n.startswith('blue_') for n in names])
red=np.array([n.startswith('red_') for n in names])
origin=np.array([639.5,359.5])


def matrix(a,t,r):
    # z is up. The initial image looks down, with model y pointing to screen bottom.
    return Rotation.from_euler('z',r).as_matrix()@Rotation.from_euler('x',-t).as_matrix()@Rotation.from_euler('z',a).as_matrix()@np.diag([1,1,-1])


def init(f0=1350.):
    h=marks[0,:4].mean(0)
    persp=(marks[0,5:]-h)/116.
    rot=matrix(.085,0,0)
    pts=np.c_[persp,np.zeros(len(persp))]@rot
    z=np.r_[f0,.55,pts.ravel()]
    for i in range(len(frames)):
        u=marks[i,:4].mean(0)
        v=marks[i,1]-marks[i,0]
        a=np.arctan2(v[1],v[0])
        wx=(np.linalg.norm(v)+np.linalg.norm(marks[i,2]-marks[i,3]))/2
        scale=wx
        z=np.r_[z,a,(.03,.31,.64,.97,1.21,1.36,1.44,1.49)[i],0,(u-origin)/scale,f0/scale]
    return z


def decode(z):
    f,t=z[:2]
    p=np.vstack((base,[0,0,t],z[2:-6*len(frames)].reshape(-1,3)))
    c=z[-6*len(frames):].reshape(-1,6)
    rot=matrix(c[:,0],c[:,1],c[:,2])
    xyz=p@rot.transpose(0,2,1)+c[:,None,3:]
    pred=origin+f*xyz[:,:,:2]/xyz[:,:,2:]
    return p,c,pred


def fit(active,start=None,fixed_f=None,loss='soft_l1',scale=2.5,lock_roll=False):
    z=init() if start is None else start.copy()
    vary=np.ones(len(z),bool)
    if fixed_f:
        z[0]=fixed_f
        vary[0]=False
    if lock_roll:
        z[-6*len(frames)+2::6]=0.
        vary[-6*len(frames)+2::6]=False
    for i in range(len(frames)):
        if active[i].sum()==0:vary[len(z)-6*(len(frames)-i):len(z)-6*(len(frames)-i)+6]=False
    for j in range(5,len(names)):
        if active[:,j].sum()==0:vary[2+3*(j-5):2+3*(j-4)]=False
    def err(v):
        cur=z.copy()
        cur[vary]=v
        return (decode(cur)[2]-marks)[active].ravel()
    op=least_squares(err,z[vary],x_scale='jac',loss=loss,f_scale=scale,max_nfev=120,ftol=1.e-10)
    z[vary]=op.x
    return z

def report(z,act):
    p,c,xy=decode(z)
    d=np.linalg.norm(xy-marks,axis=-1)
    def rms(mask):
        return np.sqrt(np.mean(d[mask]**2)) if np.any(mask) else None
    def depth(sel):
        y=-p[sel&act.any(0),2]*100.
        return [min(y),np.median(y),max(y)]
    return dict(f=z[0],height=p[4,2]*100.,red=depth(red),blue=depth(blue),
                rms=rms(act),base=rms(act&(index<5)),validation=rms(seen&~act),
                separation=depth(red)[1]-depth(blue)[1])


def equal_plane(z,b,r,free=False,thickness=(0.,0.),ratio=False,fixed_apex=None):
    # A second fit shares one height for each color. For the scale test b, r are center depths.
    jj=np.arange(4,2+3*(len(names)-5),3)
    ib=jj[blue[5:]]
    ir=jj[red[5:]]
    other=np.setdiff1d(np.arange(len(z)),jj if fixed_apex is None else np.r_[1,jj])
    def expand(v):
        y=z.copy()
        y[other]=v[:len(other)]
        if fixed_apex is not None:y[1]=fixed_apex/100
        if ratio:
            bc,rc=b*v[-1],r*v[-1]
        elif free:
            bc,rc=v[-2:]
        else:
            bc,rc=b,r
        y[ib]=-(bc-.5*thickness[0])/100
        y[ir]=-(rc-.5*thickness[1])/100
        return y
    def err(t):
        return (decode(expand(t))[2]-marks)[seen].ravel()
    start=np.r_[z[other],[2.] if ratio else ([b,r] if free else [])]
    t=least_squares(err,start,x_scale='jac',loss='linear',max_nfev=200)
    result=report(expand(t.x),seen)
    result.update(converged=bool(t.success),nfev=t.nfev)
    if ratio:result['expansion']=t.x[-1]
    return result


def challenge(z,check):
    fits={}
    fits['two_free_planes']=equal_plane(z,32,77,free=True)
    fits['twenty_forty']=equal_plane(z,20,40)
    fits['twenty_forty_with_box_tops']=equal_plane(z,20,40,thickness=(15,11))
    fits['twenty_forty_scale']=equal_plane(z,20,40,ratio=True)
    fits['twenty_forty_scale_with_box_tops']=equal_plane(z,20,40,ratio=True,thickness=(15,11))
    fits['twice_with_box_tops']=equal_plane(z,40,80,thickness=(15,11))
    fits['pyramid_shape']=equal_plane(z,32,77,free=True,fixed_apex=100.*58.01/101.75)
    fits['same_scale_as_pyramid_with_box_tops']=equal_plane(z,20*z[1]*100./58.01,40*z[1]*100./58.01,
                                                           thickness=(15,11))
    fits['wider_historic']=equal_plane(z,2000./105.,4000./105.)
    fits['narrower_historic']=equal_plane(z,2000./93.78,4000./93.78)
    fits['near_limits_at_narrow_base']=equal_plane(z,2500./93.78,4500./93.78)
    # Transparent lower edges do not define the true floor. Display a convention using only the upper boundaries.
    widths={k:np.median([m['height_nominal_m'] for m in records.values()]) for k,records in check['edges'].items()}
    return dict(planes=fits,estimated_box_widths=widths,
        caveat='The two box widths are illustrative totals from a subset of corners. Applied as if each selected point were a top. A vertical stretch confined to the underground part is an unverified graphic convention.')


def identifiable(z):
    # Exploratory after inspecting the residuals. Only two outer base corners and the tip remain clear near edge-on.
    v=json.loads((HERE/'hawara_movie_held.json').read_text())
    p=decode(z)[0]
    f=z[0]
    out={}
    for row in v['calibration']:
        obs=np.full((len(names),2),np.nan)
        obs[:5]=row['base']
        for name,point in row['color'].items():obs[names.index(name)]=point
        use=np.isfinite(obs).all(1)
        drop=['blue_mid_right','blue_elbow']
        if row['frame']==156:drop+=['top_left','bottom_right','blue_east_base']
        for name in drop:use[names.index(name)]=False
        t0=np.r_[row['yaw'],row['tilt'],0,(obs[:4].mean(0)-origin)/112.,f/112.]
        def residual(t):
            xyz=p@matrix(*t[:3]).T+t[3:]
            return xyz[:,:2]/xyz[:,2:]*f+origin-obs
        def read(mask):
            q=least_squares(lambda t:residual(t)[mask].ravel(),t0,loss='linear')
            return residual(q.x)
        cards={}
        for name,m in [('hold_red',red),('hold_blue',blue),('hold_pyramid',index<5)]:
            err=read(use&~m)
            subset=err[use&m]
            cards[name]=dict(n=len(subset),rms=np.sqrt(np.mean(np.sum(subset**2,1))),
                    max_px=np.max(np.linalg.norm(subset,axis=1)))
        leave=[]
        for j in np.where(use)[0]:
            leave.append(read(use&(index!=j))[j])
        out[row['frame']]=dict(dropped=drop,training=np.sqrt((read(use)[use]**2).sum(1).mean()),
                  leave_one_rms=np.sqrt(np.sum(np.array(leave)**2,1).mean()),cards=cards)
    return out


def outside(z):
    # The separate grazing views have no role in recovering any 3D object point.
    v=json.loads((HERE/'hawara_movie_held.json').read_text())
    f=z[0]
    p,c,_=decode(z)
    poses=dict(zip(frames,c))
    other={}
    def project(t,q=p):
        xyz=q@matrix(*t[:3]).T+t[3:]
        return xyz[:,:2]/xyz[:,2:]*f+origin
    for row in v['calibration']:
        obs=np.full((len(p),2),np.nan)
        obs[:5]=row['base']
        for name,point in row['color'].items():
            obs[names.index(name)]=point
        good=np.isfinite(obs).all(1)
        shift=(obs[:4].mean(0)-origin)
        start=np.r_[row['yaw'],row['tilt'],0,shift/112.,f/112.]
        fits={}
        for k,calibrate in [('pyramid',index<5),('alternating',good&((index<5)|(index%2==0))),('all',good)]:
            def fun(t):
                return (project(t)-obs)[calibrate].ravel()
            sol=least_squares(fun,start,loss='soft_l1',f_scale=2.,max_nfev=100)
            err=project(sol.x)-obs
            withheld=good&~calibrate
            rms=lambda use:np.sqrt(np.mean(np.sum(err[use]**2,1))) if use.any() else None
            fits[k]=dict(pose=sol.x,nfit=calibrate.sum(),nfuture=withheld.sum(),
                        fit_rms=rms(calibrate),held_rms=rms(withheld),
                        residuals={n:err[j] for j,n in enumerate(names) if good[j]})
            if k=='all':poses[row['frame']]=sol.x
        other[row['frame']]=fits
    checks={}
    for name,readings in v['edgeChecks'].items():
        point=p[names.index(name)]
        checks[name]={}
        for frame,(xt,yt,xb,yb) in readings.items():
            pose=poses[int(frame)]
            line=project(pose,np.vstack([point,point-np.array([0.,0.,.1])]))
            delta=line[1]-line[0]
            width=np.dot(np.r_[xb-xt,yb-yt],delta)/np.dot(delta,delta)*10.
            checks[name][frame]=dict(height_nominal_m=width,slope_pixels_per_10m=delta,
                                     point_error_px=np.linalg.norm(line[0]-[xt,yt]))
    return dict(new_views=other,edges=checks)


def held(z):
    # Hold out one observation of a colored point per round. Refit the cameras and every object point for each round.
    out=[]
    residual=[]
    members={}
    for step in range(len(frames)):
        use=seen.copy()
        expected=[]
        for j in range(5,len(names)):
            seq=np.where(seen[:,j])[0]
            assert len(seq)>=3
            if step<len(seq):
                i=seq[(step+j)%len(seq)]
                use[i,j]=False
                expected.append((i,j))
        fitted=fit(use,z)
        predicted=decode(fitted)[2]
        note=report(fitted,use)
        note['n']=len(expected)
        out.append(note)
        for i,j in expected:
            key=f'{names[j]}/{frames[i]}'
            assert key not in members
            diff=predicted[i,j]-marks[i,j]
            members[key]=diff
            residual.append(np.linalg.norm(diff))
    assert len(members)==int(seen[:,5:].sum())
    return dict(held=members,rms_px=np.sqrt(np.mean(np.square(residual))),max_px=max(residual),
                median_px=np.median(residual),fraction_within_five=np.mean(np.array(residual)<=5),folds=out)


def run():
    z=fit(seen)
    u=report(z,seen)
    p,c,xy=decode(z)
    poses={str(k):row for k,row in zip(frames,c)}
    check=outside(z)
    rounds=held(z)
    more={}
    for i,frame in enumerate(frames):
        use=seen.copy()
        use[i]=False
        other=report(fit(use,z),use)
        del other['validation']
        more['omit_'+str(frame)]=other
    for j in (0,1):
        mask=seen&((index<5)|(index%2==j))
        sub=report(fit(mask,z),mask)
        del sub['validation']
        more['points_'+str(j)]=sub
    for f in [1100,1200,1244.4444,1300,1400,1500]:
        zn=z.copy()
        zn[-6*len(frames)+5::6]*=f/z[0]
        more[str(f)]=report(fit(seen,zn,fixed_f=f),seen)
    zn=z.copy()
    for i in range(len(frames)):
        h=-6*len(frames)+6*i
        zn[h]+=zn[h+2]
    more['no_roll']=report(fit(seen,zn,lock_roll=True),seen)
    more['squares']=report(fit(seen,z,loss='linear'),seen)
    values=[x for x in more.values() if x['rms']<5]
    scales=[93.78,98.9,100.,101.75,105.]
    segments={s:dict(blue=u['blue'][1]*s/100,red=u['red'][1]*s/100,separation=u['separation']*s/100,
                    apex=u['height']*s/100) for s in scales}
    bound={k:[min(r[k][1] for r in values)*min(scales)/100,max(r[k][1] for r in values)*max(scales)/100]
           for k in ['red','blue']}
    bound['difference']=[min(r['separation'] for r in values)*min(scales)/100,max(r['separation'] for r in values)*max(scales)/100]
    eligible=bool(u['rms']<=5 and rounds['rms_px']<=5)
    scored=dict(blue=bool(abs(u['blue'][1]-20)<=5),red=bool(abs(u['red'][1]-40)<=5),
                separation=bool(abs(u['separation']-20)<=5))
    return dict(sources=plan,description='Coordinates in percent of pyramid side. Camera origin at image center. Positive z up. Numerical positions mix visible surfaces and ridges. Labels describe screen positions in frame 0. They are not geographic bearings.',
        units_m_at_100m=u,frames=poses,points={n:pt*100 for n,pt in zip(names,p)},held=rounds,
        side=check,sensitivity=more,scale_table=segments,median_ranges_m=bound,
        check=dict(five_view_pixel_gate=eligible,point_medians_within_target=scored,
            unfiltered_additional_views_below_5=all(x['all']['fit_rms']<=5 for x in check['new_views'].values())),
        external_visibility_check=identifiable(z),display_alternatives=challenge(z,check),fit_residuals={n:{str(k):dv for k,dv in zip(frames,dx) if np.isfinite(dv).all()}
        for n,dx in zip(names,(xy-marks).transpose(1,0,2))})


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument('output',type=Path)
    args=q.parse_args()
    r=run()
    args.output.write_text(json.dumps(r,indent=2,default=lambda x:x.tolist(),allow_nan=False)+'\n')
    print('all',r['units_m_at_100m'],'hold',r['held']['rms_px'])
    print('sensitivity',r['median_ranges_m'])
    for key,x in r['side']['new_views'].items():
        print(key,[(k,x[k]['fit_rms'],x[k]['held_rms']) for k in x])

