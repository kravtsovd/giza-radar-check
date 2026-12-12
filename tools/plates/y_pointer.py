"""Re-project the annotated Fig J4 from measured, uncolored screen axes.

Source URLs and pixel readings in y_pointer_plan.json and y_profile_plan.json.
A 3D camera is estimated without using the locations of the positive scores.
"""
from y_profile import (np, argparse, optimize, ndimage, json, HERE, encode, Image,
                       DATA, load, regions, in_ellipse, sha, LOCK)
from pathlib import Path

ID,FILE=(HERE/'y_pointer_plan.sha256').read_text().split()
assert sha(HERE/FILE)==ID
MAN=json.loads((HERE/FILE).read_text())
assert MAN['sources']['file']==LOCK
REGION_CENTER=np.array([(1747+2018)/2.,(1196+1342)/2.])
REGION_SIZE=np.array([(2018-1747)/2.,(1342-1196)/2.])


def upper_ends(img):
    y,x=np.mgrid[:640,:803]
    s=(img.min(2)>70)&(x>68)&(x<725)&(y>46)&(y<97)
    lab,n=ndimage.label(s,np.ones((3,3)))
    edges=[]
    for j,(sl_y,sl_x) in enumerate(ndimage.find_objects(lab),1):
        if sl_x.stop-sl_x.start<40: continue
        b,a=np.where(lab==j)
        m,k=np.polyfit(a,b,1)
        edges.append([[x,m*x+k] for x in (a.min(),a.max())])
    assert len(edges)==7
    return np.array(edges[::-1])


def project(q,vertices):
    rays=np.einsum('ij,...j->...i',q[:9].reshape(3,3),vertices)
    rays+=np.r_[q[9:11],1.]
    assert np.min(rays[...,2])>.1
    return rays[...,:2]/rays[...,2:]+[400.,300.]


def grid_error(q,axis,line,checks):
    s=[]
    ticks=MAN['east_ticks' if axis==0 else 'z_ticks']
    for at,val in zip(ticks,checks):
        if val is None:continue
        # Use untruncated grid lines across the back wall.
        a=np.array([[at,q[-1],-50.],[at,q[-1],0.]]) if axis==0 else np.array([[0.,q[-1],at],[60.,q[-1],at]])
        p,b=project(q,a)
        delta=b-p
        estimate=p[axis]+(float(line)-p[1-axis])*delta[axis]/delta[1-axis]
        s.append(estimate-float(val))
    return s


def calibration(screen,ends,h):
    endpoints=upper_ends(screen)
    elevations=np.array([row[np.isfinite(row)][[0,-1]] for row in h[:7]])
    room=np.dstack([ends[:7],elevations])
    def f(q):
        errors=(project(q,room)-endpoints).ravel()
        lines=[]
        for k,kind in enumerate(['east_at_image_y','height_at_image_x']):
            for line,checks in MAN[kind].items():
                lines.extend(grid_error(q,k,line,checks))
        return np.r_[errors,lines]
    q0=np.array([10.,1.,-.2,-.1,-3.,-10.,0.,0.,0.,-310.,-206.,16.])
    fit=optimize.least_squares(f,q0,x_scale='jac',max_nfev=1000)
    assert fit.success
    q=fit.x
    residuals=f(q)
    checks=MAN['heldout']
    test=np.r_[grid_error(q,0,226,checks['east_at_y226']),grid_error(q,0,336,checks['east_at_y336']),
               grid_error(q,1,320,checks['z_at_x320'])]
    print('camera',np.round(q,5),'rms',np.sqrt(np.mean(residuals**2)),np.sqrt(np.mean(test**2)),np.max(abs(test)))
    return q,dict(fitted=q,fixed_screen_ends=endpoints,endpoints_reprojection=project(q,room),
                  residual_px=residuals,rms_px=np.sqrt(np.mean(residuals**2)),heldout_px=test,
                  heldout_rms_px=np.sqrt(np.mean(test**2)),heldout_worst_px=float(max(abs(test))))


def screen_fit(screen,j4):
    # chart grid and labels determine the transform. Omit both target colors.
    raw=screen.astype(float)
    target=j4.astype(float)
    yy,xx=np.mgrid[0:640,0:803]
    grey=raw.mean(2)
    select=(np.ptp(raw,axis=-1)<56)&(grey>26)&(np.abs(raw[:,:,0]-raw[:,:,1])<34)
    select&=~((xx>334)&(xx<543)&(yy<216))
    select&=((yy>=514)|(xx<=88)|(xx>=543)|((yy>=177)&(yy<=284)&(xx>=458))|
             ((yy<94)&((xx<224)|(xx>565))))
    y,x=np.where(select)
    base=np.array([625.8,873.5,2222/803,1770/640])
    a,b=(np.vstack([x,y])*base[2:,None]+base[:2,None]).astype(int)
    allowed=(target[b,a,0]<target[b,a,1]+32)
    X=x[allowed];Y=y[allowed];orig=grey[Y,X]
    target=target.mean(-1)
    def read(p):
        dx,dy,s,t=p[:4]
        return ndimage.map_coordinates(target,[Y*t+dy,X*s+dx],order=1,prefilter=False)
    def f(p):return read(p)-p[-2]*orig-p[-1]
    par=optimize.least_squares(f,np.r_[base,.8,4.],loss='soft_l1',f_scale=8.,
                               bounds=([620.,867.,2.74,2.74,.1,-20.],[631.,879.,2.80,2.80,1.2,30.]))
    assert par.success
    fit=par.x
    correlation=float(np.corrcoef(read(fit),orig)[0,1])
    print('chart',fit,'r',correlation,len(X))
    return fit[:4],dict(anchor_xy_sx_sy=fit[:4],reference_n=len(X),grey_correlation=correlation,
                        center=(REGION_CENTER-fit[:2])/fit[2:4],radius=REGION_SIZE/fit[2:4])


def distance(xy,region):
    pos=np.abs(xy-region['center'])
    radii=region['radius']
    if np.linalg.norm(pos/radii)<=1.:return 0.
    r2=radii*radii
    def fun(t):return np.sum(np.square(radii*pos/(t+r2)))-1.
    lag=optimize.brentq(fun,0.,1.e9)
    return np.linalg.norm(lag*pos/(lag+r2))


def calc(video,plate,model):
    z,a,valid,xy,h,t,ends=load(model)
    drawn,rings=regions(plate)
    ring=rings[1]
    fit,stats=calibration(video,ends,h)
    tf,chart=screen_fit(video,plate)
    points=drawn[:,0,None,:]+np.diff(drawn,axis=1)*t[:7,:,None]
    hit=in_ellipse(points,ring)
    cells=[]
    for line in range(7):
        mask=a[line]>0
        labels,n=ndimage.label(mask)
        for lab in range(1,n+1):
            p,d=np.where(labels==lab)
            truez=h[line,p]-z[d]
            world=np.column_stack((xy[line,p],truez))
            px=project(fit,world)
            draw=px*tf[2:]+tf[:2]
            err=np.linalg.norm((draw-REGION_CENTER)/REGION_SIZE,axis=1)
            closeness=np.linalg.norm((draw-REGION_CENTER)/(REGION_SIZE+3*tf[2:]),axis=1)
            keep=np.unique(p)
            ground=points[line,keep]
            dist=min(distance(q,ring) for q in ground)
            count=int((err<=1).sum())
            along,delta=drawn[line,0],drawn[line,1]-drawn[line,0]
            pxscale=np.linalg.norm(delta)/np.linalg.norm(ends[line,1]-ends[line,0])
            alt={}
            if (closeness<=1).any():
                for di in range(-3,4):
                    i=line+di
                    if not 0<=i<7:continue
                    a0=drawn[i,0]
                    rates=[]
                    for k in [.95,1.,1.05]:
                        altered=a0+(ground-along)*k
                        rates.append(int(in_ellipse(altered,ring).sum()))
                    alt[i+27]=rates
            cells.append(dict(line=line+27,n=len(p),positions=[int(p.min()),int(p.max())],
                         in_circle=count,near_circle=int((closeness<=1).sum()),nearest_unit=err.min(),
                         depth=[float(z[d].min()),float(z[d].max())],
                         elevation=[float(min(truez)),float(max(truez))],nearest_map_m=dist/pxscale,
                         nearest_map_px=dist,map_inside=int(hit[line,keep].sum()),alternatives=alt,
                         projected_bounds=[px.min(0),px.max(0)],peak=float(a[line,p,d].max())))
    report=dict(code=sha(Path(__file__)),profile_code=sha(HERE/'y_profile.py'),plan=ID,
        camera=stats,chart=chart,disk_center=REGION_CENTER,disk_radii=REGION_SIZE,upper_ellipse=ring,
        upper_hits=int(hit.sum()),upper_cells=int((a[:7][hit]>0).sum()),
        depths_per_position=len(z),cells_examined=int((a>0).sum()),
        in_circle=int(sum(v['in_circle'] for v in cells)),
        near_circle=int(sum(v['near_circle'] for v in cells)),
        shifts='Alternative lines are indexed by label. Each list holds counts inside the upper ellipse for 95%, 100% and 105% of the displacement from the starting point, holding the same physical line span.',
        components=cells)
    return report
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('photo',type=Path)
    parser.add_argument('chart',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'y_pointer_results.json')
    p=parser.parse_args()
    assert sha(p.chart)==MAN['sources']['sha256'] and sha(p.photo)==DATA['j4'][1]
    result=calc(np.asarray(Image.open(p.chart).convert('RGB')),np.asarray(Image.open(p.photo).convert('RGB')),p.model)
    for v in result['components']:
        if v['near_circle'] or v['positions'][1]>=36:print(v)
    print('upper',result['upper_cells'],'lower',result['in_circle'],result['near_circle'])
    p.out.write_text(json.dumps(result,default=encode,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':main()

