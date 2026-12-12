"""Recover the geometric meaning of a published section and compare it with a survey.

See p40_plan.json. All locations are relative to Khufu's pavement center.
The RGB plates, their camera and the video labels are not raw satellite data.
"""
from pathlib import Path
from itertools import product
import argparse
import json
import hashlib
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree, ConvexHull
from scipy.optimize import lsq_linear

HERE=Path(__file__).resolve().parent
PLAN=HERE/'p40_plan.json'
P=json.loads(PLAN.read_text())
R=P['readout']
G=P['section']
T=P['survey']
L=G['length_m']
H=G['height_m']
DEP=G['down_m']
SIDE=T['ref_side_inches']*.0254
EL=L/2
START=np.array([EL,-EL,H])
S=(np.arange(R['columns'])+.5)*L/R['columns']
D=(np.arange(R['rows'])+.5)*DEP/R['rows']
GRID=np.stack(np.meshgrid(S,D),axis=-1)
CORNERS=np.array([[1,-1],[1,1],[-1,1],[-1,-1]],float)*(SIDE/2)
A=np.deg2rad(np.dot(T['angle_dms'],[1,1/60,1/3600]))
UPPER=np.array(T['upper_end_inches_east_south_up'])*.0254
LOWER=UPPER-[0,T['slope_in']*.0254*np.cos(A),T['slope_in']*.0254*np.sin(A)]
GALLERY=np.stack([p+[e,0.,u] for p,e,u in product([LOWER,UPPER],[-1.25,1.25],[0.,9.])])

def check(p,h):
    got=hashlib.sha256(p.read_bytes()).hexdigest()
    if got!=h:raise ValueError('Hash mismatch for '+p.name)
    return got

def read(directory,tag):
    d=P['sources'][tag]
    path=directory/(d['id']+'.image')
    check(path,d['sha256'])
    im=Image.open(path)
    assert list(im.size)==[d['width'],d['height']]
    return np.array(im.convert('RGB'),float)

def camera(points):
    # Use the NE and NW base corners and the vertical ruler. The SE and SW
    # corners test the parallel-edge assumption. Then use all four corners.
    base,top,bottom,height=points[:4],points[4:6],points[6:8],points[8:10]
    north=base[0]-base[3]
    a=(top[1]-top[0])/L
    held=np.stack([base[0]+a*SIDE,base[3]+a*SIDE])
    err=np.linalg.norm(held-base[1:3],axis=1)
    base_map=np.linalg.lstsq(np.c_[CORNERS,np.ones(4)],base,rcond=None)[0]
    origin=base_map[-1]
    proj=np.c_[base_map[:2].T,(height[1]-height[0])/150]
    surface=origin+(START+np.array([[0,0,0],[0,L,0]]))@proj.T
    axes=np.stack([a,(bottom-top).mean(axis=0)/DEP],axis=1)
    chart0=top.mean(0)-a*EL
    east,up=np.linalg.solve(proj[:,[0,2]],axes[:,1])
    ray=np.array([east,0.,up])
    return origin,proj,chart0,axes,ray,err,np.linalg.norm(surface-top,axis=1)

def polygon2d(origin,proj,chart0,axes):
    q=(origin+GALLERY@proj.T-chart0)@np.linalg.inv(axes).T
    return q[ConvexHull(q).vertices]

def dist2(pts,poly):
    # Convex polygon and points in the same two-dimensional units.
    delta=pts-poly[0]
    assert delta.shape[-1]==2
    closest=np.full(pts.shape[:-1],np.inf)
    inside=np.ones(pts.shape[:-1],bool)
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        v=b-a
        u=pts-a
        weight=np.clip(np.sum(u*v,axis=-1)/(v@v),0,1)
        closest=np.minimum(closest,np.linalg.norm(u-weight[...,None]*v,axis=-1))
        inside&=(v[0]*u[...,1]-v[1]*u[...,0])>=-1.e-8
    return np.where(inside,0.,closest)

def dist3(pts):
    east=np.maximum(0.,np.abs(pts[...,0]-UPPER[0])-1.25)
    ext=np.array([0.,9.])
    side=np.stack([LOWER[1:],UPPER[1:],UPPER[1:]+ext,LOWER[1:]+ext])
    return np.hypot(east,dist2(pts[...,1:],side))

def closest(ray,origin):
    # Exact box-constrained distance to the whole gallery envelope. Parameters
    # are southward traverse, nominal depth, easting offset, length fraction and height.
    e,axis,up=np.eye(3)
    M=np.stack([axis,ray,-e,LOWER-UPPER,-up],axis=1)
    opt=lsq_linear(M,LOWER-origin,bounds=([0,0,-1.25,0,0],[L,DEP,1.25,1,9]),tol=1.e-12)
    assert opt.success and opt.optimality<1.e-5
    p=origin+axis*opt.x[0]+ray*opt.x[1]
    return dict(distance_m=float(np.linalg.norm(opt.fun)),nearest_chart=opt.x[:2],plane_point=p,
                closest_gallery_point=p-opt.fun)

def points3(ray,origin):
    return origin+GRID[:,:,:1]*[0.,1.,0.]+GRID[:,:,1:]*ray

def camera_test():
    points=np.concatenate([G[k] for k in ['vertices_NE_SE_SW_NW','P40_NE_SE','bottom_NE_SE','scale_0_150']]).astype(float)
    ori,proj,org,axes,ray,val,err=camera(points)
    tilt=np.arctan2((SIDE-L)/2,H)
    normal=np.array([-np.cos(tilt),0.,-np.sin(tilt)])
    aimed=np.array(G['depth_ticks'])
    residual=np.linalg.norm(aimed-(org+np.arange(20.,81,20)[:,None]*axes[:,1]),axis=1)
    m=axes[:,1]
    pinv=np.linalg.pinv(proj)@m
    null=np.linalg.svd(proj)[2][-1]
    sols=[pinv+sign*null*np.sqrt(1.-pinv@pinv) for sign in [-1,1]] if pinv@pinv<=1 else []
    target=polygon2d(ori,proj,org,axes)
    variants={'inferred':(ray,START),'normal':(normal,START),'vertical':(np.array([0.,0.,-1.]),START),
              'offset_40m':(ray,np.array([115.17-40,-EL,H]))}
    for k,other in enumerate(sols):variants['unit_'+str(k)]=(other,START)
    result=dict(ESZ_to_pixel=proj,screen_center=ori,section_start_pixel=org,section_to_pixel=axes,
                corner_holdout_error_px=val,surface_start_end_errors_px=err,unfitted_depth_tick_errors_px=residual,
                gap_to_best_face_normal_px_at_100m=float(DEP*np.linalg.norm(proj@normal-m)),
                gap_to_vertical_px_at_100m=float(DEP*np.linalg.norm(proj@[0.,0.,-1.]-m)),
                inferred_m_per_label_m=float(np.linalg.norm(ray)),
                degrees_west_from_down=float(np.degrees(np.arctan2(-ray[0],-ray[2]))),
                normal_degrees_west_from_down=float(90-np.degrees(tilt)),
                survey_lower=LOWER,survey_upper=UPPER,envelope_on_chart_sd=target,
                alternatives={name:dict(ray_ESZ=v[0],origin_ESZ=v[1],**closest(*v)) for name,v in variants.items()})
    return points,result,target,variants

def decode(im):
    col,t,b=R['bar_xy_top_bottom']
    pal=np.median(im[t:b+1,col-3:col+4],axis=1)
    tick=np.array(R['bar_ticks'])
    val=np.polyval(np.polyfit(tick,R['bar_at_ticks'],1),np.arange(t,b+1))
    x0,y0,x1,y1=R['area_inclusive']
    yi=np.rint(y0+D/DEP*(y1-y0)).astype(int)
    xi=np.rint(x0+S/L*(x1-x0)).astype(int)
    lut=cKDTree(pal[1:-1])
    def sample(dx,dy):
        stack=[]
        for i,j in product([-1,0,1],repeat=2):
            y=np.clip(yi+i+dy,y0+2,y1-2)
            x=np.clip(xi+j+dx,x0+2,x1-2)
            stack.append(im[np.ix_(y,x)])
        rgb=np.median(stack,axis=0)
        unique,inv=np.unique(rgb.reshape(-1,3),axis=0,return_inverse=True)
        residual,idx=lut.query(unique)
        value=np.maximum(0.,val[idx+1])
        value[unique.max(axis=1)<=10]=0.
        return value[inv.ravel()].reshape(len(D),len(S)),residual[inv.ravel()]
    heat,error=sample(0,0)
    variants=[]
    for i,j in product([-1,0,1],repeat=2):
        if i or j:
            m,_=sample(i,j)
            variants.append([i,j,int((m>=R['primary_cut']).sum()),*GRID[np.unravel_index(m.argmax(),m.shape)],float(m.max())])
    return heat,dict(color_error_percentiles=np.percentile(error,[50,90,99,100]),
                     rgb_axis_low_high=[pal[-1],pal[0]],pixel_shifts_dx_dy_count_pos_depth_peak=variants)

def controls(heat,mask):
    cols=np.where(mask.any(0))[0]
    rows=np.where(mask.any(1))[0]
    assert len(cols) and len(rows)
    col0,col1=cols.min(),cols.max()+1
    row0,row1=rows.min(),rows.max()+1
    cut=mask[row0:row1,col0:col1]
    step=2
    def at(dx,dy):
        if row0+dy<0 or row1+dy>len(D) or col0+dx<0 or col1+dx>len(S):return None
        sel=heat[row0+dy:row1+dy,col0+dx:col1+dx][cut]
        return float(sel.mean())
    original=at(0,0)
    scores=[]
    for u,v in product(range(-50,51),repeat=2):
        if np.hypot(u*L/len(S),v)<3.:continue
        s=at(u,v*step)
        if s is not None:scores.append([s,u*L/len(S),v])
    def top(values):
        return dict(n=len(values),at_least=sum(v[0]>=original for v in values),best_mean_ds_dd=max(values))
    return dict(cells=int(mask.sum()),unshifted=original,anywhere=top(scores),
                vertical_only=top([q for q in scores if not q[1]]))

def peak(m,mask):
    i=np.unravel_index(np.where(mask,m,-np.inf).argmax(),m.shape)
    return dict(position_depth_m=GRID[i],value=float(m[i]),tied_cells=int(((m==m[i])&mask).sum())),i

def analyze(m,quality,poly,variants):
    t=R['primary_cut']
    strip=R['strip_s_d']
    p,q=GRID.transpose(2,0,1)
    focus=(p>=strip[0])&(p<=strip[1])&(q>=strip[2])&(q<=strip[3])
    hit=m>=t
    local,idx=peak(m,focus)
    all_peak,_=peak(m,np.ones_like(m,bool))
    d=dist2(GRID,poly)
    def support(x):
        return {str(b):dict(cells=int((x<=b).sum()),lit=int((hit&(x<=b)).sum()),max=float(m[x<=b].max()) if (x<=b).any() else None) for b in (0,3,5)}
    projection=dict(distance_of_band_peak_m=float(d[idx]),support=support(d),controls=controls(m,d<1.e-8))
    tests={}
    for label,(ray,origin) in variants.items():
        points=points3(ray,origin)
        dist=dist3(points)
        ok=bool(hit[idx] and dist[idx]<=5 and np.any(hit&(dist<=3)))
        tests[label]=dict(band_peak_ESZ=points[idx],distance_of_band_peak_m=float(dist[idx]),
                          closest_lit_band_m=float(dist[focus&hit].min()) if (focus&hit).any() else None,
                          support=support(dist),literal_match=ok)
    positions=[np.percentile(m[focus],[50,90,95,99,100]).tolist()]
    return dict(color_read=quality,peak=all_peak,band_peak=local,band_percentiles=positions[0],
                by_cut={str(cut):dict(cells=int((m>=cut).sum()),in_band=int((focus&(m>=cut)).sum()))
                        for cut in R['cuts']},drawing_projection=projection,three_D=tests),GRID[idx]

def perturb(points,peak_sd):
    rng=np.random.default_rng(4207)
    results=[]
    for i in range(2000):
        a,b,c,d,ray,_,_=camera(points+rng.uniform(-2.,2.,points.shape))
        p=START+peak_sd[0]*np.array([0,1,0])+peak_sd[1]*ray
        u,j=polygon2d(a,b,c,d),np.linalg.norm(ray)
        results.append([np.degrees(np.arctan2(-ray[0],-ray[2])),j,float(dist2(peak_sd,u)),float(dist3(p))])
    return dict(columns=['west_from_down_deg','length','projection_distance_m','plane_to_gallery_at_band_peak_m'],
                min_p05_p50_p95_max=np.percentile(results,[0,5,50,95,100],axis=0))

def cast(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('p40_results.json'))
    args=ap.parse_args()
    lock=check(PLAN,(HERE/'p40_plan.sha256').read_text().split()[0])
    p,cam,poly,versions=camera_test()
    result=dict(plan=lock,geometry=cam,plates={})
    print('geometry',cam['degrees_west_from_down'],cam['unfitted_depth_tick_errors_px'],
          {k:round(v['distance_m'],2) for k,v in cam['alternatives'].items()})
    for tag in ('placement','chart','west','setting'):read(args.directory,tag)
    maps={}
    for scene in ('X33','X13'):
        maps[scene],q=decode(read(args.directory,scene))
        r,peak_sd=analyze(maps[scene],q,poly,versions)
        result['plates'][scene]=r
        print(scene,r['peak'],r['band_peak'],r['by_cut'],r['three_D']['inferred'])
        if scene=='X33':result['sensitivity']=perturb(p,peak_sd)
    result['overlap_cells']={str(cut):int(((maps['X13']>=cut)&(maps['X33']>=cut)).sum()) for cut in R['cuts']}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False,default=cast)+'\n')

if __name__=='__main__':
    main()
