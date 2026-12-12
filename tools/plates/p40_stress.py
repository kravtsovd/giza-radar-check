"""Post-inspection controls for the P40 speech, diagram and comparison plots."""
from pathlib import Path
from itertools import product
import hashlib
import argparse
import json
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
import p40 as q

HERE=q.HERE
PLAN=HERE/'p40_stress_plan.json'
P=q.GRID[...,0]
D=q.GRID[...,1]
U=q.UPPER
B=q.LOWER
F=q.START
S=q.EL

def corner_check(points,cam):
    base=points[:4]
    true=np.r_[np.c_[q.CORNERS,np.zeros(4)],F[None],(F+[0,q.L,0])[None]]
    a=np.r_[np.c_[true,np.ones(6)],[[0.,0.,150.,0.]]]
    b=np.r_[points[:6],(points[9]-points[8])[None]]
    c=np.linalg.lstsq(a,b,rcond=None)[0]
    err=np.linalg.norm(b-a@c,axis=1)
    edges=base-np.roll(base,-1,axis=0)
    d=np.linalg.norm(edges,axis=1)
    axis=cam['section_to_pixel']
    other=q.polygon2d(c[3],c[:3].T,cam['section_start_pixel'],axis)
    va=cam['envelope_on_chart_sd']
    return dict(A=c,errors_px=err,edge_lengths=d,opposite_edge_length_ratio=d[:2]/d[2:],
                envelope=other,shape_bound_m=max(q.dist2(va,other).max(),q.dist2(other,va).max()))

def video_test(directory,frames):
    # Compare a rendering of the same field to the two downsampled panels.
    # Work in luminance and attenuate single-pixel JPEG and border artifacts.
    result={}
    clean={}
    def norm(x):
        y=gaussian_filter(x.mean(axis=2),1.3)
        y=y[6:-6,6:-6].copy()
        y-=y.mean()
        return y/np.linalg.norm(y)
    for key in ('X33','X13'):
        image=q.read(directory,key)
        x0,y0,x1,y1=q.R['area_inclusive']
        panel=Image.fromarray(image[y0:y1+1,x0:x1+1].astype('uint8')).resize((496,334),Image.Resampling.LANCZOS)
        clean[key]=norm(np.array(panel))
    for t in [3113,3124]:
        f=frames/('full-'+str(t)+'.png')
        rgb=np.array(Image.open(f).convert('RGB')).astype(float)
        assert rgb.shape[:2]==(720,1280)
        scored={k:[] for k in clean}
        for dx,dy in product(range(-2,3),repeat=2):
            v=norm(rgb[226+dy:560+dy,536+dx:1032+dx])
            for k,m in clean.items():scored[k].append((float(np.sum(v*m)),dx,dy))
        result[str(t)]=dict(video='https://www.youtube.com/watch?v=chLORnlqB5Y&t='+str(t)+'s',
                  png_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                  best_score_and_origin_shift={k:max(v) for k,v in scored.items()},
                  fixed_origin={k:v[12][0] for k,v in scored.items()})
    return result

def around(a):
    return np.percentile(a,[0,5,50,95,100])

def alternatives(cam,slope,heat,idx):
    ray=slope
    mid=np.stack([P,D],axis=2)
    mask=heat>=q.R['primary_cut']
    alts=[]
    for kind in ['inferred','normal','vertical','gallery_plane','apex_zero']:
        for face in ([1.,-1.] if kind not in ['gallery_plane','apex_zero'] else [1.]):
            if kind in ('normal','inferred','vertical'):
                v=cam['alternatives'][kind]['ray_ESZ'].copy()
                start=F.copy()
                v[0]*=face
                start[0]*=face
            else:
                start=np.array([U[0],-S,146.6 if kind=='apex_zero' else q.H])
                v=np.array([0.,0.,-1.])
            for reverse,depth_code in product([0,1],['down','reversed','sign']):
                d=D if depth_code=='down' else (100-D if depth_code=='reversed' else -D)
                p=P if not reverse else q.L-P
                pts=start+p[...,None]*[0.,1.,0.]+d[...,None]*v
                dist=q.dist3(pts)
                alts.append(dict(direction=kind,face=face,reverse_p=reverse,depth=depth_code,
                    peak_distance_m=dist[idx],minimum_lit_m=dist[mask].min(),
                    overlap_within_3m=int(((dist<=3)&mask).sum()),overlap_within_5m=int(((dist<=5)&mask).sum())))
    alpha=np.arange(50,201)/100
    point=F+P[idx]*np.array([0.,1.,0.])+D[idx]*alpha[:,None]*ray
    dis=q.dist3(point)
    return dict(rows=alts,scale_at_minimum=alpha[dis.argmin()],correct_orientation_best_peak_distance_m=dis.min(),
                peak_east_south_up_at_minimum=point[dis.argmin()])

def radial(heat,idx):
    src=F+q.S[:,None]*[0.,1.,0.]
    near=q.dist3(src)
    far=np.max(np.linalg.norm(src[:,None]-q.GALLERY,axis=2),axis=1)
    info=dict(peak_distance_interval_m=[near[idx[1]],far[idx[1]]],peak_d=D[idx],
              basis='Distance from any point of the envelope to a surface point. This relaxes the graphic projection.',
              checks=[])
    strip=(P>=50)&(P<=101)&(D>=50)&(D<=100)
    for cut in (.002,.004,.008):
        k=(heat>=cut)&strip
        p,d=P[k],D[k]
        s,o=np.polyfit(p,d,1)
        info['checks'].append(dict(minimum=cut,count=len(p),fitted_depth_slope=s,
           median_abs_residual_m=np.median(abs(d-o-s*p)),p_span=around(p),
           d_span=around(d),whole_band=fit_interval(near,far,k),twice=fit_interval(near*2,far*2,k)))
    return info

def fit_interval(near,far,k):
    return {str(tol):dict(shorter=int((k&(D<near-tol)).sum()),longer=int((k&(D>far+tol)).sum()),
              compatible=int((k&(D>=near-tol)&(D<=far+tol)).sum())) for tol in [0,3]}

def scatter(heat):
    mask=heat>=.002
    vals=[]
    for i in range(0,148,2):
        for j in range(0,200,4):
            a=heat[j:j+4,i:i+2]
            if a.max()>=.002:
                y,x=np.unravel_index(a.argmax(),a.shape)
                vals.append([round(q.S[i+x],2),q.D[j+y],round(a[y,x]*1000,3)])
    return vals

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--video-frames',type=Path)
    ap.add_argument('--out',type=Path,default=Path('p40_stress_results.json'))
    a=ap.parse_args()
    lock=q.check(PLAN,(HERE/'p40_stress_plan.sha256').read_text().split()[0])
    p,cam,poly,v=q.camera_test()
    im=q.read(a.directory,'X33')
    m,_=q.decode(im)
    peak,idx=q.peak(m,np.ones_like(m,bool))
    cross=corner_check(p,cam)
    alts=alternatives(cam,v['inferred'][0],m,idx)
    info=radial(m,idx)
    print('second camera',cross['shape_bound_m'],'closest X33 peak after scale',alts['correct_orientation_best_peak_distance_m'])
    print('radial',info['peak_distance_interval_m'],info['peak_d'])
    for r in info['checks']:print(r['minimum'],r['count'],r['whole_band']['3'],r['fitted_depth_slope'])
    result=dict(plan=lock,second_camera=cross,alternatives=alts,radial=info,scatter_m_m_milli_score=scatter(m))
    if a.video_frames:
        result['video']=video_test(a.directory,a.video_frames)
        print('video correlation',[(k,x['fixed_origin']) for k,x in result['video'].items()])
    a.out.write_text(json.dumps(result,default=q.cast,allow_nan=False,indent=1)+'\n')

if __name__=='__main__':
    main()
