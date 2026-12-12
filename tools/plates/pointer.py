"""Where the cursor, colored patch and texture peak actually land.

Inputs: the 720p video and east-face HTML specified in pointer_plan.json
and swap_plan.json. Both hashes are verified. Neither file is distributed.
"""
import av
import json
import argparse
import itertools
import io
import base64
from pathlib import Path
from scipy import ndimage
from PIL import Image
import numpy as np
from swap import HERE, sha, read, texture, axes, box, inside, corners, LOCK

PLAN,FILE=(HERE/'pointer_plan.sha256').read_text().split()
assert sha(HERE/FILE)==PLAN
SRC=json.loads((HERE/FILE).read_text())
assert LOCK==SRC['sources']['model_plan_sha256']
AXIS=np.array([590.,514.,758.,303.])
T0=np.arange(4635.,4644.)
T1=np.arange(4644.5,4649.0001,.25)
# Window in absolute frame pixels for the gesture.
ROI=(slice(335,429),slice(783,866))


def frames(path):
    assert sha(path)==SRC['sources']['sha256']
    times=np.r_[T0,T1]
    k=0
    arr=[]
    stamps=[]
    with av.open(str(path)) as video:
        s=video.streams.video[0]
        assert s.width==1280 and s.height==720 and float(s.average_rate)==30.
        s.thread_count=1
        video.seek(int((times[0]-1.)/s.time_base),stream=s)
        for f in video.decode(s):
            t=float(f.pts*f.time_base)
            if t<times[k]-1.e-7:continue
            assert abs(t-times[k])<.034
            arr.append(f.to_ndarray(format='rgb24'))
            stamps.append(t)
            k+=1
            if k==len(times):break
    assert len(arr)==len(times)
    old=np.median(np.stack(arr[:len(T0)]),axis=0)
    new=np.median(np.stack(arr[len(T0):]),axis=0)
    return old,new,arr[len(T0):],stamps


def locate(old,img):
    # Separate the moving white triangular outline from pale fixed grid dashes.
    white=img[ROI].min(-1)
    diff=white-old[ROI].min(-1)
    visible=(white>126)&(diff>54)
    comps,n=ndimage.label(ndimage.binary_dilation(visible),structure=np.ones((3,3)))
    if not n:return None
    largest=int(np.argmax(np.bincount(comps.ravel())[1:])+1)
    y,x=np.where(visible&(comps==largest))
    if len(x)<10:return None
    return [int(x.min()+ROI[1].start),int(y.min()+ROI[0].start),len(x)]


def pink(img):
    y,x=np.mgrid[352:390,806:838]
    p=img[y,x].astype(float)
    q=p[:,:,0]-p[:,:,1]
    m=q>=q.max()*.5
    r=q==q.max()
    return dict(peak_rg=float(q.max()),n=int(m.sum()),
                peak=[float(x[r].mean()),float(y[r].mean())],
                centroid=[float(np.average(a[m],weights=q[m])) for a in (x,y)],
                minmax=[[int(a[m].min()),int(a[m].max())] for a in (x,y)])


def rulers(img):
    # Plain measurements in fixed image regions. The pavement and white height
    # labels provide an independent vertical reference to the P0..P72 scale.
    rows=[]
    for h,y in zip([0.,21.5,43.,70.],[514,464,414,351]):
        v=img[y-3:y+4,709:960].min(-1)
        rows.append([h,int(np.argmax(v.mean(axis=1)))+y-3])
    slope,offset=np.polyfit(*np.asarray(rows).T,1)
    return dict(height_image_y=rows,px_per_m=float(-slope),zero_y=float(offset),
                residual_px=[float(y-offset-slope*h) for h,y in rows])


def map_screen(xy,c,basis=AXIS):
    origin=np.array(c['xyz'][0])[[0,2]]
    step=np.array([72.,c['xyz'][-1][2]])
    return origin+(np.array(xy)-basis[:2])*step*np.array([-1.,1.])/(basis[2:]-basis[:2])


def metric(z,box0):
    delta=z-np.clip(z,*box0.T)
    return dict(east_height_m=z.tolist(),offset_from_nearest_m=delta.tolist(),
                nearest_m=float(np.linalg.norm(delta)),
                to_center_m=float(np.linalg.norm(z-box0.mean(1))))


def envelope(xy,c,room):
    pts=np.vstack([map_screen(xy,c,AXIS+np.array(d)) for d in itertools.product([-3.,3.],repeat=4)])
    dist=np.linalg.norm(pts-np.clip(pts,*room.T),axis=1)
    limits=np.column_stack((pts.min(0),pts.max(0)))
    bound=np.maximum(0.,np.maximum(room[:,0]-limits[:,1],limits[:,0]-room[:,1]))
    return dict(n=len(pts),east_m=[float(pts[:,0].min()),float(pts[:,0].max())],
                up_m=[float(pts[:,1].min()),float(pts[:,1].max())],
                corners_min_to_box_m=float(dist.min()),conservative_bound_m=float(np.linalg.norm(bound)))


def patch_measure(c,reader,cs):
    room=box(1)
    o,b=axes(c)
    point=np.array(reader['centroid'])
    center=map_screen(point,c)
    px=np.stack(np.meshgrid(np.arange(73),.075+.05*np.arange(1999)),axis=-1)
    z=np.einsum('kj,abj->abk',b,px)+o
    bins=texture(c)[0][0]
    zone=np.linalg.norm(z-center,axis=-1)<=7.
    box_mask=inside(z,room)
    in_band=(z[:,:,1]>=43)&(z[:,:,1]<=70)
    def top(mask):
        count=int(mask.sum())
        peak=bins[mask].max()
        a=np.where(mask&(bins==peak))
        pts=[]
        for row,col in zip(*a):
            start=o+b[:,0]*col
            d=px[row,col,1]
            # The ray can change both angle and scale. Distance to the box
            # is minimized by a point inside it, nearest and farthest radii
            # bound all possible depth scales when dip is free.
            p=corners(room)-start
            angles=np.degrees(np.arctan2(-p[:,1],-p[:,0]))
            ranges=np.linalg.norm(p,axis=1)
            min_scale=np.linalg.norm(start-np.clip(start,*room.T))/d
            x=(room-start[:,None])/b[:,1,None]
            a0=x.min(1).max()
            a1=x.max(1).min()
            pts.append(dict(P=int(col),display_depth_m=float(d),origin_m=start.tolist(),
                **metric(z[row,col],room),nominal_dip_deg=float(np.degrees(np.arcsin(-b[1,1]))),
                possible_dip_deg=[float(min(angles)),float(max(angles))],
                possible_scale_at_free_dip=[float(min_scale),float(ranges.max()/d)],
                scale_at_fixed_dip=[float(a0/d),float(a1/d)] if a0<=a1 else None,
                angles_at_nominal_depth_possible=bool(min_scale<=1<=ranges.max()/d)))
        return dict(pixels=count,peak_bin=float(peak),n_at_peak=len(pts),locations=pts)
    q=top(zone)
    refpoints=map_screen(cs,c)
    return dict(centroid=metric(center,room),color_area_bounds=envelope(corners(np.array(reader['minmax'])),c,room),
                map_peak=metric(map_screen(np.array(reader['peak']),c),room),
                centroid_bounds=envelope([point],c,room),target_patch=q,king_interior=top(box_mask),
                height_band=top(in_band),cursor=metric(np.median(refpoints,axis=0),room),
                cursor_bounds=envelope(cs,c,room),cursor_undisturbed=refpoints.tolist(),
                guide_interval_m=[43,70],king_box_m=room.tolist())
def match(frame,c,zplane):
    # the center around the pointer is held out from image matching.
    y,x=np.mgrid[311:513,601:941]
    o,m=axes(c)
    z=map_screen(np.stack([x,y],axis=-1),zplane)
    uv=np.einsum('ij,abj->abi',np.linalg.inv(m),z-o)
    use=(uv[:,:,0]>5)&(uv[:,:,0]<69)&(uv[:,:,1]>4)&(uv[:,:,1]<95)
    use&=(abs(z[:,:,1,None]-np.array([21.5,43.,70.]))>2.6).all(-1)
    use&=~((x>=778)&(x<=870)&(y>=332)&(y<=433))
    use&=z[:,:,1]>4.
    raw=base64.b64decode(c['texture'].split(',')[1],validate=True)
    data=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB')).astype(float)
    def endpoint(d):
        return np.stack((d[:,:,0]-d[:,:,1],d[:,:,0]+d[:,:,2]-2.*d[:,:,1]),axis=-1)
    basis=endpoint(data)
    observed=endpoint(frame[y,x])[use]
    x=x[use];y=y[use]
    full=[]
    for dx,dy in itertools.product(range(-4,5),repeat=2):
        p=map_screen(np.stack([x-dx,y-dy],axis=-1),zplane)
        xy=np.einsum('ij,kj->ki',np.linalg.inv(m),p-o)
        assert np.isfinite(xy).all()
        i=np.rint(xy[:,0]).astype(int)
        j=np.rint((xy[:,1]-.075)/.05).astype(int)
        assert j.min()>=0 and i.min()>=0 and j.max()<1999 and i.max()<73
        pred=basis[j,i]
        r=[float(np.corrcoef(pred[:,idx],observed[:,idx])[0,1]) for idx in (0,1)]
        full.append([dx,dy,*r])
    return dict(n=len(x),columns=['shift_x','shift_y','red_green_r','red_plus_blue_less_twice_green_r'],
                no_shift=full[40],best=[max(full,key=lambda a:a[t]) for t in (2,3)],surface=full)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'pointer_results.json')
    args=parser.parse_args()
    model=read(args.model)
    blue=model['curtains'][1]
    old,new,shots,stamps=frames(args.video)
    track=[locate(old,k) for k in shots]
    coords=np.array([v[:2] for v in track if v])
    assert len(coords)>=15
    result=patch_measure(blue,pink(old),coords)
    scale=float((AXIS[2]-AXIS[0])/72.)
    s=np.array(model['model']['core_base'])
    base_span=scale*np.ptp(s[:,0])
    receipt=dict(plan=PLAN,script=sha(Path(__file__)),swap_code=sha(HERE/'swap.py'),
                 pts=stamps,frame_size=[1280,720],tips_xy_pixels=track,median_tip=np.median(coords,0).tolist(),
                 primary=pink(old),secondary=pink(new),axis_read=rulers(old),px_per_m=[scale,float((AXIS[1]-AXIS[3])/blue['xyz'][-1][2])],
                 west_edge_check=float(AXIS[0]+base_span),mapped=result,
                 comparisons={c['id']:match(old,c,blue) for c in model['curtains']})
    for k in ['primary','median_tip','axis_read','west_edge_check']:print(k,receipt[k])
    for k in ['centroid','cursor','cursor_bounds','color_area_bounds']:print(k,result[k])
    for k in ['target_patch','king_interior','height_band']:
        a=result[k]
        print(k,a['peak_bin'],a['n_at_peak'],a['locations'][0]['east_height_m'])
    for k,v in receipt['comparisons'].items():print(k,v['no_shift'],v['best'])
    args.out.write_text(json.dumps(receipt,indent=1,allow_nan=False)+'\n')


if __name__=='__main__': main()

