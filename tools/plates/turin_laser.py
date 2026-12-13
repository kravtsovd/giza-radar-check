"""Cross-read the pointer and the unlabelled scale in the October 2026 Turin talk.

https://www.youtube.com/watch?v=GTfgqGklnJQ&t=811s
https://www.youtube.com/watch?v=fVsOidEbDYI&t=44s

Supply the 1920 by 1080 video excerpt beginning at 730 seconds or the full
file with --offset 0. Both use seconds from the start of the public talk.
The pointer locates attention. It is not a ruler or a new range measurement.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy import ndimage


TALK='https://www.youtube.com/watch?v=GTfgqGklnJQ&t=811s'
DECK='https://www.youtube.com/watch?v=fVsOidEbDYI&t=44s'
# register the printed panel by its four corners without fitting the black strokes or the laser.
DISPLAY=np.array([[969.,230.],[1433.,231.],[1433.,740.],[974.,741.]])
SOURCE=np.array([[1037.,12.],[1822.,15.],[1822.,875.],[1043.,879.]])
TESTS=[[1256,248],[1256,322],[1258,343],[1063,301],[1429,307]]
MARKS=[[1523,39],[1523,169],[1526,206],[1196,134],[1813,145]]
HEIGHT=137.
Y_TICKS=[92.5,175.5,259,341.5,424.5,507,589,671.5,753.5,835]
OUT=Path(__file__).with_name('turin_laser.json')


def project(xy):
    eq=[]
    for (x,y),(u,v) in zip(DISPLAY,SOURCE):
        eq.extend([[x,y,1.,0.,0.,0.,-x*u,-y*u],[0.,0.,0.,x,y,1.,-x*v,-y*v]])
    h=np.append(np.linalg.solve(eq,SOURCE.ravel()),1.).reshape(3,3)
    z=np.column_stack((xy,np.ones(len(xy))))@h.T
    return z[:,:2]/z[:,2:]


def measure(clip,offset):
    import av
    stream=av.open(str(clip))
    video=stream.streams.video[0]
    assert (video.width,video.height)==(1920,1080)
    video.thread_count=1
    stream.seek(int((800-offset)*1.e6))
    samples=[]
    x,y=969,230
    count=0
    for frame in stream.decode(video):
        t=frame.time+offset
        if t<799.999:
            continue
        if t>=842.999:
            break
        # A bright green core, bounded by the plotted image. Test the centroid with two independent cut levels.
        im=frame.to_ndarray(format='rgb24')[y:741,x:1434]
        r,g,b=im.astype(np.int16).transpose(2,0,1)
        count+=1
        points=[]
        for cut in (190,215):
            mask=(g>=cut)&(g-r>14)&(g-b>8)
            blobs,n=ndimage.label(mask,np.ones((3,3),bool))
            if not n:
                break
            hist=np.bincount(blobs.ravel())
            winner=int(hist[1:].argmax()+1)
            i,j=np.where(blobs==winner)
            if not 4<=len(j)<=900:
                break
            points.append([j.mean()+x,i.mean()+y,len(j)])
        if len(points)==2 and np.linalg.norm(np.subtract(*points)[:2])<6.:
            raw=np.mean(points,axis=0)
            samples.append([t,*raw[:2],*project(raw[None,:2])[0],*np.asarray(points)[:,2]])
    stream.close()
    return np.asarray(samples),count


def summary(p):
    return dict(n=len(p),first=float(p[0,0]),last=float(p[-1,0]),
                xy_median=np.median(p[:,3:5],axis=0).tolist(),
                range_x=[float(p[:,3].min()),float(p[:,3].max())],
                range_y=[float(p[:,4].min()),float(p[:,4].max())])


def analysis(a,pts,n):
    tracking=np.linalg.norm(project(TESTS)-MARKS,axis=1)
    np.testing.assert_allclose(project(DISPLAY),SOURCE,rtol=0.,atol=1.e-8)
    assert n>900 and len(pts)>300 and max(tracking)<6.
    coef=np.polyfit(np.arange(50,501,50),Y_TICKS,1)
    tests={}
    for key,base in [('elbow',169.),('vertex',206.)]:
        apex=39.
        depth=HEIGHT*(875.-base)/(base-apex)
        corners=[HEIGHT*(v-u)/(u-y) for u in (base-4.,base+4.)
                 for y in (apex-4.,apex+4.) for v in (871.,879.)]
        tests[key]=dict(base_y=base, ruler_px=base-apex, per_pixel=HEIGHT/(base-apex),
                        below_base_to_bottom_m=depth,below_base_range_with_4px_changes=[min(corners),max(corners)],
                        from_apex_m=HEIGHT+depth,whole_panel_m=HEIGHT*(875-17)/(base-apex),
                        to_label_500_m=HEIGHT*(Y_TICKS[-1]-base)/(base-apex),
                        needed_height_px_1200_1300=[HEIGHT*(875.-base)/v for v in [1200.,1300.]],
                        factor_for_1200_1300=[v/depth for v in (1200.,1300.)])
    gestures={}
    for tag,start,stop in [('early_ruler',808.,815.),('long_1',821.,828.),('late_ruler',828.,830.5),('long_2',830.5,833.)]:
        arr=pts[(pts[:,0]>=start)&(pts[:,0]<stop)]
        y=arr[:,4]
        gestures[tag]=dict(start=start,stop_exclusive=stop,**summary(arr),p05_p95_y=np.percentile(y,[5,95]).tolist(),
                           span_px=float(np.ptp(y)))
    aim={}
    for h in ('early_ruler','late_ruler'):
        for seq in ('long_1','long_2'):
            slope=HEIGHT/gestures[h]['span_px']
            aim[h+'_'+seq]=dict(span_ratio_m=slope*gestures[seq]['span_px'],
                                 warning='Sweeps can be incomplete. Reusing a shorter stroke can inflate the result.')
    return dict(talk=TALK,deck=DECK,source_relation='The public talk links the slide sequence in its description. One talk, not independent experiments.',
                seconds_relative_to='Public talk. Extract with zero or 730 second offset at native resolution. Use presentation timestamps.',
                claim='The speaker uses 137 m as reference and estimates a total of 1200 m. He later discusses an average and different material velocities. The slide says about 1200 to 1300 m.',
                chart='1920 by 1080, x right and y down. The vertical axis has no stated metric unit. The color legend is separate.',
                speaker_assumption_m=HEIGHT,scale_code=digest(Path(__file__)),excerpt_hash=digest(a.video),
                deck_frame_sha256=digest(a.still),screen_xy=DISPLAY.tolist(),chart_xy=SOURCE.tolist(),
                checks_screen_xy=TESTS,checks_chart_xy=MARKS,reprojection_error_px=tracking.tolist(),
                tick_y=Y_TICKS,tick_value=list(range(50,501,50)),tick_fit=coef.tolist(),
                anchors=dict(apex_y=39,panel_top_y=17,panel_bottom_y=875),
                interpretations=tests,frames_scanned=n,frames_with_spot=len(pts),intervals=gestures,
                pointing_ratios=aim,pointing_is_scale=False,
                limitations='No physical vertical transform, material velocity profile, or target endpoint is specified. The camera fit is separate from the antenna geometry. Pixel arithmetic cannot resolve them.',
                columns=['time_s','screen_x','screen_y','chart_x','chart_y','area_190','area_215'],
                samples=np.round(pts,3).tolist())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('--offset',type=int,default=730)
    p.add_argument('still',type=Path)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    rows,n=measure(args.video,args.offset)
    data=json.loads(json.dumps(analysis(args,rows,n),allow_nan=False),parse_float=lambda v:round(float(v),5))
    if args.check:
        assert data==json.loads(OUT.read_bytes())
    else:
        with OUT.open('x') as f:
            f.write(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    print(n,len(rows),digest(OUT))
    print({k:t['span_px'] for k,t in data['intervals'].items()})
    print({k:t['span_ratio_m'] for k,t in data['pointing_ratios'].items()})
