"""Location of the red pointer in the debate and identity of the Osiris comparison image.
https://www.youtube.com/watch?v=a48zIgyWILg&t=2667s
https://www.youtube.com/watch?v=i4dbLZTJjZY&t=4258s
See screen_paths_plan.json. Local image inputs are not redistributed.
"""
from pathlib import Path
import hashlib
import json
from argparse import ArgumentParser
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.optimize import least_squares
import numpy as np

HERE=Path(__file__).resolve().parent
PLAN=HERE/'screen_paths_plan.json'
SPEC=json.loads(PLAN.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(PLAN)=='2b90e5a30dff0763f71b1c14a8d31c9b82f2b49c1c5d3a84fe2af1c306474650'
TICKS_X=[[1630,1564,1500,1436,1371,1306,1241,1176],[1628,1565,1499,1435,1370,1305,1241,1178]]
TICKS_Y=[[600,536,471],[598,533,469]]


def scan_frames(d,vid,t):
    f=d/vid/f'{t:06d}.jpg'
    a=Image.open(f).convert('RGB')
    assert 9*a.width==16*a.height
    return np.asarray(a,dtype=float),dict(vid=vid,second=t,hash=digest(f),width=a.width,height=a.height)


def arrow(d):
    # the larger and smaller captures are two resolutions of one slide. Scale pixel centers to the 1920-pixel map.
    overlap=HERE/SPEC['forepaw']['grid']
    old=json.loads(overlap.read_bytes())
    collar=np.array(old['drill_collar_WN_m'])
    ties=np.array([[v['west'],v['north']] for v in old['other_placements']])
    tips=[]
    record=[]
    probes=[60,90,120,150]
    for t in SPEC['forepaw']['repeat']:
        a,src=scan_frames(d,'a48zIgyWILg',t)
        m=1920/a.shape[1]
        colors=a[:,:,0]-np.maximum(a[:,:,1],a[:,:,2])
        pts=[]
        for cutoff in probes:
            y,x=np.where((colors>cutoff)&(a[:,:,0]>140))
            x,y=(np.stack([x,y])+.5)*m-.5
            ok=(x>1520)&(x<1620)&(y>250)&(y<435)
            ytip=np.max(y[ok])
            xtip=np.mean(x[ok&(y>=ytip-2)])
            pts.append([xtip,ytip])
        record.append(dict(frame=src,tip_xy=pts))
        tips.extend(pts)
    # Ticks in increasing distance order. Independently read bottom/top for west, right/left for north.
    fits=[]
    for axis,marked in enumerate([TICKS_X,TICKS_Y]):
        values=[]
        for marks in marked:
            scale,intercept=np.polyfit(np.arange(len(marks))*10.,marks,1)
            val=(np.array(tips)[:,axis]-intercept)/scale
            values.append(val)
        fits.append(np.array(values))
    xy=np.array([[x,y] for row in range(len(tips)) for x in fits[0][:,row] for y in fits[1][:,row]])
    center=np.median(xy,axis=0)
    dx=xy[:,None,:]-ties[None,:,:]
    dn=np.linalg.norm(dx,axis=-1)
    return dict(grid=digest(overlap),ticks=[TICKS_X,TICKS_Y],criteria=probes,readings=record,
                arrow_range_WN_m=[xy.min(axis=0),xy.max(axis=0)],median_WN_m=center,
                film_WN_m=collar,arrow_minus_collar_WN_m=center-collar,
                distances_m=[dn.min(),np.linalg.norm(center-collar),dn.max()],
                count=len(dx)*len(ties),note='The arrow is an annotation without stated positional accuracy. Its tip may point towards an area or may have been placed to avoid hiding the drawing. It cannot set a bore position.')


def corr(a,b):
    return float(np.corrcoef(a.flatten(),b.flatten())[0,1])


def take(a,x,y):
    return np.stack([map_coordinates(ch,[y,x],order=1,mode='nearest') for ch in a.transpose(2,0,1)],axis=-1)


def match(src,b):
    # Fit only the upper part of the two appearances. Test on the patch and lower panel without another shift.
    h,w,_=b.shape
    old=np.array(src.shape[:2])
    base=(old-1)/np.array([h-1,w-1])
    start=np.array([base[1],base[0],0.,0.])
    low=start-[.13,.13,19,19]
    high=start+[.13,.13,19,19]
    ref=gaussian_filter(src,(1.9,1.9,0))
    bank=gaussian_filter(b,(.65,.65,0))
    center=int(.55*h)
    y,x=np.mgrid[6:center-5:3,7:w-7:3]
    def error(p):
        sx,sy,l,r=p
        return (take(ref,x*sx+l,y*sy+r)-bank[y,x]).ravel()
    f=least_squares(error,start,bounds=(low,high),loss='soft_l1',f_scale=18)
    assert f.success and np.all(f.active_mask==0),f.message
    sx,sy,l,r=f.x
    yy,xx=np.mgrid[center+8:h-10,10:w-10]
    x=xx*sx+l
    y=yy*sy+r
    assert x.min()>0 and y.min()>.55*len(src) and x.max()<src.shape[1] and y.max()<len(src)
    ref=gaussian_filter(src,(1.,1.,0))
    prediction=take(ref,x,y)
    truth=b[yy,xx]
    def scores(t):return [corr(truth,t),corr(truth[:,:,1],t[:,:,1])]
    null=[scores(prediction[::-1]),scores(prediction[:,::-1])]
    shifts={str(k):scores(np.roll(prediction,k,axis=0)) for k in [-48,-32,-16,16,32,48]}
    cells=json.loads((HERE/'extension_plan.json').read_bytes())['spot_box']
    x1,y1,x2,y2=cells
    q=np.flatnonzero(((np.arange(w)*sx+l)>=x1)&((np.arange(w)*sx+l)<x2))
    ax=np.arange(h)*sy+r
    patch=np.flatnonzero((ax>=y1-12)&(ax<=y2+12)&(np.median(b[:,q,1],axis=1)<55))
    assert len(patch)>=5
    return dict(held_RGB_green=scores(prediction),flip_y_x=null,roll_rows=shifts,scale_xy=[sx,sy],shift_xy=[l,r],
                lower_held_out=[int(yy.min()),int(yy.max())],first_row_reference=float(y.min()),
                patch_rows_local=patch,dark_row_reference=np.mean(ax[patch]),coarse_ratio_yx=base)

def run(d):
    ext=json.loads((HERE/'extension_plan.json').read_bytes())
    first=json.loads((HERE/'extension_results.json').read_bytes())
    a,early=scan_frames(d,'oBfenaiMRA8',2700)
    assert early['hash']==first['source_sha256']
    x,y,r,b=ext['crop']
    raw=a[y:b,x:r]
    x,y,r,b=SPEC['osiris']['panel']
    reads=[]
    for sec in [4258,4276]:
        mat,rec=scan_frames(d,'i4dbLZTJjZY',sec)
        assert mat.shape==a.shape
        result=match(raw,mat[y:b,x:r])
        delta=result['dark_row_reference']-first['measured']['target_y']
        reads.append(dict(frame=rec,measurement=result,offset_from_earlier_row_px=delta))
        print(sec,result['held_RGB_green'],delta)
    red=arrow(d)
    print(red['median_WN_m'],red['distances_m'])
    return dict(plan=digest(PLAN),primary=early,comparison=reads,red=red,
                units='Pixel centers in RGB video frames. The correlation is computed only on the lower holdout. The arrow grid reads west and north in meters against the displayed ticks.',
                caution='The same graphic can be broadcast more than once. The score measures graphic correspondence. It cannot establish sensor identity or independent archaeological confirmation.')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--frames',type=Path,required=True)
    p.add_argument('--out',type=Path,default=HERE/'screen_paths.json')
    a=p.parse_args()
    r=run(a.frames)
    a.out.write_text(json.dumps(r,indent=1,default=lambda x:x.tolist(),allow_nan=False)+'\n')
    print(digest(a.out))
