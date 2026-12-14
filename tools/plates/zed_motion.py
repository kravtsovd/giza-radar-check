"""Read model space, not a tone or a wave speed, from two showings of a slide.
Run python zed_motion.py <frames_root> <output.json>. See zed_motion_plan.json.
Expects derivative JPEGs under <frames_root>/<YouTube ID>/00ssss.jpg.
Use the track above the obstacles. The final color plot is a separate object.
"""
# Keep presentation time, diagram length and physical time separate.
import argparse
import csv
import hashlib
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

HERE=Path(__file__).resolve().parent
PLACES=['Rome','Torre']
LEVELS=['low','middle','high']
VIEWS=['brightness','red_minus_blue']
SOURCE=['oXF4Y6q8bX0','YVr8nkbian8']
SECS=[range(4248,4327), range(4096,4235,2)]
# Pixel picks on full frames. End = axis boundary. Last integer = first occupied row from top.
AXIS=[[(87,289,306,106),(525,291,301,99),(942,298,286,96)],
      [[(81,173),(275,176),(271,376),(77,373),200,69],
       [(360,179),(556,182),(552,381),(357,378),199,65],
       [(631,188),(822,191),(819,382),(629,379),191,63]]]
FREQ=[4.32,432,12500,25000]
SPEED=[343,6000]


def read(root,j,t):
    f=root/SOURCE[j]/f'{t:06d}.jpg'
    a=np.asarray(Image.open(f).convert('RGB'),float)
    assert a.shape[:2]==[(720,1280),(480,854)][j], (t,a.shape)
    return a,hashlib.sha256(f.read_bytes()).hexdigest()


def extract(a,j,k):
    r=AXIS[j][k]
    if j==0:
        x,y,n,_=r
        return a[y:y+n,x:x+n]
    p,q,s,u,n,_=r
    # Almost affine. Fit all four traced corners with a projective camera.
    w=round(np.linalg.norm(np.subtract(p,q)))
    m=[];b=[]
    for (x,y),(ex,ey) in zip([(0,0),(w,0),(w,n),(0,n)],[p,q,s,u]):
        m.extend([[x,y,1,0,0,0,-ex*x,-ex*y],[0,0,0,x,y,1,-ey*x,-ey*y]])
        b.extend([ex,ey])
    h=np.r_[np.linalg.solve(m,b),1].reshape(3,3)
    y,x=np.mgrid[:n,:w]
    col,row,d=np.einsum("ij,jk->ik",h,np.stack((x,y,x*0+1)).reshape(3,-1))
    return np.array([map_coordinates(c,[row/d,col/d],order=1) for c in a.transpose(2,0,1)]).T.reshape(n,w,3)


def spans(mask):
    return np.nonzero(np.diff(np.r_[0,mask,0]))[0].reshape(-1,2)


def layer_boxes(a):
    y=a.mean(axis=2)
    dark=y<35
    bands=spans(dark.mean(axis=1)>.51)
    out=[]
    for lo,hi in bands:
        if hi-lo<15:continue
        left,right=max(spans(dark[lo:hi].mean(axis=0)>.75),key=lambda t:t[1]-t[0])
        out.append([int(v) for v in [left,lo,right,hi]])
    return out


def summary(v):
    if not len(v):return None
    return [round(float(u),5) for u in np.percentile(v,[25,50,75])]


def measure(x,full,include_columns=True,step=32):
    """Continuous frequency samples are obtained by zero-padding. They are not independent bins."""
    n,w=x.shape
    rows=np.arange(n)-(n-1)/2
    x=x-x.mean(0)
    x=x-np.outer(rows,np.einsum("i,ij->j",rows,x)/np.sum(rows**2))
    rms=np.sqrt((x*x).mean(0))
    grid=np.arange(2*step,int(n*step/2.5)+1)
    power=np.abs(np.fft.rfft(x,n*step,axis=0)[grid])**2
    function=np.median(power,axis=1)
    q=int(np.argmax(function))
    period=n*step/grid[q]
    ratios=power.max(0)/np.maximum(1.e-10,np.median(power,axis=0))
    active=(ratios>5)&(rms>5)
    peak_ratio=function[q]/max(1e-10,np.median(function))
    f=float(np.mean(active))
    ok=bool(f>=.5 and peak_ratio>5)
    def rnd(y):return round(float(y),5)
    out=dict(cycles=rnd(grid[q]/step),period_px=rnd(period),mm=rnd(50*period/full),
             ratio=rnd(peak_ratio),rms=rnd(np.median(rms)),active=rnd(f),passes=ok,
             edge=bool(q==0 or q==len(grid)-1))
    if include_columns:
        periods=n*step/grid[power.argmax(0)[active]]
        runner=np.abs(grid-grid[q])>=step
        alt=np.where(runner,function,-1).argmax()
        out.update(column_mm=summary(50*periods/full),second_ratio=rnd(function[alt]/max(function[q],1e-10)),
                   second_mm=rnd(50*n*step/full/grid[alt]))
    return out


def scans(a,j,k,t,extra):
    full,width,_=a.shape
    stop=AXIS[j][k][-1]
    y=a.mean(axis=2)
    bases=[y,a[:,:,0]-a[:,:,2]]
    margin=round(width*.1)
    out={}
    for view,v in zip(VIEWS,bases):
        row=measure(v[4:stop-4,margin:-margin],full)
        if extra and row['passes']:
            cuts=[]
            for cut in [2,6]:
                alt=measure(v[cut:stop-cut,margin:-margin],full,False)
                cuts.append(alt['mm'] if alt['passes'] else None)
            row['cuts']=cuts
        out[view]=row
    return out


def arrivals(a,b,h):
    # Screen difference against the same pane before Play. Never read pressure from this.
    n,w,_=a.shape
    m=round(w*.2)
    d=np.mean(np.abs((a-b)[:,m:-m]),axis=(1,2))
    return [round(float(np.mean(d[l:r])),3) for l,r in
           [(n*9//10,n-3),(n//2,3*n//4),(h//2,h-4),(4,h//2)]]


def collapse(rr,view):
    valid=[(t,r[view]) for t,r in rr if 'exclude' not in r]
    chosen=[(t,r) for t,r in valid if r['passes']]
    def mid(pairs):
        return dict(n=len(pairs),mm=summary([v['mm'] for t,v in pairs]))
    def split(flags):return [mid(b) for b in flags]
    vals=[v for t,v in chosen]
    periods=[r['period_px'] for r in vals]
    ret=dict(n=len(rr),available=len(valid),excluded=len(rr)-len(valid),failed=len(valid)-len(chosen),
             failed_s=[t for t,r in valid if not r['passes']],
             accepted_s=[t for t,r in chosen],all=mid(chosen),split_interleaved=split([chosen[i::2] for i in range(2)]),
             split_first_last=split([chosen[:len(chosen)//2],chosen[len(chosen)//2:]]),
             at_scan_edge=sum(x['edge'] for x in vals),
             peak_ratio=summary([x['ratio'] for x in vals]),period_px=summary(periods),
             period_below_5px=sum(v<5 for v in periods),median_rms=summary([x['rms'] for x in vals]))
    if vals and 'cuts' in vals[0]:
        ret['cuts']=[dict(n=sum(r['cuts'][i] is not None for r in vals),
                          mm=summary([r['cuts'][i] for r in vals if r['cuts'][i] is not None])) for i in [0,1]]
    return ret


def stations(root,extra):
    rows=[];hashes={};masks={}
    for j,ts in enumerate(SECS):
        who=PLACES[j]
        hashes[who]={}
        for t in ts:
            pixels,h=read(root,j,t)
            hashes[who][t]=h
            row={'s':t,'showing':who}
            if t==ts[0]:before=[extract(pixels,j,k) for k in range(3)]
            for k,what in enumerate(LEVELS):
                if j==1 and ((k==0 and t>=4178) or (k==2 and t>=4234)):
                    row[what]=dict(exclude='pane displaced or occluded' if k==0 else 'pane closed')
                    continue
                a=extract(pixels,j,k)
                if j==0 and t==ts[0]:
                    masks[what]=layer_boxes(a)
                row[what]=scans(a,j,k,t,extra)
                row[what]['change']=arrivals(a,before[k],AXIS[j][k][-1])
            rows.append(row)
    return rows,hashes,masks


def overview(rows):
    def first(rr):
        def sustained(i):
            for (t,r),(_,u) in zip(rr,rr[1:]):
                if 'change' in r and 'change' in u and r['change'][i]>10 and u['change'][i]>10:return t
            return None
        return [sustained(i) for i in range(4)]
    result={}
    for show in PLACES:
        result[show]={}
        for level in LEVELS:
            rr=[(r['s'],r[level]) for r in rows if r['showing']==show]
            by={v:collapse(rr,v) for v in VIEWS}
            by['first_large_change_lower_half_middle_then_upper_bands']=first(rr)
            result[show][level]=by
    return result

def sides(root):
    out={}
    for j,show in enumerate(PLACES):
        out[show]={}
        for k,level in enumerate(LEVELS):
            # The widest bar occupies 91 to 92 percent of a pane. Keep four percent at most.
            times=list(SECS[j]) if j==0 else [t for t in SECS[j] if not ((k==0 and t>=4178) or (k==2 and t>=4234))]
            samples=[]
            for t in times[-5:]:
                a=extract(read(root,j,t)[0],j,k)
                n,w,_=a.shape
                f=int(.04*w)-2
                assert f>3
                x=np.concatenate([a[4:-4,3:f],a[4:-4,w-f:w-3]],axis=1)
                p=dict(s=t,n=x.shape[1],outside_inner_edges=[f,w-f])
                for view,v in zip(VIEWS,[x.mean(2),x[:,:,0]-x[:,:,2]]):
                    p[view]=measure(v,n)
                samples.append(p)
            out[show][level]=dict(reads=samples,summary={view:collapse([(p['s'],p) for p in samples],view)
                                                         for view in VIEWS})
    return out



def solid(root):
    results={}
    for j,place in enumerate(PLACES):
        results[place]={}
        for k,level in enumerate(LEVELS):
            end=[4326,[4176,4234,4232][k]][j]
            start=[4312,[4112,4172,4208][k]][j]
            times=[t for t in SECS[j] if start<=t<=end]
            a=np.array([extract(read(root,j,t)[0],j,k).mean(axis=2) for t in times])
            checks=[]
            for top in [33,50,65,80]:
                h=np.mean(a<top,axis=0)>=.86
                bands=[]
                for u,w in spans(h.mean(1)>.46):
                    if w-u<8:continue
                    lo,hi=max(spans(h[u:w].mean(0)>=.6),key=lambda t:t[1]-t[0])
                    bands.append([int(u),int(w),int(hi-lo)])
                ratio=bands[-1][2]/bands[0][2] if len(bands)==4 else None
                checks.append(dict(threshold=top,bands_start_stop_width=bands,last_over_first=ratio))
            results[place][level]=dict(frames=times,checks=checks)
    return results


def consequences(report):
    scenarios=[]
    for who in PLACES:
        for what in LEVELS:
            for view in VIEWS:
                mm=report[who][what][view]['all']['mm']
                if mm is None:continue
                scenarios.append(dict(place=who,pane=what,channel=view,median_display_mm=mm[1],
                    if_axial_fundamental=[dict(v_m_per_s=v,hz=f,required_real_m_per_display_mm=v/f/mm[1],
                         real_m_for_full_panel=50*v/f/mm[1]) for v in SPEED for f in FREQ]))
    pitch=report['Rome']['high']['brightness']['all']['mm'][1]
    result=[]
    for j in [0,1]:
        px=AXIS[j][2][-2]
        fs=px/50
        folded=abs(1/pitch-round(1/pitch/fs)*fs)
        result.append(dict(pane=PLACES[j],samples_per_mm=fs,period_px=fs*pitch,
                           folded_mm=1/folded,folded_period_px=fs/folded))
    return dict(scale_scenarios=scenarios,high_brightness_fold=result,
         formula='For a hypothetical travelling plane wave parallel to the vertical axis, scale = v/(f times displayed period). If an intensity extremum appears twice per full cycle, divide this scale by two. No transmission coefficient, horizontal wave number, material or scale constraint was supplied by these plots.')


def calculate(root):
    rows,digests,boxes=stations(root,True)
    findings=overview(rows)
    return dict(schema=1,sources=SOURCE,plan='zed_motion_plan.json',axis_picks=AXIS,overview=findings,
                strip_test=sides(root),fixed_dark_masks=solid(root),conditional=consequences(findings),first_dark_boxes=boxes,
                frames_sha256=digests,measurements=rows)


def verify(obj):
    assert obj['overview']==overview(obj['measurements'])
    assert obj['conditional']==consequences(obj['overview'])
    for j,place in enumerate(PLACES):
        rows=[r for r in obj['measurements'] if r['showing']==place]
        assert [r['s'] for r in rows]==list(SECS[j])
        for pane in LEVELS:
            entry=obj['strip_test'][place][pane]
            for view in VIEWS:
                assert entry['summary'][view]==collapse([(p['s'],p) for p in entry['reads']],view)
                n=obj['overview'][place][pane][view]
                assert n['all']['n']+n['failed']+n['excluded']==len(rows)
    return len(obj['measurements'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('frames',type=Path,nargs='?')
    parser.add_argument('output',type=Path,nargs='?',default=HERE/'zed_motion.json')
    args=parser.parse_args()
    if args.frames:
        result=calculate(args.frames)
        verify(result)
        args.output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(verify(json.loads(args.output.read_text())),'samples verified')
