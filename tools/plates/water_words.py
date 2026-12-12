"""Timing sensitivity for a gesture, plus color-bar inversion. See water_words_plan.json."""
from argparse import ArgumentParser
from pathlib import Path
import json,hashlib
from PIL import Image
from scipy.spatial import cKDTree
import av,cv2,numpy as np
cv2.setNumThreads(1)
here=Path(__file__).resolve().parent
p=here/'water_words_plan.json'
plan=json.loads(p.read_bytes())
src=json.loads((here/'water_plan.json').read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def depth(y,ticks):
    a,b=ticks
    return (y-a)*600/(b-a)

def locate(v,b,x0,y0):
    d=cv2.absdiff(v,b)
    d[d<32]=0
    s=cv2.boxFilter(d.astype('f'),cv2.CV_32F,(25,31),normalize=False,borderType=cv2.BORDER_CONSTANT)
    _,height,_,(x,y)=cv2.minMaxLoc(s)
    cv2.circle(s,(x,y),36,0,-1)
    runner=cv2.minMaxLoc(s)[1]
    l=max(x-14,0);t=max(y-17,0)
    window=d[t:y+18,l:x+15]
    n=int((window>0).sum())
    if n<1:return x0+x,y0+y,0,0
    m=cv2.moments(window)
    return x0+l+m['m10']/m['m00'],y0+t+m['m01']/m['m00'],n,height/max(1,runner)

def frames(file,a,b,rect):
    x,y,r,d=rect
    with av.open(str(file)) as stream:
        v=stream.streams.video[0];v.thread_count=1
        stream.seek(int((a-src['clip'][0])*1e6))
        for f in stream.decode(v):
            t=f.time+src['clip'][0]
            if t<a-.005:continue
            if t>=b-.005:break
            yield t,f.to_ndarray(format='gray')[y:d,x:r].copy()

def track(file,first):
    # analysis An independent change detector can find the marker over bright colors where the cross template mistook texture for motion.
    rows=[]
    for j,((a,b),rect) in enumerate(zip(plan['windows'],plan['rectangles'])):
        batch=list(frames(file,a,b,rect))
        dark=np.median([im for _,im in batch[::37]],axis=0).astype('uint8')
        old=[q for q in first['rows'] if a-.005<=q['sec']<b-.005]
        assert len({(q['scale'],*q['anchor_xy']) for q in old})==1
        u,v=old[0]['anchor_xy']
        s=old[0]['scale']
        assert min(q['r'] for q in old)>=.8
        for t,g in batch:
            x,y,n,r=locate(g,dark,*rect[:2])
            rows.append(dict(group=j,t=t,x=x,y=y,pixels=n,ratio=r,registration=(u,v,s)))
        del batch
    mark=min(rows,key=lambda r:abs(r['t']-3188))
    assert mark['pixels']>=80 and mark['ratio']>=1.4
    dx=662-mark['x'];dy=610-mark['y']
    assert max(abs(dx),abs(dy))<=9
    first_err=[]
    for r in rows:
        j=r['group']
        x=r['x']+dx;y=r['y']+dy
        u,v,s=r['registration']
        rx,ry=621+(x-u)/s,521+(y-v)/s
        ok=r['pixels']>=80 and r['ratio']>=1.4 and 610<=rx<1058 and 342<=ry<1012
        r.update(ok=ok,cx=x,cy=y,reference_x=rx,reference_y=ry,depth=depth(y,plan['raw_ticks'][j]),
                 edge_origin=depth(y,plan['edges'][j]),registered_depth=depth(ry,plan['raw_ticks'][0]))
        if ok:
            old=min(first['rows'],key=lambda f:abs(f['sec']-r['t']))
            if old['good'] and abs(old['sec']-r['t'])<.006:
                e=np.hypot(old['screen'][0]-x,old['screen'][1]-y)
                first_err.append(float(e))
    return rows,dict(offset=[dx,dy],n=len(first_err),distance_px_p50_90_max=np.quantile(first_err,[.50,.90,1]).tolist())

def describe(rows,t):
    at=min(rows,key=lambda r:abs(r['t']-t))
    out=dict(t=t,dt=at['t']-t,valid=at['ok'])
    if at['ok']:
        for k in ['cx','cy','reference_x','reference_y','depth','edge_origin','registered_depth']:
            out[k]=at[k]
    for width in [.10,.50]:
        items=[r for r in rows if abs(r['t']-t)<=width+1.e-6]
        d=[q['depth'] for q in items if q['ok']]
        out[str(width)]=dict(n=len(items),used=len(d),p10_50_90=np.percentile(d,[10,50,90]).tolist() if d else [])
    return out

def words(rows):
    out=[dict(**describe(rows,t),role=role) for t,role in plan['words']]
    shifts=[]
    for d in range(-10,11):
        picks=[describe(rows,t+d/10.) for t,k in plan['words'] if k=='start']
        z=[u.get('depth') for u in picks]
        record=dict(offset=d/10,positions=z)
        if None not in z:record.update(median=float(np.median(z)),span=float(np.ptp(z)))
        shifts.append(record)
    return dict(deictics=out,sensitivity=shifts)

def color(first,last):
    upper=np.median(first[313:983,1073:1082],axis=1)
    lower=np.median(last[812:894,1227:1236],axis=1)
    values=np.r_[np.linspace(.95,.50,len(upper)),np.linspace(.50,.45,len(lower)+1)[1:]]
    tree=cKDTree(np.vstack([upper,lower]))
    # The last four rows include the lower black border. Row 1010 has no usable match in the left third.
    distance,index=tree.query(first[351:1008,614:1054].astype(float))
    rates=values[index]
    def drop(a,b,cut):
        v=rates[:,a:b]
        good=distance[:,a:b]<=cut
        n=good.sum(axis=1)
        y=np.where(good,v,0.).sum(1)/np.maximum(n,1)
        if n.min()==0:raise ValueError('unmeasured row')
        records=[]
        for m in [40,20,80]:
            h=round(m*372.5/600)
            windows=np.arange(h,len(y)-h+1)
            change=np.array([y[i-h:i].mean()-y[i:i+h].mean() for i in windows])
            k=change.argmax()
            def near(d):
                i=int(np.argmin(abs(windows*600/372.5-d)))
                return dict(drop=float(change[i]),rank=int((change>change[i]).sum()+1))
            records.append(dict(width=m,strongest_at=float(windows[k]*600/372.5),peak=float(change[k]),
                            at110=near(110),at648=near(648),n=len(windows)))
        return dict(coverage=float(good.mean()),min_row_coverage=float(n.min()/(b-a)),columns=[614+a,613+b],drops=records)
    return {str(m):[drop(a,b,m) for a,b in [(0,440),(0,147),(147,293),(293,440)]] for m in [60,40,100]}

def main():
    ap=ArgumentParser()
    for k in ['clip','ref','last','out']:
        ap.add_argument('--'+k,type=Path,required=True)
    arg=ap.parse_args()
    primary=here/'water_results.json'
    assert sha(arg.clip)==src['sha256'] and sha(arg.ref)==src['ref_sha256'] and sha(primary)==plan['primary']
    assert sha(arg.last)==plan['ref3285_sha256']
    r,q=track(arg.clip,json.loads(primary.read_bytes()))
    w=words(r)
    im=lambda p:np.array(Image.open(p).convert('RGB'))
    data=dict(source=plan['source'],words_plan=sha(p),cursor=q,rows_inclusive=[351,1007],times=w,colors=color(im(arg.ref),im(arg.last)),steps=len(r),
              samples=[[round(v['t'],5),int(v['ok']),round(v['cx'],2),round(v['cy'],2),round(v['depth'],2),v['pixels'],round(v['ratio'],2)] for v in r],
              columns=['time_s','used','x','y','display_depth_m','changed_pixels','peak_ratio'])
    arg.out.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print(sha(arg.out),q)
if __name__=='__main__':main()


