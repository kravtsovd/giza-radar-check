"""Map two spoken gestures into the display labels of slide 54. See water_plan.json."""
from argparse import ArgumentParser
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw
import av,cv2
cv2.setNumThreads(1)
here=Path(__file__).resolve().parent
plan_path=here/'water_plan.json'
plan=json.loads(plan_path.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
x0,y0,x1,y1=plan['panel']
tx,ty,tx1,ty1=plan['template_box']
(_,zero),(dep,base)=plan['ticks']
rate=-dep/(base-zero)

def hp(a):
    a=a.astype(np.float32)
    return a-cv2.GaussianBlur(a,(9,9),2.)

def correlate(a,b):
    return cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)

def peak(a):
    _,q,_,(x,y)=cv2.minMaxLoc(a)
    return q,x,y

def register(a,pattern):
    # analysis Fit a visible section in both zoom states so the toolbar can obscure the plot origin.
    xoff,yoff=392,184
    field=a[yoff:987,xoff:1432]
    small=cv2.resize(field,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
    q,s,x,y=max((r,k,x*4+xoff,y*4+yoff) for k in (1,1.12) for r,x,y in
                [peak(correlate(small,cv2.resize(pattern,None,fx=k/4,fy=k/4,interpolation=cv2.INTER_AREA)))])
    top=None
    for k in [s-.008,s-.004,s,s+.004,s+.008]:
        tmp=cv2.resize(pattern,None,fx=k,fy=k)
        h,w=tmp.shape
        r,u,v=peak(correlate(a[y-10:y+h+10,x-10:x+w+10],tmp))
        if not top or r>top[0]:top=(r,k,x+u-10,y+v-10)
    return top

def locate(frame,pattern,template,sec):
    q,s,u,v=register(frame,pattern)
    x,y=round(u+(x0-tx)*s),round(v+(y0-ty)*s)
    z=dict(sec=round(sec,5),r=q,scale=s,box_xy=[x,y],anchor_xy=[u,v],good=False)
    if q<.80:return z
    left,top=max(x-14,0),max(y-14,0)
    inside=frame[top:round(y+s*(y1-y0))+18,left:round(x+s*(x1-x0))+14]
    b=hp(inside)
    allmaps=[]
    for k in [1,.90]:
        t=cv2.resize(template,None,fx=k,fy=k)
        out=correlate(b,t)
        f,c,d=peak(out)
        allmaps.append((f,c+round(12*k),d+round(12*k),k,round(12*k),out,t))
    f,c,d,k,off,out,t=max(allmaps,key=lambda p:p[0])
    def second(m,n):
        h,w=m.shape
        r,a=np.ogrid[:h,:w]
        return float(m[(r+n-d)**2+(a+n-c)**2>24**2].max())
    other=max(second(p[5],p[4]) for p in allmaps)
    mirror=max(peak(correlate(b,p[-1][:,::-1]))[0] for p in allmaps)
    xp=tx+(left+c-u)/s
    yp=ty+(top+d-v)/s
    good=f>=.58 and f>=other+.10 and x0<=xp<x1 and y0<=yp<y1
    z.update(good=bool(good),screen=[c+left,d+top],cursor_scale=k,match=f,runner=other,mirror=mirror,
             on_reference=[xp,yp],depth_m=(yp-zero)*rate)
    return z

def sample(path,ref,contact):
    gray=cv2.cvtColor(ref,cv2.COLOR_RGB2GRAY)
    template=hp(gray[590:642,642:682])[8:42,8:32]
    pattern=gray[ty:ty1,tx:tx1]
    pts=plan['samples']
    rows=[]
    clips=[]
    with av.open(str(path)) as f:
        v=f.streams.video[0];v.thread_count=1
        origin=plan['clip'][0]
        for a,b in zip(pts[::2],pts[1::2]):
            f.seek(int((a-origin)*1e6))
            target=a
            for frame in f.decode(v):
                sec=origin+frame.time
                if sec<target-.008:continue
                if sec>=b-.008:break
                g=frame.to_ndarray(format='gray')
                r=locate(g,pattern,template,sec)
                rows.append(r)
                if contact and 'screen' in r and (abs(target-round(target))<.001 or any(t['onset']-.5<=target<=t['end'] for t in plan['timed_cues'])):
                    x,y=r['screen']
                    img=Image.fromarray(frame.to_ndarray(format='rgb24')).crop((x-37,y-34,x+37,y+40))
                    clips.append((img,str(round(sec,1))+' '+('+' if r['good'] else '-')))
                target+=plan['interval']
    if contact and clips:
        n=12
        grid=Image.new('RGB',(n*78,((len(clips)+n-1)//n)*88))
        draw=ImageDraw.Draw(grid)
        for i,(p,t) in enumerate(clips):
            x,y=i%n*78,i//n*88
            grid.paste(p,(x,y))
            draw.text((x+5,y+73),t,fill='white')
        grid.save(contact)
    return rows

def span(rows,a,b):
    # Times are nominal 0.2 s samples inside [a,b), separate from the frames' real presentation times.
    items=[t for t in rows if a-1e-6<=round(t['sec']*5)/5<b-1e-6]
    ok=[t for t in items if t['good']]
    r=dict(period=[a,b],n=len(items),used=len(ok),registered=sum(t['r']>=.8 for t in items))
    if not ok:return r
    z=np.array([t['depth_m'] for t in ok])
    x=np.array([t['on_reference'][0] for t in ok])
    r.update(lo=float(z.min()),hi=float(z.max()),med=float(np.median(z)),span=float(z.ptp() if hasattr(z,'ptp') else np.ptp(z)),
             x_bounds=[float(x.min()),float(x.max())],stronger_than_mirror=sum(t['match']>t['mirror'] for t in ok))
    return r

def transitions(img,left,right):
    a,b=max(x0+4,round(left)),min(x1-4,round(right)+1)
    assert b>a
    area=img[:,a:b].astype(float)
    profile=((area[:,:,0]-area[:,:,2])/255).mean(1)
    bottom=y1-4
    results=[]
    for meters in [40,20,80]:
        step=round(meters/rate)
        rows=np.arange(zero+step,bottom-step+1)
        diff=np.array([profile[i-step:i].mean()-profile[i:i+step].mean() for i in rows])
        k=int(diff.argmax())
        d=(rows[k]-zero)*rate
        idx=np.argmin(abs((rows-zero)*rate-648))
        results.append(dict(half_width_m=meters,screen_row=int(rows[k]),drop=float(diff[k]),depth_m=float(d),
                            delta_from_648=float(d-648),drop_at_648=float(diff[idx]),rank_at_648=int((diff>diff[idx]).sum()+1),
                            count=len(rows)))
    return dict(columns=[a,b-1],transitions=results)

def report(rows,img):
    views=[span(rows,t['onset'],t['following']) for t in plan['timed_cues']]
    adjacent=[{choice:span(rows,t['onset']+a,t[key]+a) for choice,a,key in
              [('long',0,'end'),('earlier',-1,'following'),('later',1,'following')]} for t in plan['timed_cues']]
    close=all(r['used']*2>=r['n'] and 'span' in r and r['span']<=40 for r in views) and abs(views[0]['med']-views[1]['med'])<=20
    return dict(primary=views,sensitivity=adjacent,consistent=bool(close),overview=transitions(img,x0,x1-1),
           local=[transitions(img,*r['x_bounds']) if r['used'] else None for r in views])

def main():
    p=ArgumentParser()
    for name in ['clip','ref','out','contact','reuse']:
        p.add_argument('--'+name,type=Path,required=name not in ['contact','reuse'])
    a=p.parse_args()
    assert sha(a.clip)==plan['sha256'] and sha(a.ref)==plan['ref_sha256']
    ref=np.asarray(Image.open(a.ref).convert('RGB'))
    rows=sample(a.clip,ref,a.contact) if not a.reuse else json.loads(a.reuse.read_text())['rows']
    assert len(rows)==300 and all(abs(round(t['sec']*5)/5-t['sec'])<.041 for t in rows)
    out=dict(source=plan['source'],plan=sha(plan_path),n=len(rows),held=report(rows,ref),rows=rows)
    a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(sha(a.out),out['held']['consistent'])
if __name__=='__main__':main()

