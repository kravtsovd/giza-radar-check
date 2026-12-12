"""Where does the pointer go in two water exchanges? Run with blue_plan.json and the original screenshots."""
from argparse import ArgumentParser
import json
import av
import cv2
import numpy as np
from relabel import HERE,Path,Image,sha,fit,maps,similarity,minimize,unpack,plan as prev
cv2.setNumThreads(1)
p=json.loads((HERE/'blue_plan.json').read_bytes())
rp=HERE/'relabel_results.json'
channel=json.loads(rp.read_bytes())['channels'][1]
x0,y0=280,192

def chunks(clip):
    # PTS is the start of the frame. Use the same rule as the enlarged manual stills.
    assert sha(clip)==p['clip_sha256']
    start,end,w,h=p['clip']
    out={}
    with av.open(str(clip)) as src:
        tr=src.streams.video[0]
        tr.thread_count=1
        assert (tr.width,tr.height)==(w,h) and tr.start_time==0
        for a,b in p['windows']:
            src.seek(int(1e6*(a-start-.05)))
            for f in src.decode(tr):
                t=f.time+start
                if t>b:break
                if t<a:continue
                out[t]=f.to_ndarray(format='rgb24')[y0:440,x0:455].copy()
    return out

def isolate(raw):
    loc=next(t for t in raw if t>=12491-.008)
    gray=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    ref=gray(raw[loc]).astype(float)
    kept={};errors=[]
    for t,f in raw.items():
        lum=gray(f)
        error=np.median(np.abs(lum[20:232,16:151]-ref[20:232,16:151]))
        errors.append((t,error))
        if error<=10:kept[t]=lum
    keys=list(kept)[::5]
    if len(keys)<8:raise RuntimeError('no stable panel')
    back=np.median([raw[t] for t in keys],axis=0).astype(np.uint8)
    print(len(raw),len(kept),max(x[1] for x in errors))
    return back,{t:a.astype(np.float32)-gray(back) for t,a in kept.items()},gray(back),errors

def calibrate(back,lum,ref):
    # fit on the upper portion only. Test texture in unseen rows without another fit.
    assert sha(ref)==p['reference_sha256']
    base=np.asarray(Image.open(ref).convert('RGB'),dtype=float)
    src=np.array(p['corners_xy'],np.float32)-np.array([[x0,y0]],np.float32)
    dst=np.float32([[0,0],[99,0],[99,187],[0,187]])
    T=cv2.getPerspectiveTransform(src,dst)
    rect=cv2.warpPerspective(back,T,(100,188))
    parent=maps(rect.astype(float),[0,0,100,188])
    line=np.mean(lum[:,302-x0:313-x0],axis=1)
    ticks=[u-6+line[u-y0-6:u-y0+7].argmin() for u in [259,288,318,349,378,409]]
    m=fit(np.arange(500,3001,500),ticks)
    results=[]
    for name,box in zip(('horizontal','vertical','oblique'),prev['pixels']):
        dst=maps(base,box)
        upper,loss=similarity(parent,dst,(.04,.48))
        lower,_=similarity(parent,dst,(.52,.96))
        init=[1.,1.,0.,0.]
        res=minimize(loss,init,method='Powell',bounds=[(.965,1.035),(.965,1.035),(-.023,.023),(-.023,.023)],options={'xtol':1e-5,'ftol':1e-7})
        if not res.success:raise RuntimeError('alignment did not converge')
        after=lower(res.x)
        results.append(dict(channel=name,rect=box,identity_upper=upper(init)['texture'],identity_lower=lower(init)['texture'],
            aligned_upper=upper(res.x)['texture'],aligned_lower=after['texture'],alternatives=after['controls'],parameters=res.x))
    q=results[1]
    better=max([k['aligned_lower'] for k in results[::2]]+list(q['alternatives'].values()))
    good=bool(q['aligned_lower']>max(.3,better) and channel['pass_display_transfer'])
    print([r['aligned_lower'] for r in results],better,good)
    _,b,_,d=q['parameters'];box=q['rect'];refcal=channel['tick_fit']
    def read(x,y):
        # the photographed ticks sit on the left. Correct the local tilt before taking a reading.
        pt=T@np.array([x-x0,y-y0,1.])
        v=pt[1]/pt[2]
        l=T@np.array([307.-x0,y-y0,1.])
        left_y=y+(v-l[1]/l[2])
        i=(left_y-m['offset'])/m['slope']
        cy=box[1]+((v/187.-.5)*b+.5+d)*(box[3]-box[1]-1)
        j=(cy-refcal['offset'])/refcal['slope']
        r=dict(index=i,via_texture=j,x_panel=pt[0]/pt[2],y_panel=v)
        if good:
            for k in ('text_centers','top_zero'):
                r[k+'_m']=i*channel[k]['m_per_label_px']+channel[k]['z0_m']
                r[k+'_from_texture_m']=j*channel[k]['m_per_label_px']+channel[k]['z0_m']
        return r
    control=[read(307,y) for y in ticks]
    return read,dict(ticks_in_frame_y=ticks,ticks_x=307,label_fit=m,samples=control,panels=results,strongest_control=better,pass_borrowed_scale=good,transform=T)

def locate(diffs,read):
    # read the white tip, not the dark center of the arrow.
    def nearest(t):return next(s for s in diffs if s>=t-.008)
    templates=[]
    for sec,x,y in [(12491,398,262),(12509,366,356)]:
        f=diffs[nearest(sec)]
        templates.append(f[y-1-y0:y+12-y0,x-2-x0:x+10-x0].copy())
    rows=[]
    for t,diff in diffs.items():
        work=diff[210-y0:433-y0,297-x0:439-x0]
        shape=[cv2.matchTemplate(work,r,cv2.TM_CCOEFF_NORMED) for r in templates]
        z=np.maximum(*shape);ii,jj=np.unravel_index(np.argmax(z),z.shape)
        best=z[ii,jj]
        a,b=[np.unravel_index(np.argmax(k),k.shape) for k in shape]
        margin=z.copy()
        margin[max(0,ii-8):ii+9,max(0,jj-8):jj+9]=-1.
        nextbest=margin.max()
        spot=work[ii:ii+13,jj:jj+12];lo=spot.min();hi=spot.max()
        x=297+jj+2;y=210+ii+1
        twin=max(abs(a[0]-b[0]),abs(a[1]-b[1]))
        valid=(best>=.60 and best-nextbest>.05 and hi>=30 and lo<=-21)
        row=dict(t=t,match=best,rival=nextbest,agreement_px=twin,dxdy=[x,y],dark=lo,white=hi,detected=bool(valid))
        if valid:row.update(read(x,y))
        rows.append(row)
    return rows

def summarize(rows,errors,c,w):
    def inside(t):return c-w<=t<c+w
    part=[k for k in rows if inside(k['t'])]
    entry=[r for r in part if r['detected'] and -2<=r['x_panel']<=101 and -2<=r['y_panel']<=189]
    count=sum(inside(t) for t,e in errors)
    twins=sum(r['agreement_px']<=2 for r in entry)
    ok=len(entry)>=max(8,.65*count) and twins>=.55*len(entry)
    item=dict(cue=c,half_window=w,n=count,visible=len(part),on_panel=len(entry),agree_within_2px=twins,adequate=ok)
    if entry:
        values=lambda l:np.percentile(l,[0,10,50,90,100])
        item['summary']={k:values([r[k] for r in entry]) for k in ['index','via_texture','match','agreement_px']+[k for k in entry[0] if k.endswith('_m')]}
        item['xy']=np.percentile([r['dxdy'] for r in entry],[0,10,50,90,100],axis=0)
        item['trace_nearest']=min(entry,key=lambda r:abs(r['t']-c))
    print(c,count,len(part),len(entry),twins,ok,([round(v) for v in item['summary']['index']] if entry else []))
    return item

if __name__=='__main__':
    cli=ArgumentParser()
    for name in ['clip','ref','out']:cli.add_argument('--'+name,required=True,type=Path)
    a=cli.parse_args();raw=chunks(a.clip);back,diffs,gray,errors=isolate(raw)
    read,cal=calibrate(back,gray,a.ref)
    rows=locate(diffs,read)
    results=[summarize(rows,errors,c,w) for c,w in p['readings']]
    dy=3/cal['label_fit']['slope']
    checks=[]
    for s in [12490,12491,12491.5,12492.2,12568,12570,12572]:
        probe=next((r for r in rows if r['t']>=s-.008),None)
        checks.append([s,probe])
    o=dict(sources=p['sources'],plan_sha=sha(HERE/'blue_plan.json'),borrowed_calibration_sha=sha(rp),
           calibrations=cal,three_frame_pixels_index=dy,three_pixels_m_if_borrowed=dy*channel['text_centers']['m_per_label_px'] if cal['pass_borrowed_scale'] else None,
           frames_available=len(raw),frames_on_slide=len(rows),columns=['min','p10','median','p90','max'],results=results,manual_check_times=checks,
           interpretation='Thresholds selected after watching the clips. Cursor reconstruction, not an inference about water. Rows outside the panel do not get counted for a scale reading.',
           positions=[{k:(round(float(v),4) if isinstance(v,(float,np.floating)) else v) for k,v in r.items() if k in ['t','dxdy','index','via_texture','agreement_px','match','detected']} for r in rows])
    a.out.write_text(json.dumps(o,default=unpack,allow_nan=False,indent=1)+'\n')

