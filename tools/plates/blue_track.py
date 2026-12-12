"""Independent check on the cursor using the original luminance frames. Exploratory after blue.py."""
from blue import cv2,np,Path,ArgumentParser,json,HERE,sha,p,x0,y0,chunks,unpack,channel
f=HERE/'blue.json';g=HERE/'blue_check.json'
first=json.loads(f.read_bytes());manual=json.loads(g.read_bytes())

def depth(x,y):
    # evaluate the left tick at the tip's rectified height, even if the slide is tilted.
    cal=first['calibrations'];m=cal['label_fit']
    T=np.array(cal['transform'])
    v=T@np.array([x-x0,y-y0,1])
    k=v[1]/v[2]
    left=307-x0
    y_at_left=(k*(T[2,0]*left+T[2,2])-(T[1,0]*left+T[1,2]))/(T[1,1]-k*T[2,1])+y0
    return float((y_at_left-m['offset'])/m['slope'])

def detect(raw):
    # normalize inside the bounding box. Avoid a median frame in which a stationary cursor persists.
    def response(im):
        a=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)
        return a-cv2.GaussianBlur(a,(9,9),1.55)
    defs=[(12491,398,262),(12509,366,357)]
    patches=[]
    for s,x,y in defs:
        img=next(img for t,img in raw.items() if t>=s-.008)
        patches.append(response(img)[y-y0-1:y-y0+11,x-x0-2:x-x0+10])
    valid={round(row['t'],4):row for row in first['positions']}
    out=[]
    for t,img in raw.items():
        peer=valid.get(round(t,4))
        if not peer:continue
        z=response(img)[211-y0:431-y0,299-x0:437-x0]
        hh=[cv2.matchTemplate(z,q,cv2.TM_CCOEFF_NORMED) for q in patches]
        ij=[np.unravel_index(np.argmax(mat),mat.shape) for mat in hh]
        xy=[(301+j,212+i) for i,j in ij]
        m=np.mean(hh,axis=0)
        i,j=np.unravel_index(np.argmax(m),m.shape)
        x,y=301+j,212+i;mx=m[i,j]
        m[max(i-10,0):i+11,max(j-10,0):j+11]=0
        twins=np.max(np.abs(np.diff(xy,axis=0)))
        overlap=max(abs(x-peer['dxdy'][0]),abs(y-peer['dxdy'][1])) if peer['detected'] else None
        ok=(twins<=3 and mx>.48 and mx>m.max()+.05 and 311<=x<=416 and 227<=y<=420)
        out.append(dict(t=t,x=x,y=y,peak=mx,runner=m.max(),templates=twins,bg_distance=overlap,index=depth(x,y),usable=bool(ok)))
    return out

def report(rows,c,w):
    visible=[r for r in rows if c-w<=r['t']<c+w]; selected=[r for r in visible if r['usable']]
    coverage=len(selected)/max(1,len(visible))
    cross=[r['bg_distance'] for r in selected if r['bg_distance'] is not None]
    same=sum(k<=3 for k in cross)
    ok=bool(coverage>=.65 and len(selected)>=8 and len(cross)>=len(selected)*.5 and same>=.90*len(cross))
    r=dict(cue=c,half_window=w,n_visible=len(visible),n_selected=len(selected),cross_checked=len(cross),within_3px=same,agreement=ok)
    if selected:
        summary=lambda data:np.percentile(data,[0,10,50,90,100])
        i=summary([h['index'] for h in selected])
        r['index']=i
        if first['calibrations']['pass_borrowed_scale']:
            for k in ['text_centers','top_zero']:
                r[k+'_if_borrowed_m']=i*channel[k]['m_per_label_px']+channel[k]['z0_m']
    print(c,len(visible),len(selected),len(cross),same,ok,[round(h) for h in r.get('index',[])])
    return r

if __name__=='__main__':
    cli=ArgumentParser()
    for name in ('clip','out'):cli.add_argument('--'+name,required=True,type=Path)
    a=cli.parse_args()
    rows=detect(chunks(a.clip));controls=[]
    for s,x,y,i in manual['readings']:
        z=next(r for r in rows if r['t']>=s-.008)
        controls.append(dict(t=s,dx=z['x']-x,dy=z['y']-y,index_error=z['index']-i,track=z,manual_xy_to_index=depth(x,y)))
    print([(r['dx'],r['dy'],round(r['index_error']),r['track']['usable']) for r in controls])
    results=[report(rows,c,w) for c,w in p['readings']]
    more=[report(rows,c,w) for c,w in [(12492,.7),(12506.7,.55),(12559,.84),(12569.7,.7),(12576.4,.7)]]
    out=dict(url=manual['url'],prior_hash=sha(f),manual_hash=sha(g),manual_deltas=controls,
        columns=['min','p10','median','p90','max'],original_windows=results,additional_speech_windows=more,
        note='The first method frequently disagreed between its two templates. These new exploratory displays use a different filter on the same stills. Values in metres depend on matching a separate slide. The speaker does not assign a metre value to the pointer. Spread describes motion, not confidence.',
        coordinates=[[round(r['t'],4),r['x'],r['y'],round(float(r['peak']),3),r['usable']] for r in rows])
    a.out.write_text(json.dumps(out,default=unpack,allow_nan=False,indent=1)+'\n')
