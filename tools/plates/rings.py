"""Caption-time pointer paths on the Lehto Files video. See rings_plan.json and men_rooms_plan.json."""
from men_rooms import *
import hashlib
file=HERE/'rings_plan.json'
prior=HERE/'men_rooms_results.json'
assert sha(file)=='8bb0be1f831af667707cda4f44be94f3d57d9f8d759da60efbd705a421a302b1'
assert sha(prior)==json.loads(file.read_bytes())['prior']
before=json.loads(prior.read_bytes())
assert sha(HERE/'men_rooms.py')==before['program']
def repeat(clip):
    rect=[668,578,1740,961];i,j=rect[:2]
    movie=list(frames(clip,3387,3399,rect))
    assert len(movie)==360
    # keep the background static without keeping a second pointer in it.
    ref=np.median([f for _,f in movie[::12]],axis=0).astype('uint8')
    def diff(z):
        f=cv2.absdiff(z,ref)
        f[f<32]=0
        return f
    marker=plan['frames']['mouse']
    a,b=marker['cross'];a-=i;b-=j
    template=diff(min(movie,key=lambda r:abs(r[0]-marker['t']))[1])[b-16:b+17,a-13:a+14]
    assert np.count_nonzero(template)>=80
    Y,X=np.indices(ref.shape)
    results=[]
    for (t,f),o in zip(movie,before['track']['rows']):
        assert abs(t-o['t'])<1e-4
        x,y,p,r=locate(f,ref,i,j)
        _,s,_,(l,m)=cv2.minMaxLoc(cv2.matchTemplate(diff(f),template,cv2.TM_CCORR_NORMED))
        h=l+13;v=m+16
        outside=((X[::4,::4]-h)**2+(Y[::4,::4]-v)**2)>35**2
        static=norm(f[::4,::4][outside].astype(float),ref[::4,::4][outside].astype(float))
        x1=h+i;y1=v+j
        d=np.hypot(x-x1,y-y1)
        ok=s>.65 and p>80 and r>=1.4 and d<=7 and static>.95
        row=dict(t=t,pixels=p,template=s,ratio=r,static=static,distance=d,ok=ok,old_ok=o['ok'])
        if ok:
            k=next((k for k,(c,u,g,w) in zip(HVO,shown['channel'])if c<=x1<g and u<=y1<w),None)
            row.update(panel=k,xy=[x1,y1])
            if k:row['where']=express(k,row['xy'])
            if o['ok']:row['old_disagreement']=np.linalg.norm(np.array(o['xy'])-row['xy'])
        results.append(row)
    return results,hashlib.sha256(ref.tobytes()).hexdigest()
def winding(seq,point):
    # A long straight chord can swing the result when it passes close to the centre. Keep a second sum with those chords omitted.
    steps=[];far=[];dist=[]
    for row in seq:dist.append(np.linalg.norm(np.array(row['xy'])-point))
    for a,b in zip(seq,seq[1:]):
        if b['t']-a['t']>.18:continue
        u=np.array(a['xy'])-point
        v=np.array(b['xy'])-point
        d=v-u
        f=np.clip(-np.dot(d,u)/max(np.dot(d,d),1e-20),0,1)
        if min(np.linalg.norm(u),np.linalg.norm(v))<1.e-7:continue
        dt=np.arctan2(u[0]*v[1]-u[1]*v[0],np.dot(u,v))
        steps.append(dt)
        if np.linalg.norm(u+f*d)>=6:far.append(dt)
    return dict(centre=point,chords=len(steps),far_chords=len(far),chord_sum_turns=sum(steps)/(2*np.pi),
             outside_6px_sum_turns=sum(far)/(2*np.pi),max_step_deg=np.degrees(max(map(abs,steps),default=0)),
             nearest=np.min(dist),median=np.median(dist),within15=np.count_nonzero(np.array(dist)<=15))
def analyze(rows,lo,hi):
    seq=[s for s in rows if lo<=s['t']<hi]
    on=[s for s in seq if s.get('panel')]
    answer=dict(bounds=[lo,hi],available=len(seq),tracked=sum(s['ok']for s in seq),on_panel=len(on),panels={})
    for k in HVO:
        spans=[]
        seg=[]
        for r in seq:
            if not r['ok']:continue
            if r.get('panel')!=k:
                if seg:spans.append(seg)
                seg=[];continue
            if seg and r['t']-seg[-1]['t']>.18:
                spans.append(seg);seg=[]
            seg.append(r)
        if seg:spans.append(seg)
        s=sum(spans,[])
        if not s:continue
        xy=np.array([r['xy']for r in s])
        depth=np.array([r['where']['metres']['piecewise'] for r in s])
        positions={name:np.array(r['raw'],float)for name,r in before['readings'][k]['2'].items()}
        mid=positions['mid']=(positions['terminal_left']+positions['terminal_right'])/2
        box=shown['channel'][HVO.index(k)]
        a,b=direction(links['rgb_'+k]['affine'])
        for value in [600,650,1200]:
            at_r=np.interp(value,[0,650,1200],shown['ticks']['rgb'])
            positions[str(value)]=np.array([mid[0],screen(a*convert(at_r,shown['composite'])+b,box)])
        geom={}
        for key,j in positions.items():
            z=winding(s,j)
            sp=[winding(part,j) for part in spans]
            for col in ['chords','far_chords','chord_sum_turns','outside_6px_sum_turns']:
                z[col]=sum(v[col] for v in sp)
            z['max_step_deg']=max(v['max_step_deg']for v in sp)
            geom[key]=z
        answer['panels'][k]=dict(n=len(s),segments=[[r[0]['t'],r[-1]['t'],len(r)] for r in spans],median_xy=np.median(xy,axis=0),
            min_p05_p50_p95_max=np.percentile(depth,[0,5,50,95,100]),geometry=geom)
    return answer
def run(clip,out):
    assert sha(clip)==src['sha256']
    rows,bg=repeat(clip)
    marks=[min(rows,key=lambda r:abs(r['t']-x))for x in plan['cursor']['words']]
    earlier=[r['old_disagreement']for r in rows if 'old_disagreement'in r]
    report=dict(plan=sha(file),program=sha(Path(__file__)),reference_sha256=bg,n=len(rows),accepted=sum(s['ok']for s in rows),
        common=len(earlier),moved_p50_max=np.percentile(earlier,[50,100]),words=marks,
        intervals=[analyze(rows,3389.119-e,3397.76+e)for e in (0,-.5,.5)],track=rows)
    out.write_text(json.dumps(report,default=unpack,indent=1,allow_nan=False)+'\n')
    print(sha(out),report['accepted'],report['common'],report['moved_p50_max'])
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['clip','out']:p.add_argument('--'+k,type=Path,required=True)
    f=p.parse_args()
    run(f.clip,f.out)

