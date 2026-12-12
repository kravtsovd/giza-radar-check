"""Screen-only comparison of the Bologna gesture. See hand_plan.json."""
from men_rooms import *
import av
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
control=HERE/'hand_plan.json'
assert sha(control)=='c42aabda8e5bba2299cda4c85b374628ff02dd992d1115e1ba98a82ad7f118aa'
prior=HERE/'men_rooms_results.json'
assert sha(prior)=='2622b1345c9e95d3c3b038dc22f41bb3d25a04e2f507014624e655a26754c232'
spec=json.loads(control.read_bytes())
bounds=spec['limits']
def transform(theta,x,y):
    w,h,x1,y1,r,s=theta
    return 1+(x-x1+(y-200)*r)/w,1+(y-y1+s*(x-1385))/h
def transfer(c,theta,x,y):
    b=shown['channel'][HVO.index(c)]
    u,v=transform(theta,x,y)
    return express(c,[b[0]+u*(b[2]-b[0]-1),screen(v,b)])
def get(clip):
    assert sha(clip)==spec['clip_sha256']
    with av.open(str(clip)) as d:
        v=d.streams.video[0];v.thread_count=1
        d.seek(18000000)
        for f in d.decode(v):
            t=spec['video_start']+f.time
            if t>8894:return
            if any(abs(t-r[0])<.001 for r in spec['hands']):
                yield t,f.to_ndarray(format='rgb24').astype(float)
def register(c,chart,view,x0,x1):
    # a saturated camera response is not a colour bar. Compare visible texture only.
    a=crop(chart,shown['channel'][HVO.index(c)])
    a=gaussian_filter(np.maximum(.75*a[:,:,0]+.10*a[:,:,1],a[:,:,1]-.22*a[:,:,2]),1.)
    b=gaussian_filter(.8*view[:,:,1]+.2*view[:,:,2],.8)
    step=2
    def patch(y0,y1):
        y,x=np.mgrid[y0:y1+1:step,1290:1431:step]
        real=b[y,x]
        def resample(z):
            u,v=transform(z,x,y)
            return map_coordinates(a,[v*(a.shape[0]-1),u*(a.shape[1]-1)],order=1,mode='nearest')
        return real,resample
    first,predict=patch(166,294);last,test=patch(297,320)
    trials=[minimize(lambda r:-norm(first,predict(r)),[w,304,1510,400,0,0],method='Powell',bounds=bounds,
                     options=dict(maxiter=24,xtol=.001))for w in [270,303]]
    m=min(trials,key=lambda z:z.fun)
    t=test(m.x)
    scores=[norm(last,f)for f in (t,t[::-1],t[:,::-1],t[::-1,::-1])]
    return dict(fit=m.x,converged=bool(m.success),training=-m.fun,test=scores[0],reflections=scores[1:],
                passes=m.success and scores[0]>max(.35,*scores[1:]),
                mapped=[transfer(c,m.x,x,y)for x,y in product([1286,1390],[x0,x1])])
def bounds_only():
    # The range in normalised screen height is multi-affine in y, the right-to-left shear, x, bottom and reciprocal height.
    z=[]
    for y0,y1 in [(325,360),(313,372),(313,383)]:
        v=[]
        for c in HVO:
            for x,y,h,b,s in product([1286,1515],[y0,y1],bounds[1],bounds[3],bounds[5]):
                v.append(transfer(c,[300,h,1510,b,0,s],x,y))
        z.append(dict(stage_y=[y0,y1],height_indices=[min(q['printed_height_index'] for q in v),max(q['printed_height_index']for q in v)],
                   piecewise=[min(q['metres']['piecewise'] for q in v),max(q['metres']['piecewise']for q in v)],
                   stress=[min(q['stress'][0]for q in v),max(q['stress'][1]for q in v)]))
    return z
def check(clip,hvo,out):
    chart=read(hvo,slides['sources']['menHVO'])
    rows=[]
    for t,im in get(clip):
        _,q,p=next(h for h in spec['hands']if abs(h[0]-t)<.001)
        rows.append(dict(t=t,matches={c:register(c,chart,im,q,p)for c in HVO}))
    assert len(rows)==3
    report=dict(program=sha(Path(__file__)),plan=sha(control),fitting=rows,geometry=bounds_only(),
        limits='The colour scale may have changed. Motion over a projected picture cannot establish a physical depth. Bounds assume the indicated geometry and that a visible hand lies near the plane of the picture. No geometric connection is proved between the hand gesture and the subsequent spoken number.')
    out.write_text(json.dumps(report,default=unpack,indent=1,allow_nan=False)+'\n')
    print(sha(out),report['geometry'])
if __name__=='__main__':
    p=ArgumentParser()
    for k in ['clip','out','hvo']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    check(a.clip,a.hvo,a.out)

