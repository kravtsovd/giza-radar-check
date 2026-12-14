"""Which graphic links can be recovered by low resolution window matching?
The map sends first-panel unit coordinates into a second, possibly reflected panel.
See https://github.com/kravtsovd/giza-radar-check/issues/29#issuecomment-7675825560 and khufu_window_plan.json.
"""
# estimate each stretch on a coarse copy and report the fine texture on the common unstretched grid.
from functools import lru_cache
from khufu_maps import (sample,decode,P,ROOT,Path,np,cv2 as cv,pdf,hashlib,json,
                        gaussian_filter as blur,ArgumentParser,corr,REF,itertools)
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
PLAN=ROOT/'khufu_window_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='1d9a1bd34cca9286c2c696c2731ac4d15c62852b85e3754e11e0459147688e07'
CELLS=48
FINE=256
SIDES=sorted({*range(30,79,4),CELLS})
def small(z,w,h):
    return cv.resize(z,(w,h),interpolation=cv.INTER_AREA)

def data(doc,i):
    x,y,x2,y2=P['bounds_xyxy_exclusive'][str(i)]
    s=decode(sample(doc,i)[y:y2,x:x2])
    return small(s,CELLS,CELLS),small(s,FINE,FINE).astype(float)

def stats(z):
    return cv.integral2(z,sdepth=cv.CV_64F,sqdepth=cv.CV_64F)

@lru_cache(None)
def span(m):
    need=int(np.ceil(.6*max(CELLS,m)))
    x=np.arange(need-m,CELLS-need+1)
    left=np.maximum(x,0)
    right=np.minimum(x+m,CELLS)
    return x,left,right,right-left

@lru_cache(None)
def grids(w,h):
    x,l,r,nx=span(w)
    y,t,b,ny=span(h)
    area=ny[:,None]*nx
    def box(x0,x1,y0,y1):
        return [(ys[:,None],xs) for ys in (y0,y1) for xs in (x0,x1)]
    return (x,y,area,(area/(CELLS*np.sqrt(w*h)))**.25,box(l,r,t,b),box(l-x,r-x,t-y,b-y))

def terms(index,ii,area):
    def add(v):
        return (v[index[3]]-v[index[2]])-(v[index[1]]-v[index[0]])
    m=add(ii[0])
    return m,np.maximum(0.,add(ii[1])-m*m/area)

def coarse(a,b):
    sa=stats(a)
    best=(-2.,None)
    for w,h in itertools.product(SIDES,repeat=2):
        x,y,n,weight,ia,ib=grids(w,h)
        v=small(b,w,h)
        sb=stats(v)
        image=np.pad(a,((-y[0],y[-1]+h-CELLS),(-x[0],x[-1]+w-CELLS)))
        cross=cv.matchTemplate(image,v,cv.TM_CCORR)
        ma,va=terms(ia,sa,n)
        mb,vb=terms(ib,sb,n)
        den=np.sqrt(va*vb)
        score=weight*(cross-ma*mb/n)/np.maximum(den,1e-6)
        score[den<1e-5]=-2.
        i,j=np.unravel_index(np.argmax(score),score.shape)
        if score[i,j]>best[0]:
            best=float(score[i,j]),np.array([CELLS/w,-x[j]/w,CELLS/h,-y[i]/h])
    return best

def common(s):
    u,v,p,q=s
    x0,x1=max(0.,-v/u),min(1.,(1-v)/u)
    y0,y1=max(0.,-q/p),min(1.,(1-q)/p)
    return x0,x1,y0,y1,[x1-x0,y1-y0,(x1-x0)*u,(y1-y0)*p]

def sampled(b,v,x,y):
    u,w,p,q=v
    k=b.shape[0]
    return map_coordinates(b,[(y*p+q)*k-.5,(x*u+w)*k-.5],order=1,mode='nearest')

def local(a,b,s):
    x0,x1,y0,y1,over=common(s)
    y,x=np.mgrid[:CELLS,:CELLS]
    x,y=(x+.5)/CELLS,(y+.5)/CELLS
    mask=(x>x0+.05)&(x<x1-.05)&(y>y0+.05)&(y<y1-.05)
    x,y=x[mask],y[mask]
    def norm(p):return (p-p.mean())/(p.std()+1e-6)
    aa=norm(blur(a.astype(float),.65)[mask])
    bb=blur(b.astype(float),.65)
    def f(v):return norm(sampled(bb,v,x,y))-aa
    margins=np.array([.11,.07,.11,.07])
    return least_squares(f,s,bounds=(s-margins,s+margins),max_nfev=40,
                         ftol=1e-10,xtol=1e-10,loss='soft_l1',f_scale=.6).x

def score(a,b,v):
    x0,x1,y0,y1,over=common(v)
    x=np.arange(int(np.ceil(x0*FINE)),int(np.floor(x1*FINE)))
    y=np.arange(int(np.ceil(y0*FINE)),int(np.floor(y1*FINE)))
    u,w=np.meshgrid((x+.5)/FINE,(y+.5)/FINE)
    l=a[np.ix_(y,x)]
    r=sampled(b,v,u,w)
    inner=np.s_[8:-8,8:-8]
    raw=corr(l[inner],r[inner])
    def high(z):return (blur(z,.85)-blur(z,3.))[inner]
    h,g=high(l),high(r)
    wrong=max(corr(h,np.roll(g,sgn*round(g.shape[d]/8),axis=d)) for sgn,d in itertools.product([1,-1],[0,1]))
    detail=corr(h,g)
    count=sum(corr(h[np.ix_(t,s)],g[np.ix_(t,s)])>.20 for s,t in itertools.product(
        np.array_split(np.arange(h.shape[1]),8),np.array_split(np.arange(h.shape[0]),8)))
    ok=bool(min(over)>=.55 and raw>=.75 and detail>=.40 and count>=36 and detail-wrong>=.15)
    return dict(coeff=v.tolist(),overlap=over,raw=raw,detail=detail,wrong=wrong,cells=count,passing=ok)

def compare(a,b):
    tests=[]
    for flip in [False,True]:
        c,d=(b[0][:,::-1],b[1][:,::-1]) if flip else b
        s,v=coarse(a[0],c)
        v2=local(a[0],c,v)
        tests.append(dict(flip=flip,coarse=s,initial=v.tolist(),**score(a[1],d,v2)))
    j=int(tests[1]['coarse']>tests[0]['coarse'])
    return dict(selected=tests[j],alternative=tests[1-j])

def run(source,out):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==P['sha256']
    early=json.loads((ROOT/'khufu_maps.json').read_bytes())
    assert early['plan']==json.loads(PLAN.read_bytes())['previous']
    cases=[(r['first'],r['second']) for r in early['rows'] if r['first']<39 or r['passing']]
    assert len(cases)==258
    with pdf.open(source) as doc:
        z={int(i):data(doc,int(i)) for i in P['bounds_xyxy_exclusive']}
    rows=[]
    for j,(a,b) in enumerate(cases):
        result=compare(z[a],z[b])
        best=result['selected']
        rows.append(dict(first=a,second=b,**result))
        if best['passing'] or (a,b) in REF or j%32==0:
            print(j,a,b,best['passing'],best['flip'],*[round(best[k],4) for k in ['raw','detail','wrong']],best['cells'],flush=True)
    control=[next(x['selected']['passing'] for x in rows if (x['first'],x['second'])==j) for j in REF]
    out.write_text(json.dumps(dict(source=P['sha256'],prior=early['plan'],plan=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                                    controls=control,enabled=all(control),rows=rows),indent=1,allow_nan=False)+'\n')
    print('controls',control,'passes',sum(x['selected']['passing'] for x in rows))

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))

