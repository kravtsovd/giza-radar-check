"""Recover ten locations from thesis Figs. 7.16-17 and check their image against the public SICD.
Sources https://iris.unitn.it/handle/11572/491650 and the product URL in bridge_fetch.py.
The original plot images and the SAR are inputs, not published by this program.
"""
from bridge_map import Path,read,dump,sha,np,fitz,argparse,Image,BytesIO,optimize,norm_corr,BRIDGE
from scipy import fft

THESIS='38c091cbcbc74a8e7ad7a1797045adcbf3146bfe18183ebbaffc6194469212f3'


def paper_samples(pdf,idx):
    # MATLAB renders repeated neighboring columns. A PDF pixel count is not the grid size.
    f=pdf.extract_image(idx)['image']
    a=np.asarray(Image.open(BytesIO(f)).convert('RGB'))
    assert (a[:,:,0]==a[:,:,1]).all() and (a[:,:,1]==a[:,:,2]).all()
    t=a[:,:,0]
    y,x=[np.r_[0,np.flatnonzero((np.diff(t,axis=ax)!=0).any(axis=1-ax))+1] for ax in (0,1)]
    return t[np.ix_(y,x)]


def centroid(v):
    return np.array(v['rect']).reshape(2,2).mean(axis=0)


def marks(pdf):
    # Page numbers below start at zero. The black tick marks fix the scale of each individual panel.
    panels=pdf[184].get_drawings()
    summary=pdf[185].get_drawings()
    def transfer(v,i,j,k):
        x,y=centroid(v[i])
        l,r=[centroid(v[u])[0] for u in [j,j+2]]
        top,bottom=[centroid(v[u])[1] for u in [k,k+5]]
        raw=np.array([100+500*(y-top)/(bottom-top),4200+400*(x-l)/(r-l)])
        near=raw.round().astype(int)
        assert abs(near-raw).max()<.002
        return near.tolist()
    example=[transfer(panels,i,i+3,i+11) for i in (9,162,318)]
    full=sorted([transfer(summary,i,20,28) for i in range(3,13)])
    assert all(p in full for p in example) and len({tuple(p) for p in full})==10
    return example,full


def load_sheet(src):
    p=src/'lotti-thesis.pdf'
    assert sha(p.read_bytes())==THESIS
    with fitz.open(p) as doc:
        x=paper_samples(doc,2544)
        y=paper_samples(doc,2551)
        ex,all10=marks(doc)
    assert x.shape==(610,401) and np.array_equal(x[:,::2],y)
    return x,ex,all10


def bands(z):
    r,c=[np.fft.fftfreq(k)*2j*np.pi for k in z.shape]
    Z=fft.fft2(z)
    def at(s):
        phase=np.exp(r*s[0])[:,None]*np.exp(c*s[1])[None,:]
        return fft.ifft2(Z*phase.astype(Z.dtype))
    return at


def translate(data,origin,shape,guard):
    y,x=origin
    h,w=shape
    core=data[y-guard:y+h+guard,x-guard:x+w+guard]
    assert core.shape==(h+2*guard,w+2*guard)
    sample=bands(core)
    return lambda s:abs(sample(s)[guard:-guard,guard:-guard])


def int_search(a,t,fit):
    h,w=t.shape
    winners=[]
    log=np.log(np.maximum(a,5))
    for sy,sx in [(1,1),(-1,1),(1,-1),(-1,-1)]:
        r=norm_corr(log,t[::sy,::sx],fit[::sy,::sx])
        y,x=np.unravel_index(r.argmax(),r.shape)
        score=float(r[y,x])
        yy,xx=np.ogrid[:r.shape[0],:r.shape[1]]
        r[(yy-y)**2+(xx-x)**2<=144]=-np.inf
        yy,xx=np.unravel_index(r.argmax(),r.shape)
        winners.append(dict(sy=sy,sx=sx,best=score,at=[int(y),int(x)],other=float(r[yy,xx]),other_at=[int(yy),int(xx)]))
    assert winners[0]['best']>max(x['best'] for x in winners[1:])
    return winners


def refine_cut(at,t,fit):
    yt=t[fit].astype(float)
    yt-=yt.mean()
    yt/=np.linalg.norm(yt)
    def loss(x):
        v=np.log(np.maximum(at(x[:2])[fit].astype(float),x[2]))
        v-=v.mean()
        return -np.dot(v,yt)/np.linalg.norm(v)
    # Include fractional translations before taking magnitudes. Interpolating the magnitudes cannot reconstruct a coherent image.
    ret=optimize.minimize(loss,[0.,0.,5.],method='Nelder-Mead',
        options=dict(initial_simplex=np.array([[0.,0.,5.],[.35,0.,5.],[0.,.35,5.],[0.,0.,6.25]]),xatol=1.e-5,fatol=1.e-10))
    assert ret.success and np.all(abs(ret.x[:2])<=.75) and 1<ret.x[2]<20
    return ret.x


def measure(folder,src):
    a=folder/'bridge.npy'
    assert sha(a.read_bytes())==BRIDGE
    z=np.load(a,allow_pickle=False)
    base=np.array(read(folder/'bridge.json')['origin'])
    t,examples,full=load_sheet(src)
    r,c=np.indices(t.shape)
    exclude=np.zeros_like(r,dtype=bool)
    for y,x in full:exclude|=((r+1-y)**2+(c+4200-x)**2<=20**2)
    checker=(r//25+c//25)%2
    fit=(checker==0)&~exclude
    search=int_search(abs(z),t,fit)
    origin=np.array(search[0]['at'])
    target=translate(z,origin,t.shape,24)
    pars=refine_cut(target,t,fit)
    s=pars[:2]
    other=translate(z,origin,t.shape,83)
    far=refine_cut(other,t,fit)
    amp=other(s)
    x=np.log(np.maximum(amp.astype(float),pars[2]))
    slope,intercept=np.polyfit(x[fit],t[fit],1)
    pred=np.maximum(x*slope+intercept,0)
    rows={}
    for key,f in [('fit',fit),('held_tiles',~exclude&~fit),('excluded_sites',exclude),('whole',r>=0)]:
        e=abs(pred[f]-t[f])
        rows[key]=dict(n=int(f.sum()),correlation=float(np.corrcoef(pred[f],t[f])[0,1]),mae=float(e.mean()),
                       quantile99=float(np.quantile(e,.99)),within_one=int((e<=1).sum()))
    out=[]
    for y,x in full:
        here=np.array([y-1,x-4200])
        iy,ix=here
        scores=t[iy,ix-3:ix+4]
        nearby=amp[iy-5:iy+6,ix-5:ix+6]
        yx=np.array(np.unravel_index(nearby.argmax(),nearby.shape))-5
        out.append(dict(label='T'+str(len(out)+1),paper=[y,x],
                        example=examples.index([y,x])+1 if [y,x] in examples else None,
                        at=base+origin+here+s,amplitude=float(amp[iy,ix]),printed_centre=int(scores[3]),
                        brightest_in_row=int(scores.argmax()-3),brightest_11_offset=yx))
    return dict(thesis=THESIS,bridge=BRIDGE,shape=t.shape,agreement=int(t[:,::2].size),
                search=search,integer_origin=base+origin,shift=s,shift_guard83=far[:2],
                calibration=dict(log_scale=float(slope),intercept=float(intercept),floor=float(pars[2])),
                sites=out,alignment=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    opt=p.parse_args()
    sol=measure(opt.folder,opt.sources)
    dump(opt.folder/'native.json',sol)
    print(sol['integer_origin'],sol['shift'],sol['shift_guard83'])
    print(sol['alignment'])
