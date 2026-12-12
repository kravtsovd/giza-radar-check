"""Measure transfer of eight ellipses between differently colored public slides.

Use the numbered and unnumbered versions of the same surface texture, not
their interpretive wireframes, for registration. See termini_plan.json.
"""
# independent texture ties prevent optimizing a shift against the same eight marks being tested.
from pathlib import Path
import numpy as np
from PIL import Image
import json, hashlib, argparse
from scipy import ndimage as nd
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def locked(name):
    p=HERE/(name+'.json')
    sha,f=(HERE/(name+'.sha256')).read_text().split()
    assert f==p.name and digest(p)==sha
    return json.loads(p.read_text())

PLAN=locked('termini_plan')
TIE=locked('termini_ties')
CORNERS=TIE['bounds_half_open']
EL=np.array(TIE['deep_ellipses'],float)

def save(path,obj):
    path.write_text(json.dumps(obj,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')

def fit(src,tgt,mode='affine'):
    s=np.asarray(src)
    x=np.column_stack((s,np.ones(len(s))))
    y=np.asarray(tgt)
    aff=np.vstack((np.linalg.lstsq(x,y,rcond=None)[0].T,[0,0,1]))
    if mode=='affine':return aff
    # Fit the distance in displayed pixels. Start with zero perspective at the affine estimate.
    if mode!='projective':raise ValueError(mode)
    norm=lambda a:np.array([[1/400.,0,-a[:,0].mean()/400],[0,1/400.,-a[:,1].mean()/400],[0,0,1.]])
    ns=norm(s)
    ny=norm(y)
    p=ny@aff@np.linalg.inv(ns)
    def get(v):return np.linalg.inv(ny)@np.r_[v,1].reshape(3,3)@ns
    r=least_squares(lambda v:(project(get(v),s)-y).ravel(),p.ravel()[:-1],
                    xtol=1e-11,ftol=1e-11)
    return get(r.x)

def project(m,xy):
    q=np.array(xy)
    if q.ndim>=3:
        a=np.einsum('...i,ji->...j',q,m[:2,:2])+m[:2,2]
        den=np.einsum('...i,i->...',q,m[2,:2])+m[2,2]
    else:
        a=q@m[:2,:2].T+m[:2,2]
        den=(q@m[2,:2])+m[2,2]
    if not np.isfinite(a).all() or not np.isfinite(den).all() or np.any(abs(den)<1.e-10):
        raise ValueError('Unstable perspective denominator')
    return a/den[...,None]

def scalar(img,typ):
    v=img.astype('f')/255.
    r,g,b=np.moveaxis(v,2,0)
    if typ in ('right','deep'):
        y=1.15*r+.72*g-.18*b
    else:
        y=g+.32*r+.05*b
    if typ=='wire':
        # Remove white text, vertical dimension lines and the black central strokes.
        bad=((r>.56)&(g>.63)&(b>.57))|((r<.08)&(g<.08))
        bad=nd.maximum_filter(bad,size=3)
        y=np.where(bad,nd.gaussian_filter(y*(~bad),3)/(1.e-6+nd.gaussian_filter((~bad).astype('f'),3)),y)
    y=nd.gaussian_filter(y,.85)-nd.gaussian_filter(y,7)
    return np.clip(y/np.sqrt(.00065+nd.gaussian_filter(y*y,6)), -2.2,2.2)

def get(root):
    png={}
    for which in ('bridge','wire','deep','plan'):
        url=PLAN['input'][which]
        file=root/('g'+url.split('-at-')[1].split('-PM')[0]+'.png')
        if not file.exists():file=root/url.split('/')[-1]
        sha=TIE['bridge_sha256'] if which=='bridge' else PLAN['input'][which+'_sha256']
        if digest(file)!=sha:raise ValueError('mismatched pixels for '+which)
        if which!='plan':png[which]=np.asarray(Image.open(file).convert('RGB'))
    return png

def ellipse_fit(rgb):
    # Gray marks on the annotated crop are treated as rings, using independent centers.
    a=rgb.astype('f')
    y,x=np.where((a.min(2)>112)&(a.min(2)<230)&(np.ptp(a,axis=2)<68)&(a[:,:,2]>a[:,:,0]))
    points=np.stack([x,y],axis=1)
    result=[]
    for c in EL:
        region=(abs(points[:,0]-c[0])<46)&(abs(points[:,1]-c[1])<26)
        q=points[region]
        seed=np.r_[c,TIE['radii_pixels'],np.deg2rad(TIE['angle_deg'])]
        def fun(p):
            z=q-p[:2]
            co,si=np.cos(p[-1]),np.sin(p[-1])
            z=z@np.array([[co,-si],[si,co]])
            return (np.linalg.norm(z/p[2:4],axis=1)-1)*p[3]
        vec=least_squares(fun,seed,loss='soft_l1',f_scale=1.2).x
        if np.linalg.norm(vec[:2]-c)>3 or len(q)<240:raise ValueError((c,vec,len(q)))
        result.append(dict(seed=c,parameters=vec,pixels=len(q),median_abs_err_px=np.median(abs(fun(vec)))))
    return result

def ncc(a,b):
    a=a-a.mean()
    ker=np.ones_like(a)
    cc=lambda v,k:fftconvolve(v,k[::-1,::-1],mode='valid')
    out=cc(b,a)/np.sqrt(np.maximum(.000001,(cc(b*b,ker)-(cc(b,ker)**2)/a.size)*(a*a).sum()))
    return out

def refine(a,q):
    y,x=q
    corr=float(a[y,x])
    def off(left,right):
        d=left+right-2*corr
        return .5*(left-right)/d if d<-1e-6 else 0.
    if min(y,x,len(a)-1-y,a.shape[1]-1-x)<1:return np.zeros(2)
    return np.array([off(a[y,x-1],a[y,x+1]),off(a[y-1,x],a[y+1,x])])

def texture(source,target,kind,seed):
    i,j=kind.split('_')
    a,b,c,d=CORNERS[i]
    left,top,right,bottom=CORNERS[j]
    stride=58
    half={'deep':14,'right':22,'left':22}[i]
    reach={'deep':24,'right':12,'left':18}[i]
    y,x=np.mgrid[-half:half+1,-half:half+1]
    rel=np.stack([x,y],axis=-1)@np.linalg.inv(seed[:2,:2]).T
    items=[]
    for row,v in enumerate(np.arange(b+35,d-26,stride)):
        for col,u in enumerate(np.arange(a+35,c-26,stride)):
            xy=np.array([u,v])
            sp=xy+rel
            if i=='deep' and (np.linalg.norm(EL-xy,axis=1)<84).any():continue
            center=np.rint(project(seed,xy)).astype(int)
            r=half+reach
            lo=center-r
            hi=center+r+1
            if (lo<0).any() or (hi>target.shape[::-1]).any():continue
            if (center-[left,top]<half+1).any() or ([right,bottom]-center<half+1).any():continue
            patch=nd.map_coordinates(source,[sp[:,:,1],sp[:,:,0]],order=1)
            block=target[lo[1]:hi[1],lo[0]:hi[0]]
            cc=ncc(patch,block)
            idx=np.unravel_index(cc.argmax(),cc.shape)
            loc=center+np.array(idx[::-1])-reach+refine(cc,idx)
            items.append(dict(xy=xy,peak_match=loc,r=float(cc[idx]),validation=bool((row+col)%2)))
    return items

def identify(points):
    x=np.array([p['xy'] for p in points])
    y=np.array([p['peak_match'] for p in points])
    score=np.array([p['r'] for p in points])
    validation=np.array([p['validation'] for p in points])
    keep=(~validation)&(score>=.35)
    if keep.sum()<8:raise ValueError('too few registration controls')
    err=lambda m:np.linalg.norm(project(m,x)-y,axis=1)
    # Fixed training/holdout split. Never choose the threshold on the held tiles.
    rng=np.random.default_rng(3176)
    def val(m):
        return np.sum(np.maximum(1-(err(m)[keep]/3.5)**2,0))
    pool=np.where(keep)[0]
    cmb=[rng.choice(pool,3,replace=False) for _ in range(240)]
    m=max([fit(x[g],y[g]) for g in cmb],key=val)
    for tol in (6.,4.,3.):
        inlier=keep&(err(m)<tol)
        if inlier.sum()<6:raise ValueError('affine model too weak')
        m=fit(x[inlier],y[inlier])
    p=fit(x[inlier],y[inlier],'projective')
    for item,flag,ae,pe in zip(points,inlier,err(m),err(p)):
        item.update(used=bool(flag),affine_error=ae,projective_error=pe)
    def held(transform):
        def detail(group):
            vv=err(transform)[group]
            return dict(n=len(vv),median_r=np.median(score[group]),percentile_50_90_max=np.percentile(vv,[50,90,100]),
                close_2=int(sum(vv<=2)),close_4=int(sum(vv<=4)),close_8=int(sum(vv<=8)))
        return dict(assigned=detail(validation),high_correlation=detail(validation&(score>=.35)),
                    calibration=detail(inlier))
    return dict(affine=m,projective=p,affine_checks=held(m),projective_checks=held(p),ties=points)

def transfer(root):
    png=get(root)
    fitted=ellipse_fit(png['deep'])
    fields={v:scalar(png[v if v in png else 'bridge'],v) for v in ('deep','right','left','wire')}
    regs={}
    for link,pts in TIE['seeds'].items():
        a,b=link.split('_')
        src=np.asarray(pts)
        seed=fit(src[:,:2],src[:,2:])
        tiles=texture(fields[a],fields[b],link,seed)
        regs[link]=identify(tiles)
        for k in ('affine','projective'):
            checks=regs[link][k+'_checks']
            d=checks['high_correlation']
            print(link,k,len(tiles),checks['calibration']['n'],d['close_4'],d['n'],
                  np.round(d['percentile_50_90_max'],3),round(float(d['median_r']),3))
    return dict(plan=digest(HERE/'termini_plan.json'),ties_sha256=digest(HERE/'termini_ties.json'),
                source_sha256=digest(Path(__file__)),ellipses=fitted,links=regs)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--images',type=Path,required=True)
    cli.add_argument('--output',type=Path,default=HERE/'termini_transfer.json')
    args=cli.parse_args()
    save(args.output,transfer(args.images))
