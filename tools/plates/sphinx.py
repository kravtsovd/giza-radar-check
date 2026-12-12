"""Measure repeated texture, not subsurface structure. See sphinx_plan.json.
Provide a directory with the dated public images named in that file.
The original JPEGs and the survey paper are not included in this package.
"""
from pathlib import Path
from argparse import ArgumentParser
from itertools import combinations,product
from functools import lru_cache
from hashlib import sha256
import json
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
BASE=Path(__file__).resolve().parent
digest=lambda p:sha256(p.read_bytes()).hexdigest()
PLAN=BASE/'sphinx_plan.json'
if digest(PLAN)!='a60adbc901603b9cfc7427e621f478ef57bb859432a8dbd7acebedf25fb61c9c':raise ValueError('changed crops')
cfg=json.loads(PLAN.read_text())
W,H=256,160
D=np.array([W,H])
SIGMA=[2,3,5]
CC=np.array([1.,1.,0.,0.])
FLIPS={'same':[1.,1.],'flip_x':[-1.,1.],'flip_y':[1.,-1.],'flip_xy':[-1.,-1.]}
def load(path):
    out={}
    for name,m in cfg['pictures'].items():
        assert digest(path/name)==m['sha256'],name
        with Image.open(path/name) as im:
            assert list(im.size)==m['size']
            for k,(n,*box) in cfg['boxes'].items():
                if name!=str(n)+'.jpg':continue
                pic=np.asarray(im.crop(box).convert('RGB').resize((W,H),Image.Resampling.LANCZOS),float)/255.
                blur=lambda sigma:gaussian_filter(pic,(sigma,sigma,0))
                out[k]={0:pic, **{s:pic-blur(s) for s in SIGMA},-1:blur(2.5)}
    assert set(out)==set(cfg['boxes'])
    return out
def points(part,step):
    v,u=np.mgrid[0:H:step,0:W:step]
    xy=(np.array([u.ravel(),v.ravel()]).T+.5)/D-.5
    ok=(np.abs(xy)<.43).all(1)&(np.abs(xy)>.045).all(1)
    return xy[ok & ((xy[:,0]*xy[:,1]>0)==(part=='train'))]
def pairs():
    a=[]
    raw=['a22','b29','c34']
    for n in [61,62,63,74,78,79]:
        for i,j in ['AC','AB','CB']:a.append((i+str(n),j+str(n)))
        if n!=78:
            for i,j in product('ABC',repeat=2):a.append((i+str(n),j+'78'))
    for q,b in product([*raw,'face81','face82'],'ABC'):a.append((q,b+'78'))
    a+=list(combinations(raw,2))+list(combinations(['T61','T62','T63'],2))
    assert len(set(a))==len(a)
    return a
def sample(pic,xy,grad=False):
    xy=(xy+.5)*D-.5
    limit=D-1
    x,y=np.moveaxis(np.clip(xy,0,limit-1.e-10),-1,0)
    i,j=x.astype('int32'),y.astype('int32')
    a,b=(x-i)[...,None],(y-j)[...,None]
    u=pic[j,i]; r=pic[j,i+1]-u; d=pic[j+1,i]-u
    c=pic[j+1,i+1]-u-r-d
    val=u+a*r+b*d+a*b*c
    if not grad:return val
    good=((xy>=0)&(xy<=limit))*D
    return val,(r+b*c)*good[:,0,None],(d+a*c)*good[:,1,None]
def norm(a):
    b=a-a.mean(-2,keepdims=True)
    return b/np.maximum(np.linalg.norm(b,axis=(-1,-2),keepdims=True),1.e-12)
def mapxy(x,p,fl):
    return (x*p[...,None,:2]+p[...,None,2:])*fl
@lru_cache(None)
def grid():
    return np.array(list(product([1.,.8,1.2],[1.,.8,1.2],[0.,-.08,.08,-.16,.16],[0.,-.08,.08,-.16,.16])))
def align(A,B,fl):
    # use only two opposing blocks to choose scale, displacement and reflection.
    x=points('train',9)
    q=norm(sample(A[-1],x))
    seeds=grid()
    b=sample(B[-1],mapxy(x,seeds,fl))
    c=np.einsum('ij,nij->n',q,norm(b))
    seed=seeds[np.argmax(c)]
    def optimize(p,s,step):
        x=points('train',step)
        q=norm(sample(A[s],x))
        def loss(k):
            b,r,d=sample(B[s],mapxy(x,k,fl),True)
            b-=b.mean(0)
            sd=max(1.e-12,np.linalg.norm(b));b/=sd
            coef=np.sum(q*b)
            g=(coef*b-q)/sd
            J=np.column_stack([np.sum(g*r,1),np.sum(g*d,1)])*fl
            return 1-coef,np.hstack([(x*J).sum(0),J.sum(0)])
        res=minimize(loss,p,method='L-BFGS-B',jac=True,bounds=[(.75,1.25)]*2+[(-.16,.16)]*2,options={'maxiter':55,'ftol':1e-10})
        return (res.x,1-res.fun)
    p,score=optimize(seed,-1,5)
    p,score=optimize(p,0,4)
    return p,score
def measure(A,B,fl,p,part='test',small=False):
    x=points(part,2 if small else 1)
    y=mapxy(x,p,fl)
    keep=(np.abs(y)<=.5-.5/D).all(1)
    def sim(s):
        a=norm(sample(A[s],x[keep]))
        b=norm(sample(B[s],y[keep]))
        return float((a*b).sum())
    r=sim(0); cov=float(keep.mean())
    if small:return r,cov
    hp={str(s):sim(s) for s in SIGMA}
    return dict(rgb=r,hp=hp,coverage=cov,n=int(keep.sum()),strong=(r>=.9 and hp['3']>=.65 and cov>=.75))
def test(A,B):
    rows={}
    for name,sides in FLIPS.items():
        fl=np.array(sides)
        p,coef=align(A,B,fl)
        r,c=measure(A,B,fl,p,'train',True)
        rows[name]=dict(transform=p.tolist(),fit=coef,train_rgb=r,train_coverage=c,
            held=measure(A,B,fl,p),unfitted=measure(A,B,fl,CC))
    best=max(rows,key=lambda n:rows[n]['train_rgb'])
    return dict(flip=best,held=rows[best]['held'],orientations=rows)
def ratios():
    a=np.array([4.15,2.85,3.25]); b=np.array([73.,25.8,25.9])
    lo=(b-.05)/(a+.005); hi=(b+.05)/(a-.005)
    mse=(a@b)/(a@a)
    return dict(axes=['length','width','height'],p62=a.tolist(),p63=b.tolist(),scale=(b/a).tolist(),
          nearest_units=[.01,.1],rounding_bounds=np.stack([lo,hi],1).tolist(),one_scale_within_rounding=bool(lo.max()<=hi.min()),
          implied_p63_if_length_given=(a*b[0]/a[0]).tolist(),fit_all_axes=float(mse),fit_errors=(a*mse-b).tolist(),
          L_over_H=dict(p62=4.15/3.25,p63=73/25.9,p79=2.22,survey_known=72.55/20.22),
          interpretation='The displayed dimension triples cannot come from one uniform rescaling. Their definitions or source models may differ. A common percentage label does not resolve this.')
def main():
    m=ArgumentParser(description=__doc__);m.add_argument('images',type=Path);m.add_argument('--out',type=Path,required=True);a=m.parse_args()
    data=load(a.images)
    rows={}
    for l,r in pairs():
        v=test(data[l],data[r])
        rows[l+'_'+r]=v
        w=v['held']
        print(l,r,v['flip'],*(round(x,4) for x in [w['rgb'],w['hp']['3'],w['coverage']]),w['strong'],flush=True)
    out=dict(plan=digest(PLAN),code=digest(Path(__file__)),dimensions=ratios(),pairs=rows,
        coverage='Fraction of the two withheld target quadrants mapped inside the displayed second image. Axes were normalized independently. Train and test regions are separated but spatial dependence remains.',
        transform='Second centered unit coordinates = signs * (first centered unit coordinates * [sx,sy] + [dx,dy]). Outside pixels repeated at edge during optimization only. Reported scores use valid overlap only.',
        limits='Image similarities give no probability for an underground statue. Images may be transformed or reprocessed. Failure to match does not imply independent acquisition. A strong match cannot establish whether the same raw data were acquired, filtered or duplicated.')
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()

