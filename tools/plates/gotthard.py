"""A scale check between two archived Gotthard displays.
Supply the two unmodified PNGs named archive-g1.png and archive-g2.png, or use --fetch.
Methods agreed before these fits at
https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7696974200
. Reproduces display comparisons only. No extraction of locations or engineering plans.
"""
from argparse import ArgumentParser
from pathlib import Path
import json,hashlib,urllib.request
import numpy as np
import cv2 as cv
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates
cv.setNumThreads(1)
cv.setRNGSeed(173)
PUBLIC=[
 ('https://web.archive.org/web/20251004064309id_/https://www.harmonicsar.com/HarmonicSAR/San_Gottardo/San_Gottardo_1.png',
  'a1763f33d56f3955a587d1016298940cb62f14c0bdc4e8e68e7f7674517c2783'),
 ('https://web.archive.org/web/20251004064200id_/https://www.harmonicsar.com/HarmonicSAR/San_Gottardo/San_Gottardo_2.png',
  '55a60dfae085382f2da8e4b3d631bee3a1312497bdb43bbc5f889b677622c476')
]
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/40#issuecomment-7696974200'
AX,AY=870,430
PX,PY=1600,720
W,H=2620,1089
def samples(folder,fetch):
    arr=[]
    for i,(src,digest) in enumerate(PUBLIC,1):
        p=folder/f'archive-g{i}.png'
        if fetch and not p.exists():
            with urllib.request.urlopen(src,timeout=65) as f:data=f.read()
            assert hashlib.sha256(data).hexdigest()==digest
            p.write_bytes(data)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        im=cv.imread(str(p),cv.IMREAD_UNCHANGED)
        assert im.shape[2]==4 and np.min(im[:,:,3])==255
        arr.append(im[:,:,2::-1].copy())
    assert arr[0].shape==(1086,2619,3) and arr[1].shape==(H,W,3)
    return arr

def scoring_grid(w,h):
    y,x=np.indices((h,w),dtype=np.float64)
    u=(x+.5)/w
    v=(y+.5)/h
    inside=(u>.025)&(u<.975)&(v>.025)&(v<.975)
    squares=((4*u).astype(int)+(4*v).astype(int))%2
    return (u*W-.5,v*H-.5,inside&(squares==0),inside&(squares==1))

def luma(im):
    return cv.cvtColor(im,cv.COLOR_RGB2GRAY).astype('f')

def low(a,s=1.):
    return cv.GaussianBlur(a,(0,0),s)

def band(a):
    return low(a,1.)-low(a,4.)

def rho(a,b,mask):
    x=a[mask].astype('d')
    y=b[mask].astype('d')
    x-=x.mean()
    y-=y.mean()
    return (x*y).sum()/max(1e-25,np.sqrt((x*x).sum()*(y*y).sum()))

def seeds(a,b,shared):
    # The annotated crossings only restrict a coarse search. Keep the two axes free where allowed.
    grid=np.array([1.55,1.85,2.2,2.65,3.2,3.9,4.7,5.65,6.85,8.25,10.])
    k=5.
    source=cv.resize(a,None,fx=1/k,fy=1/k,interpolation=cv.INTER_AREA)
    rec=[]
    for sx in grid:
        for sy in ([sx] if shared else grid):
            w,h=int(round(W/(k*sx))),int(round(H/(k*sy)))
            gray=cv.resize(b,(w,h),interpolation=cv.INTER_AREA)
            _,_,train,_=scoring_grid(w,h)
            u0=max(0,int((PX-210-AX/sx)/k))
            v0=max(0,int((PY-210-AY/sy)/k))
            u1=min(source.shape[1],int((PX+210-AX/sx)/k)+w)
            v1=min(source.shape[0],int((PY+210-AY/sy)/k)+h)
            for score in (0,1):
                ref=source[v0:v1,u0:u1].copy()
                patch=gray
                if score:
                    ref=low(ref,.75)-low(ref,3.)
                    patch=low(patch,.75)-low(patch,3.)
                cc=cv.matchTemplate(ref,patch,cv.TM_CCOEFF_NORMED,mask=train.astype('uint8'))
                cc[~np.isfinite(cc)]=-2
                row,col=np.unravel_index(cc.argmax(),cc.shape)
                rec.append((float(cc[row,col]),score, [k*(col+u0)+AX/sx,k*(row+v0)+AY/sy,sx,sy]))
    keep=[]
    for kind in (0,1):
        ranked=sorted((r for r in rec if r[1]==kind),reverse=True)
        for score,_,p in ranked[:4]:
            if p not in keep:keep.append(p)
    return keep

def maps(x,y,p):
    cx,cy,sx,sy=p
    return cy+(y-AY)/sy,cx+(x-AX)/sx

def fitted(a,b,shared):
    choices=seeds(a,b,shared)
    def calc(size,start):
        w,h=size
        x,y,train,_=scoring_grid(w,h)
        source=low(a,1.2 if w==216 else .6)
        ref=cv.resize(b,(w,h),interpolation=cv.INTER_AREA)
        hp=band(ref)
        def func(u):
            p=[u[0],u[1],np.exp(u[2]),np.exp(u[-1])]
            j,i=maps(x,y,p)
            crop=map_coordinates(source,[j,i],order=1,mode='nearest',prefilter=False)
            r=rho(band(crop),hp,train)
            return -(r if w>216 else .55*r+.45*rho(ref,crop,train))
        p=np.r_[start[:2],np.log(start[2:3]if shared else start[2:])]
        rad=([16.,16.]+[.15]*(len(p)-2)if w==216 else [5.,5.]+[.045]*(len(p)-2))
        res=minimize(func,p,method='Powell',bounds=list(zip(p-rad,p+rad)),
                     options={'xtol':.00015,'ftol':.00002,'maxiter':12})
        u=res.x if res.fun<func(p)else p
        return -func(u),[u[0],u[1],np.exp(u[2]),np.exp(u[-1])]
    rough=sorted([calc((216,90),p)for p in choices],reverse=True)
    best=max(calc((420,174),p)for _,p in rough[:2])[1]
    return best

def report(a,b,fit):
    w,h=552,230
    x,y,train,test=scoring_grid(w,h)
    points=maps(x,y,fit)
    def details(source,query):
        s=map_coordinates(low(source,.6),points,order=1,mode='nearest',prefilter=False)
        q=cv.resize(query,(w,h),interpolation=cv.INTER_AREA)
        sa=band(s)
        qb=band(q)
        quads=[test&(x<W/2 if u==0 else x>=W/2)&(y<H/2 if v==0 else y>=H/2)
               for v in [0,1] for u in [0,1]]
        return dict(train_texture=rho(qb,sa,train),test_texture=rho(qb,sa,test),
                    quadrants=[rho(qb,sa,k)for k in quads],test_brightness=rho(q,s,test),
                    reflected=rho(qb[:,::-1],sa,test),
                    only_vertical_changes=rho(np.gradient(qb,axis=0),np.gradient(sa,axis=0),test),
                    only_horizontal_changes=rho(np.gradient(qb,axis=1),np.gradient(sa,axis=1),test))
    stats=details(luma(a),luma(b))
    stats.update(channels={name:details(a[:,:,i].astype('f'),b[:,:,i].astype('f'))for i,name in enumerate('RGB')},
                 fitted_overview_xy_zoom_xy=fit,ratio=fit[0+2]/fit[3],
                 bbox_overview_xyxy=[fit[0]-AX/fit[2],fit[1]-AY/fit[3],
                                     fit[0]+(W-1-AX)/fit[2],fit[1]+(H-1-AY)/fit[3]])
    return stats
def run(a,b):
    ans={}
    for typ,s in [('isotropic',True),('independent',False)]:
        fit=fitted(luma(a),luma(b),s)
        r=report(a,b,fit)
        ans[typ]=r
        print(typ,np.round(fit,3),round(r['ratio'],4),round(r['test_brightness'],4),
              round(r['test_texture'],4),np.round(r['quadrants'],3),round(r['reflected'],3),flush=True)
    free=ans['independent']
    ans['gain']=free['test_texture']-ans['isotropic']['test_texture']
    ans['texture_pass']=bool(free['test_texture']>.70 and min(free['quadrants'])>.40)
    ans['material_stretch']=bool(abs(free['ratio']-1)>.10 and ans['gain']>.15)
    return ans

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    a,b=samples(args.folder,args.fetch)
    known=cv.resize(a[521:977,1380:1970],(W,H),interpolation=cv.INTER_CUBIC)
    result=dict(sources=PUBLIC,plan=PLAN,base_coordinate='zero indexed pixel centers from top left',
                anchor_detail=[AX,AY],check_crop_overview=[1380,521,1970,977],
                check_zoom=[W/590,H/456],check=run(a,known),observed=run(a,b),
                caution='Bands compare display texture. Neighboring pixels and panels are not independent. No significance or physical scale follows.')
    s=json.dumps(result,indent=2,allow_nan=False)
    if args.out:args.out.write_text(s+'\n')
    else:print(s)
