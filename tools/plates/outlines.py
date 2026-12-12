"""Does the field under each drawn polygon differ from nearby placements?

These are comparisons of colors in Fig. 24. See outlines_plan.json for
sources, coordinates, ruler, alternatives and the choice of the controls.
"""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
import json
from PIL import Image,ImageDraw
import section as paper

HERE=Path(__file__).resolve().parent
PL=json.loads((HERE/'outlines_plan.json').read_text())
GEOM=paper.PLAN
SCALE=274/50
INITIAL=np.array(GEOM['left_overlay'],float)
TRANSLATE=(HERE/'section_results.json')
TRANSLATION=np.array(json.loads(TRANSLATE.read_text())['alignment']['shift_check']['dx_dy_overlay_px']*2)
ROOMS={k:np.array(v) for k,v in PL['polygons'].items()}

def setup(path):
    src=paper.panels(path)[24]
    a=src[:,:1306].astype(float)
    b=paper.clipped(src,GEOM['rectangles']['24'])
    m,err=paper.decode(b,src,GEOM['bar'])
    valid=paper.valid_mask(24,err)
    # Remove borders, lettering and only each visible red rectangle's strokes.
    # The strict mask also excludes wide margins around the boxes.
    clean=(err<60)
    for s in (slice(0,6),slice(-6,None)):
        clean[:,s]=False
        clean[s,:]=False
    for x,y,x1,y1 in GEOM['drawn_boxes']:
        for k in (x,x1):clean[y-3:y1+4,k-4:k+5]=False
        for k in (y,y1):clean[k-4:k+5,x-3:x1+4]=False
    k=ndi.distance_transform_edt(~valid,return_distances=False,return_indices=True)
    return a,b.astype(float),m,clean,valid,m[tuple(k)]

def texture(img,sigma):
    # Remove the drawing's smooth color bands before aligning its heat layer.
    def channel(v):
        z=ndi.gaussian_filter(v,sigma)-ndi.gaussian_filter(v,4*sigma)
        var=ndi.gaussian_filter(z*z,7*sigma)
        return np.clip(z/np.sqrt(var+1.),-2.,2.)
    return [channel(v) for v in img.transpose(2,0,1)]

def locate(a,b,valid):
    h,w=valid.shape
    gy,gx=np.indices((h,w))
    # Mask the drawing in a window larger than each chamber, for both halves.
    keep=valid.copy()
    px=gx*(INITIAL[2]-INITIAL[0])/(w-1.)+INITIAL[0]
    py=gy*(INITIAL[3]-INITIAL[1])/(h-1.)+INITIAL[1]
    for p in ROOMS.values():
        xmin,ymin=p.min(0)-94
        xmax,ymax=p.max(0)+94
        keep&=~((px>xmin)&(px<xmax)&(py>ymin)&(py<ymax))
    train=keep&((gy//40)%2==0)&(gx%8==0)&(gy%6==0)
    val=keep&((gy//40)%2==1)&(gx%6==0)&(gy%5==0)
    def subset(s):
        return gx[s]/(w-1.),gy[s]/(h-1.)
    tx,ty=subset(train)
    vx,vy=subset(val)
    def coords(p,x,y):
        return [p[1]+y*(p[3]-p[1]),p[0]+x*(p[2]-p[0])]
    def align(p,x,y):
        xy=coords(p,x,y)
        return np.concatenate([ndi.map_coordinates(v,xy,order=1,mode='nearest') for v in left])
    runs=[]
    # Start with the translation found without drawing labels in the section study.
    p=INITIAL+TRANSLATION
    for s in [11.,6.,3.,1.5]:
        left=texture(a,s*1.2)
        right=texture(b,s)
        target=np.concatenate([v[train] for v in right])
        def fun(t):
            return align(t,tx,ty)-target
        a1=least_squares(fun,p,bounds=(INITIAL-90,INITIAL+90),loss='soft_l1',f_scale=.4,max_nfev=45)
        p=a1.x
        other=np.concatenate([v[val] for v in right])
        def r(p,x=vx):
            return paper.corr(align(p,x,vy),other)
        runs.append(dict(sigma=s,box=p.tolist(),train=int(train.sum()),held_back=int(val.sum()),
                fit_corr=r(p),unchanged=r(INITIAL),translated=r(INITIAL+TRANSLATION),
                mirror=r(p,1-vx),success=bool(a1.success)))
    f=runs[-1]
    acceptable=f['fit_corr']>f['unchanged']+.1 and f['fit_corr']>f['mirror']
    return dict(stages=runs,passes=acceptable,bounds=p.tolist())

def coordinates(room):
    poly=ROOMS[room]
    x,y=poly.min(0)
    dx,dy=poly.max(0)-[x,y]
    mask=Image.new('L',(int(dx)+1,int(dy)+1),0)
    ImageDraw.Draw(mask).polygon([tuple(map(int,p)) for p in poly-[x,y]],fill=1)
    iy,ix=np.where(np.array(mask)>0)
    return np.stack((ix+x,iy+y))

def measure(samples,bounds,m,ok,step=4,dz=8,read=(0,0)):
    shifts=[(0,0)]+[(x*step,y*step) for x,y in product(range(-2,3),repeat=2) if x or y]
    shift=np.asarray(shifts)[:,None,:]+np.array([[0,-dz],[0,0],[0,dz]])[None,:,:]
    x0,y0,x1,y1=bounds
    x,y=samples
    ix=(x[None,None,:]+read[0]+SCALE*shift[:,:,0,None]-x0)*(m.shape[1]-1)/(x1-x0)
    iy=(y[None,None,:]+read[1]+SCALE*shift[:,:,1,None]-y0)*(m.shape[0]-1)/(y1-y0)
    visible=ndi.map_coordinates(ok,[iy,ix],order=0,cval=0,mode='constant')
    values=ndi.map_coordinates(m,[iy,ix],order=1,cval=0,mode='constant')
    count=visible.sum(axis=2)
    frac=count/len(x)
    mean=(values*visible).sum(axis=2)/np.maximum(1,count)
    valid=(frac>=.75).all(axis=1)
    delta=(mean[:,0]+mean[:,2])/2-mean[:,1]
    strict=np.minimum(mean[:,0],mean[:,2])-mean[:,1]
    def score(v):
        return int(np.sum((v[1:]>=v[0])&valid[1:])) if valid[0] else None
    return dict(coverage=frac[0].tolist(),values=[float(u) if k else None for u,k in zip(mean[0],count[0])],
                readable=bool(valid[0]),competitors=int(valid[1:].sum()),
                colder_than_both=bool(strict[0]>0) if valid[0] else None,
                contrast=float(delta[0]) if valid[0] else None,strict_contrast=float(strict[0]) if valid[0] else None,
                at_least_mean=score(delta),at_least_min=score(strict),
                translated_means=[row.tolist() if v else None for row,v in zip(mean[1:],valid[1:])])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    h=(HERE/'outlines_plan.sha256').read_text().split()[0]
    if paper.digest(HERE/'outlines_plan.json')!=h:raise ValueError('Changed design.')
    a,b,m,clean,valid,filled=setup(args.journal)
    registration=locate(a,b,valid)
    print(registration['stages'][-1],flush=True)
    receipt=dict(plan=h,registration=registration,rooms={},
        key='values are [above, original, below]. A positive contrast means a darker center. Controls have the same geometry.',
        limits='Only drawing coordinates and rendered color units are tested. The image does not specify acoustic echo strength.')
    for name in ROOMS:
        samples=coordinates(name)
        z={}
        variants=[('identity',INITIAL),('shift',INITIAL+TRANSLATION),('fit',registration['bounds'])]
        for key,bounds in variants:
            condition=measure(samples,bounds,m,clean)
            other=measure(samples,bounds,m,valid)
            fill=measure(samples,bounds,filled,np.ones_like(valid))
            if key=='fit' and not registration['passes']:
                key='rejected_fit'
            print(name,key,condition['readable'],condition['colder_than_both'],condition['competitors'],
                  condition['at_least_mean'],condition['values'],flush=True)
            z[key]=dict(main=condition,wide_annotation_mask=other,nearest_valid=fill)
        best=registration['bounds'] if registration['passes'] else INITIAL
        readings=[]
        for dx,dy in product((-4,0,4),repeat=2):
            r=measure(samples,best,m,clean,read=(dx,dy))
            readings.append(dict(dx=dx,dy=dy,readable=r['readable'],cold=r['colder_than_both'],contrast=r['contrast']))
        z['shifts']=readings
        z['spacing']=[dict(step=step,vertical=v,**measure(samples,best,m,clean,step=step,dz=v))
                      for step,v in product([2,4,6],[6,8,10]) if step!=4 or v!=8]
        receipt['rooms'][name]=z
    args.out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()

