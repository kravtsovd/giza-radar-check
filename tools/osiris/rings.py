"""Recover published annotations in the coordinate frame of the original plot."""
from x50 import check, Path, json, np, ndimage, HERE, DESIGN
from score_line import write
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from PIL import Image
from matplotlib import colormaps
import argparse

PLAN=json.loads((HERE/'rings_design.json').read_text())
LEFT,RIGHT,TOP,BOTTOM=PLAN['bounds_px']
X_SCALE=(RIGHT-LEFT)/149
Z_SCALE=(BOTTOM-TOP)/100
P=np.arange(149)[:,None]
D=(np.arange(TOP,BOTTOM)+.5-TOP)/Z_SCALE

def get_rings(a):
    region=a[TOP+2:BOTTOM-2,LEFT+2:RIGHT-2]
    lab,_=ndimage.label(region.min(2)>172,np.ones((3,3)))
    rings=[]
    for iy,ix in ndimage.find_objects(lab):
        if ix.stop-ix.start<=35 or iy.stop-iy.start<=20:continue
        xl,xr=ix.start+2+LEFT,ix.stop+2+LEFT
        yt,yb=iy.start+2+TOP,iy.stop+2+TOP
        p=(((xl+xr)/2)-LEFT)/X_SCALE-.5
        z=(((yt+yb)/2)-TOP)/Z_SCALE
        rings.append(dict(number=len(rings)+1,xy_box=[xl,xr,yt,yb],p=p,z=z,rp=(xr-xl)/2/X_SCALE,rz=(yb-yt)/2/Z_SCALE))
    assert len(rings)==9
    return rings

def raster(a):
    xs=np.floor(LEFT+(np.arange(149)+.5)*X_SCALE).astype(int)
    pix=np.median(np.stack([a[TOP:BOTTOM,xs+i,:] for i in range(-2,3)]),axis=0).transpose(1,0,2)
    lut=colormaps['magma'](np.linspace(0.,1.,256))[:,:3]*255
    _,code=cKDTree(lut).query(pix,workers=1)
    return pix,code

def screen(data,floor):
    pix,code=data
    visible=(pix.max(-1)>floor)&(np.ptp(pix,axis=2)>=5)
    return visible*code/255.

def overlap(u,v):
    both=(u&v).sum()
    return dict(precision=float(both/u.sum()),recall=float(both/v.sum()),jaccard=float(both/(u|v).sum()))

def horizontal(x,r):
    mask=(((P-r['p'])/r['rp'])**2+((D-r['z'])/r['rz'])**2<=1)
    low=int(np.ceil(-.5-r['p']+r['rp']))
    high=int(np.floor(148.5-r['p']-r['rp']))
    assert low<=0<=high
    i,j=np.nonzero(mask)
    ix=np.arange(low,high+1)
    mean=np.array([x[i+k,j].mean() for k in ix])
    return dict(coverage=float((x[mask]>0).mean()),observed=float(mean[-low]),
                n_other=int(high-low),other_ge=int(np.sum(mean>=mean[-low])-1),
                best_offset=int(ix[np.argmax(mean)]),best=float(mean.max()))

def fit(a,rings):
    res={}
    for kind in ('A','B','C'):
        template=DESIGN['benchmark'][kind]
        delta=[]
        for (l,b,t,h),ring in zip(template,rings[:3]):
            p,z=ring['p'],ring['z']
            horizontal_gap=max(l-p-ring['rp'],p-ring['rp']-b,0)
            vertical_gap=max(t-z-ring['rz'],z-ring['rz']-h,0)
            delta.append(dict(rectangle=[l,b,t,h],center_dp=p-(l+b)/2,center_dz=z-(t+h)/2,
                horizontal_gap=horizontal_gap,vertical_gap=vertical_gap,nominal_overlap_possible=not (horizontal_gap or vertical_gap)))
        delta_p=np.array([q['center_dp'] for q in delta])
        delta_z=np.array([q['center_dz'] for q in delta])
        score=[]
        for pos in range(-min(m[0] for m in template),149-max(m[1] for m in template)):
            levels=[a[l+pos:b+pos+1,(D>=t)&(D<=h)].mean() for l,b,t,h in template]
            score.append([pos,float(np.mean(levels)),list(map(float,levels))])
        bypos={i:v for i,v,_ in score}
        guess=int(round(delta_p.mean()))
        res[kind]=dict(all=delta,translation_x=float(delta_p.mean()),rms_x_after=float(delta_p.std()),
            translation_z=float(delta_z.mean()),rms_z_before=float(np.sqrt(np.mean(delta_z**2))),
            rms_z_after=float(delta_z.std()),at_zero=float(bypos[0]),at_rounded_shift=float(bypos[guess]),rounded_shift=guess,
            all_ge_zero=int(sum(row[1]>=bypos[0] for row in score)-1),all_ge_shift=int(sum(row[1]>=bypos[guess] for row in score)-1),
            best_shift=max(score,key=lambda k:k[1]),alternatives=len(score)-1,shifts=score)
    return res

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--photos',type=Path,required=True,help='F2.jpg, Manu-OS-2-1.jpeg, Manu-OS-3-1.jpeg, f1.jpg')
    p.add_argument('--work',type=Path,required=True)
    args=p.parse_args()
    files=[]
    for v in PLAN['urls'][:4]:
        path=args.photos/v['link'].split('/')[-1]
        check(path,v['sha256'])
        files.append(np.array(Image.open(path).convert('RGB')))
    rings=get_rings(files[0])
    second=get_rings(files[3])
    count=np.array([row['xy_box'] for row in rings])
    other=np.array([row['xy_box'] for row in second])
    v2,v3=map(raster,files[1:3])
    out={'rings':rings,'max_box_change_px':int(abs(count-other).max()),
         'two_pixel_change_p_z':[2/X_SCALE,2/Z_SCALE],'tests':{}}
    for floor in [6,12,18,24]:
        first,last=screen(v2,floor),screen(v3,floor)
        run=ndimage.binary_opening(first>0,structure=np.ones((8,1)))
        same=(last>0)&(first>0)
        a=dict(p1=float((first>0).mean()),p8=float((last>0).mean()),recreated=float(run.mean()),
               raw=overlap(first>0,last>0),opening=overlap(run,last>0),
               spearman_shared=float(spearmanr(first[same],last[same]).statistic),
               spearman_whole=float(spearmanr(first.ravel(),last.ravel()).statistic),
               ring_strength=[horizontal(last,r) for r in rings],templates=fit(last,rings))
        out['tests'][str(floor)]=a
    write(args.work/'rings.json',out)
    print('pixel difference',out['max_box_change_px'])
    print('labels',[(round(r['p'],2),round(r['z'],2)) for r in rings])
    print('opening',out['tests']['12']['opening'])
    for k,v in out['tests']['12']['templates'].items():print(k,v['translation_x'],v['rms_x_after'],v['translation_z'],v['all_ge_zero'],v['all_ge_shift'])
if __name__=='__main__':main()
