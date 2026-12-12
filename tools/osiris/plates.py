"""Read figures from local JPEG copies. Do not distribute the photos.

Coordinates refer to the public 1024px versions in sweep_design.json.
Ranks are computed after sampling the model into the screen pixel grid.
A JPEG does not preserve exact zeros or original floating point scores.
"""
from x50 import np, Path, json, check
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from PIL import Image
import argparse
from score_sweep import Z50,result_name,write
from sweep import PLAN

JPEGS={'55689472546':'a2628c87ea7940aca07e8cba3e2722195d1732f205fd7fafe2a366b737b08638',
       '55693921201':PLAN['observed_sweep']['sha256']}
# Pixel bounds use half-open intervals. First and last two rows are excluded
# from comparisons. Max score and the palette are panel-specific.
SPECS={
 'dec4':(55.5,869.,128.,440.,149,0,0.02541),
 'dec6_b88d57':(46.5,473.,168.5,385.5,29,120,.65),
 'dec6_b1':(561.5,988.,173.5,390.5,29,120,.65)}

def sample(path,label,dx=0,dy=0,floor=0):
    start,end,top,bottom,n,offset,amplitude=SPECS[label]
    first=label=='dec4'
    rgb=np.asarray(Image.open(path).convert('RGB'),dtype=float)
    if first:
        from matplotlib import colormaps
        lut=colormaps['magma'](np.linspace(0,1,256))[:,:3]*255
    else:
        # The 4-pixel wide bar bleeds into white. Include deep-blue samples
        # from inside the plot. Only screen support is reliable here.
        lut=rgb[170:384,483:486].mean(1)[::-1]
        lut[:4]=np.array([17.,25.,79.])
    y=np.arange(int(np.ceil(top))+2,int(np.floor(bottom))-2)
    x=np.floor(start+(end-start)*(np.arange(n)+.5)/n).astype(int)
    width=1 if first else 3
    pix=np.median(np.stack([rgb[y[None,:]+dy,(x[:,None]+dx+i)] for i in range(-width,width+1)]),axis=0)
    _,idx=cKDTree(lut).query(pix,workers=1)
    val=amplitude*idx/(len(lut)-1)
    if first:
        val[pix.max(2)<=floor]=0
    else:
        # Reject horizontal grey grid lines.
        val=np.where(((pix[:,:,2]-pix[:,:,0])>max(floor,16))&(pix[:,:,2]>32),
                     np.maximum(amplitude/(len(lut)-1),val),0)
    return (y+.5-top)/(bottom-top)*50,val

def model(a,label,z):
    _,_,_,_,n,i,_=SPECS[label]
    j=np.argmin(abs(Z50[:,None]-z),axis=0)
    return a[i:i+n,j].astype(float)

def corr(a,b):
    u=rankdata(a,axis=None);v=rankdata(b,axis=None)
    if np.ptp(u)==0 or np.ptp(v)==0:return None
    u-=u.mean();v-=v.mean()
    return float(np.sum(u*v)/np.sqrt(np.sum(u*u)*np.sum(v*v)))

def metric(a,b,z,start,full=True):
    y,x=np.unravel_index(b.argmax(),b.shape)
    i,j=np.unravel_index(a.argmax(),a.shape)
    apos=a>0;bpos=b>0
    out=dict(screen_area=float(apos.mean()),model_area=float(bpos.mean()),
             overlap=int((apos&bpos).sum()),cells=int(a.size),
             recall=float(bpos[apos].mean()) if apos.any() else None,
             precision=float(apos[bpos].mean()) if bpos.any() else None,
             iou=float((apos&bpos).sum()/max((apos|bpos).sum(),1)),
             spearman=corr(a,b),along_track=corr(a.sum(1),b.sum(1)),
             x_depth_peak_screen=[int(i+start),round(float(z[j]),3),round(float(a[i,j]),6)],
             x_depth_peak_model=[int(y+start),round(float(z[x]),3),round(float(b[y,x]),6)])
    if full:
        # Compare with the same map shifted along the line, retaining its structure.
        lo=8 if not start else 3
        values=np.array([corr(a,np.roll(b,k,axis=0)) for k in range(lo,len(a)-lo+1)])
        out.update(translations=len(values),
                   at_least=int((values>=out['spearman']).sum()) if out['spearman'] is not None else None)
    return out

def run(work,source):
    result={}
    for label,gap,key in [('dec4',2,'b0.3_p10'),('dec6_b88d57',88.57,'b0.3_p5'),('dec6_b1',1,'b0.3_p5')]:
        image=list(JPEGS)[int(label!='dec4')]
        path=source/(image+'.jpg')
        check(path,JPEGS[image])
        filename=work/(result_name('raw',gap)+'.npz')
        with np.load(filename,allow_pickle=False) as x:
            maps=x[key]
        start=SPECS[label][5]
        items=[]
        floor=12 if label=='dec4' else 16
        for dx in (0,-1,1):
            for dy in (0,-1,1):
                for cut in ([floor,0,6,18,24] if dx==dy==0 and label=='dec4' else [floor]):
                    z,u=sample(path,label,dx,dy,cut)
                    v=model(maps,label,z)
                    items.append(dict(dx=dx,dy=dy,floor=cut,**metric(u,v,z,start,full=dx==dy==0 and cut==floor)))
        print(label,items[0],flush=True)
        result[label]=dict(figure='https://www.flickr.com/photos/manu_seyfzadeh/'+image,
            sha256=JPEGS[image],recipe=filename.stem,gate=key,primary=items[0],sensitivity=items[1:],
            qualification='Screen colors are approximate, especially Dec 6. Rotations give a descriptive rank only.')
    write(work/'figure_comparison.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--photos',required=True,type=Path)
    args=p.parse_args()
    run(args.work,args.photos)
