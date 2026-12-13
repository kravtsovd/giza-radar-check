"""Match the two X33 Khafre profiles in geographical and display order.
analysis. Source photos and independent video frames remain with publishers.
See https://github.com/kravtsovd/giza-radar-check/issues/5#issuecomment-7671208411.
"""
from pathlib import Path
import argparse, hashlib, itertools, json
from PIL import Image
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata
from matplotlib import colormaps

HERE=Path(__file__).resolve().parent
PLAN=HERE/'opposite_plan.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()=='1987cef9469220b4765b9d2b7ceba4156a1af738cb3bec2bebf07cf845ad8239'
SOURCES=json.loads(PLAN.read_bytes())['sources']
Z=np.arange(.125,50.,.25)
BANDS=[(5,30),(0,50),(0,10),(10,30),(20,40),(30,50)]
N=217
PAL=cKDTree(255*colormaps['magma'](np.linspace(0,1,256))[:,:3])


def load(folder,s):
    p=folder/s['file']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==s['sha256']
    a=Image.open(p).convert('RGB')
    assert list(a.size)==s['size']
    return np.array(a)


def sample(a,s,dx=0,dy=0):
    l,t,r,b=s['plot']
    x=(l+(r-l)*(np.arange(N)+.5)/N).astype(int)+dx
    rgb=np.median(a[t+dy:b+dy,x[:,None]+np.arange(-1,2),:],axis=2)
    assert rgb.shape==(b-t,N,3)
    _,codes=PAL.query(rgb,workers=1)
    return rgb,codes


def values(s,reading,floor):
    rgb,codes=reading
    visible=(rgb.max(axis=-1)>floor)&(np.ptp(rgb,axis=-1)>=5)
    a=s['top']*codes*visible/255.
    z=(np.arange(len(a))+.5)*50/len(a)
    return np.stack([np.interp(Z,z,u) for u in a.T],axis=1)


def signed(k):
    return int(k if k<=N//2 else k-N)


def dot(x,y):
    d=(np.sum(x*x)*np.sum(y*y))**.5
    if d<1e-18:return None
    return float(np.sum(x*y)/d)


def score(x,y,store=False):
    # k means rolling y by k positions to the north if west has been reversed.
    x,y=np.atleast_2d(x,y)
    den=np.sqrt(np.sum(x*x)*np.sum(y*y))
    if den<1.e-18:return None
    c=np.fft.irfft(np.sum(np.fft.rfft(x,axis=1)*np.conj(np.fft.rfft(y,axis=1)),axis=0),n=N)/den
    k=int(np.argmax(c))
    for j in (0,1,k,N-1):
        assert abs(dot(x,np.roll(y,j,axis=1))-c[j])<5.e-12
    assert np.max(np.abs(c))<1.0000001
    nearby=np.max(np.stack([np.roll(c,j) for j in range(-3,4)]),axis=0)
    def other(r):
        return int(np.sum(r[1:]>=r[0]-1e-12))
    q=dict(cosine=round(float(c[0]),7),others_ge=other(c),
           best=round(float(c[k]),7),shift=signed(k),
           near_best=round(float(nearby[0]),7),near_others_ge=other(nearby))
    if store:q['scores']=np.round(c,7).tolist()
    return q


def compare(a,b,lo=5,hi=30,sigma=0,store=False,basic=False):
    take=(Z>=lo)&(Z<hi)
    x=a[take];y=b[take]
    if sigma:
        x,y=(gaussian_filter1d(k,sigma,axis=1,mode='wrap') for k in (x,y))
    def center(k):return k-k.mean(axis=1,keepdims=True)
    u,v=center(x),center(y)
    out=dict(map=score(u,v,store),profile=score(u.mean(0),v.mean(0),store))
    if not basic:
        ranks=lambda m:center(rankdata(m,axis=1,method='average'))
        out.update(raw=score(x,y),rank=score(ranks(x),ranks(y)))
    return out


def describe(a):
    j,i=np.unravel_index(a.argmax(),a.shape)
    # Count uninterrupted visible marks at each row. JPEG makes the ends uncertain.
    # Requiring two consecutive resampled rows avoids counting a single isolated row as a column.
    def spans(k):
        lengths=[]
        for row in k:
            r=np.diff(np.r_[0,row,0].astype(np.int32))
            lengths.extend((np.flatnonzero(r<0)-np.flatnonzero(r>0)).tolist())
        return dict(n=len(lengths),width20_25=sum(20<=x<=25 for x in lengths),
                    longest=max(lengths,default=0),
                    most_common=int(np.bincount(lengths).argmax()) if lengths else 0,
                    q25_50_75=np.round(np.quantile(lengths,[.25,.5,.75]),3).tolist() if lengths else None)
    return dict(peak_P=int(i),peak_z=float(Z[j]),peak=round(float(a[j,i]),7),visible=int((a>0).sum()),
          rows=spans(a>0),persistent_rows=spans((a[1:]>0)&(a[:-1]>0)))


def summarize(srcs,mode):
    base=[];desc=[];pixels=[]
    for s,img in srcs:
        pixels.append({(dx,dy):sample(img,s,dx,dy) for dx,dy in itertools.product((-1,0,1),repeat=2)})
        a=values(s,pixels[-1][0,0],12)
        base.append(a)
        desc.append(dict(source=s['name'],**describe(a)))
    detailed=[]
    for b in BANDS:
        for sigma in (0,2,5):
            for reverse in (True,False):
                a,y=base
                res=compare(a,y[:,::-1] if reverse else y,*b,sigma,store=b==BANDS[0] and sigma in (0,5))
                detailed.append(dict(band=b,sigma=sigma,west_reversed=reverse,**res))
    shifts=[];widths=[]
    for floor in (6,12,18,24):
        scans=[{k:values(s,q,floor) for k,q in p.items()} for (s,a),p in zip(srcs,pixels)]
        widths.append(dict(floor=floor,panels=[describe(k[0,0]) for k in scans]))
        for k,x in scans[0].items():
            for j,y in scans[1].items():
                q=compare(x,y[:,::-1],basic=True)
                shifts.append([floor,*k,*j,*[q[key][sub] for key in ('map','profile') for sub in ('cosine','others_ge')]])
    sensitivity=np.array(shifts)[:,5:]
    return dict(mode=mode,panels=desc,comparisons=detailed,widths=widths,
                stress_columns='floor, east dx dy, west dx dy, map cosine, other shifts >=, profile cosine, other shifts >=',
                stress_min=sensitivity.min(0).tolist(),stress_max=sensitivity.max(0).tolist(),stress=shifts),base


def main():
    p=argparse.ArgumentParser()
    p.add_argument('photos',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--frames',type=Path,help='Optional exact video JPEGs for positive controls')
    a=p.parse_args()
    def pair(folder,q,mode):
        return summarize([(s,load(folder,s)) for s in q],mode)
    results,c=pair(a.photos,SOURCES[0:2],'photographs')
    out=dict(plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),photos=results,
         scope='Linear position and nominal depth, digitized scores. Other shifts describe relative placement. No p-values.')
    if a.frames:
        out['video'],v=pair(a.frames,SOURCES[2:4],'frames')
        out['copies']={label:compare(q,t,store=True) for q,t,label in zip(c,v,['east','west'])}
    a.out.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    for q in ['photos','video']:
        if q not in out:continue
        y=out[q]
        print(q,[(x['map']['cosine'],x['map']['others_ge'],x['profile']['cosine'],x['profile']['others_ge']) for x in y['comparisons'][:6]])
        print('stress',y['stress_min'],y['stress_max'])
    if 'copies' in out:
        print('control',[(k,r['map']['cosine'],r['map']['others_ge']) for k,r in out['copies'].items()])


if __name__=='__main__':
    main()

