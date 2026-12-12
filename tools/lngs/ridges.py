"""Measure cross-track contrast on the public Gran Sasso video. No input images are distributed."""
from pathlib import Path
import argparse
import json
import math
import replay as r
from replay import np, ROOT, checksum, distance_transform_edt
from scipy.ndimage import map_coordinates

# A common visible support prevents dark cropped ends from deciding the contrast.
PATTERNS = {
    'center': ([-4,0,4], [-18,-14,14,18]),
    'narrow': ([-2,0,2], [-9,-7,7,9]),
    'wide': ([-8,-4,0,4,8], [-20,-16,16,20]),
    'edges': ([-10,-8,8,10], [-20,-18,-2,0,2,18,20]),
    'trough': ([-18,-14,14,18], [-4,0,4]),
}
OFFSETS = sorted(set(x for a in PATTERNS.values() for part in a for x in part))
W = np.array([[(x in a)/len(a) - (x in b)/len(b) for x in OFFSETS] for a,b in PATTERNS.values()])
CHANNELS = {'warm':[2.,1.,0.], 'green':[0.,1.,0.], 'luma':[.2126,.7152,.0722]}
PRIMARY = 'warm/center'
NAMES = [c+'/'+a for c in CHANNELS for a in PATTERNS]
EPS = 1e-11


def rotation(degrees):
    theta = math.radians(degrees)
    co, si = math.cos(theta), math.sin(theta)
    return np.array([[co,si],[-si,co]])


def cross_sections(proto, keys, valid, d):
    pts, sizes, lengths = [], [], []
    for k in keys:
        a,b = np.array(proto['centerlines_xy'][k],float)
        unit = (b-a)/np.linalg.norm(b-a)
        normal = np.array([-unit[1],unit[0]])
        n = math.ceil(math.dist(a,b))
        midpoints = a+(np.arange(n)[:,None]+.5)*(b-a)/n
        inside = midpoints[r.get_valid(midpoints,d>22)]
        sizes.append(len(inside))
        lengths.append(n)
        assert sizes[-1] > 0
        pts.append(inside[:,None,:]+normal[None,None,:]*np.array(OFFSETS)[None,:,None])
    return np.concatenate(pts),np.array(sizes),lengths


def cases(proto):
    test = [('display',0.,0.,0)] + list(r.poses(proto))
    a,b = np.array(proto['centerlines_xy']['hall_middle'])
    for angle in [np.array([1.,0.]),np.array([0.,1.]),((b-a)/np.linalg.norm(b-a)) @ rotation(90)]:
        for delta in [-6,-3,3,6]:
            dx,dy=angle*delta
            test.append(('jitter',float(dx),float(dy),0))
    coords = np.array([t[1:] for t in test])
    assert len(np.unique(coords.round(6),axis=0)) == len(test)
    return test


def eligible(proto, traces, valid, d):
    pivot = np.array(proto['controls']['pivot_xy'])
    rendered = {}
    for family,dx,dy,angle in cases(proto):
        if angle not in rendered:
            rendered[angle]=np.einsum('ijd,dl->ijl',traces-pivot,rotation(angle))+pivot
        q = rendered[angle]
        shift=np.array([dx,dy])
        if family!='jitter' and not np.all(r.get_valid(q[:,OFFSETS.index(0)]+shift,d>22)):
            continue
        xy=q+shift
        v=np.floor(xy).astype(int)
        if v.min()<0 or v[:,:,0].max()+1>=valid.shape[1] or v[:,:,1].max()+1>=valid.shape[0]:
            continue
        i,j=v[:,:,0],v[:,:,1]
        if not np.all(valid[j,i] & valid[j+1,i] & valid[j,i+1] & valid[j+1,i+1]):
            continue
        yield (family,dx,dy,angle),xy


def evaluate(images,xys,counts):
    channels=[]
    yx=np.moveaxis(np.asarray(xys)[...,::-1],-1,0)
    for img in images:
        z=map_coordinates(img,yx,order=1,prefilter=False,mode='constant',cval=np.nan)
        channels.append(np.einsum('ijl,kl->ijk',z,W))
    data=np.concatenate(channels,axis=2)
    assert np.isfinite(data).all()
    idx=np.cumsum(np.r_[0,counts])[:-1]
    def mean(a):
        return np.add.reduceat(a,idx,axis=1)/counts[None,:,None]
    return mean(data),mean(data>EPS)


def scalar_check(frame,rail):
    def sample(x,y):
        i,j=int(x),int(y)
        return sum((1-abs(x-i-u))*(1-abs(y-j-v))*(
            2.*frame[j+v,i+u,0]+frame[j+v,i+u,1])/255. for u in (0,1) for v in (0,1))
    def avg(coords,t):
        return np.mean([sample(*coords[OFFSETS.index(index)]) for index in t])
    plus,minus=PATTERNS['center']
    return np.mean([avg(q,plus)-avg(q,minus) for q in rail])


def results(frame,proto,keys):
    valid,_=r.analysis_domain(proto)
    d=distance_transform_edt(valid)
    traces,counts,full=cross_sections(proto,keys,valid,d)
    images=[np.einsum('ijd,d->ij',frame,np.array(weights))/255 for weights in CHANNELS.values()]
    known=[]
    values=[]
    positive=[]
    buf=[]
    def consume():
        mu,sign=evaluate(images,buf,counts)
        values.extend(mu)
        positive.extend(sign)
        buf.clear()
    for label,xy in eligible(proto,traces,valid,d):
        known.append(label)
        buf.append(xy)
        if len(buf)==24:
            consume()
    if buf:consume()
    assert known[0][0]=='display'
    values=np.array(values)
    pos=np.array(positive)
    i=0
    for j,n in enumerate(counts):
        q=scalar_check(frame,traces[i:i+n])
        assert abs(q-values[0,j,0])<1e-10
        i+=n
    group=np.array([t[0] for t in known])
    candidates=~np.isin(group,['display','jitter'])
    angle=np.array([x[3] for x in known])
    all_scores=values.min(axis=1)
    def rank(mask,k):
        ids=np.flatnonzero(mask)
        if not len(ids):return None
        winner=ids[all_scores[ids,k].argmax()]
        count=int(np.sum(all_scores[ids,k]>=all_scores[0,k]-EPS))
        return dict(eligible=len(ids),at_least=count,rate=count/len(ids),
                    best_pose=known[winner],best_mean=values[winner,:,k].tolist(),
                    best_worst=float(all_scores[winner,k]))
    def score(k):
        allrank=rank(candidates,k)
        return dict(mean=values[0,:,k].tolist(),positive_fraction=pos[0,:,k].tolist(),
             worst=all_scores[0,k],poses=allrank,no_rotation=rank(candidates & (angle==0),k),
             passes=bool(allrank['rate']<=.05 and all_scores[0,k]>EPS))
    return dict(names=keys,visible=counts.tolist(),lengths=full,
             scores={lab:score(i) for i,lab in enumerate(NAMES)},
             jitter=[dict(shift=known[j][1:3],means=values[j,:,0].tolist()) for j in np.flatnonzero(group=='jitter')],
             primary_families={s:rank(group==s,0) for s in sorted(set(group[candidates]))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    lock=(ROOT/'ridge_plan.sha256').read_text().split()[0]
    plan=(ROOT/'ridge_plan.json').read_bytes()
    assert checksum(plan)==lock
    p=json.loads(plan)
    def open_exact(name,sha):
        source=(ROOT/name).read_bytes()
        if checksum(source)!=sha:raise ValueError('Changed '+name)
        return json.loads(source)
    proto=open_exact('protocol.json',p['source_protocol'])
    prior=open_exact('review.json',p['source_results'])
    source=proto['sources']['video']
    path=args.video or r.use_video(source,True)
    if checksum(path.read_bytes())!=source['sha256']:raise ValueError('Wrong video')
    frames=[]
    for j,pair in enumerate(proto['frame_pairs']):
        image,pts,sha=r.frame(path,pair['clean_first_at_or_after_s'])
        if sha!=prior['pairs'][j]['clean_rgb24_sha256']:raise ValueError('Changed RGB decode')
        frames.append(dict(pts=pts,sha256=sha,halls=results(image,proto,r.HALLS),road=results(image,proto,r.ROAD)))
    out=dict(plan=lock,primary=PRIMARY,frames=frames,pass_both={
        group:all(t[group]['scores'][PRIMARY]['passes'] for t in frames) for group in ('halls','road')})
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(checksum(args.out.read_bytes()))
    for group in ['halls','road']:
        for x in frames:
            print(group,x['pts'],x[group]['visible'],x[group]['scores'][PRIMARY])

if __name__=='__main__':main()
