"""Measure internal spatial agreement in the public Yoshimura scan file.

See y_profile_plan.json. Coordinates are local to this illustrated set of
lines. Nothing is matched to an external site or an excavation inventory.
"""
from pathlib import Path
import base64
import argparse
import json
import hashlib
from itertools import product
import numpy as np
from scipy import ndimage, optimize, signal
from scipy.spatial import cKDTree
from scipy.sparse import csgraph,coo_matrix
from PIL import Image

HERE=Path(__file__).resolve().parent
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
LOCK,NAME=(HERE/'y_profile_plan.sha256').read_text().split()
assert sha(HERE/NAME)==LOCK
PLAN=json.loads((HERE/NAME).read_text())
DATA=PLAN['data']
assert sha(HERE/DATA['base_plan'])==DATA['base_sha256']
BASE=json.loads((HERE/DATA['base_plan']).read_text())
REGIONS=['West','Tip']
RANGES={'radar':[.5,2.],'map':[.1,5.],'resistivity':[3.5,10.],'deep':[25.,48.]}


def load(path):
    assert sha(path)==BASE['yoshimura_sha256']
    view=json.JSONDecoder().raw_decode(path.read_text(encoding='utf-8').split('const DATA=')[-1])[0]
    depth=np.array(view['depth_m'])
    np.testing.assert_allclose(depth,.1+np.arange(999)*.05,rtol=0,atol=1.e-8)
    source=np.zeros((8,62,len(depth)))
    locations=np.full((8,62,2),np.nan)
    available=np.zeros((8,62),bool)
    progress=np.full((8,62),np.nan)
    altitude=np.full((8,62),np.nan)
    ends=[]
    for i,l in enumerate(view['lines']):
        assert l['name']==f'Y{27+i}'
        v=np.frombuffer(base64.b64decode(l['score_float32_base64'],validate=True),dtype='<f4').reshape(l['score_shape'])
        n=len(v)
        assert np.isfinite(v).all() and v.min()>=0 and v.shape==(l['positions'],len(depth))
        assert (v>0).sum()==l['positive_cells']
        loc=np.column_stack((l['east_m'],l['north_m']))
        distance=np.asarray(l['distance_m'])
        assert np.all(np.diff(distance)>0) and distance[0]==0
        source[i,:n]=v
        available[i,:n]=True
        locations[i,:n]=loc
        altitude[i,:n]=l['surface_relative_m']
        progress[i,:n]=distance/distance[-1]
        ends.append(loc[[0,-1]])
    return depth,source,available,locations,altitude,progress,np.array(ends)


def regions(img):
    red,green,blue=img[:880].astype('i2').transpose(2,0,1)
    y,x=np.mgrid[:880,:img.shape[1]]
    roi=(x>1100)&(x<2200)&(y>450)
    yellow=roi&(red>175)&(green>173)&(blue<128)&(red-blue>95)&(green-blue>75)
    ys,xs=np.where(yellow)
    t=(xs-1167)*.14+ys
    counts=np.bincount(np.rint(t).astype(int))
    peaks=signal.find_peaks(counts,distance=23,height=50)[0]
    assert len(peaks)==7
    endpoints=[]
    for peak in peaks[::-1]:
        ix=abs(t-peak)<12
        xs0=xs[ix]
        slope,b=np.polyfit(xs0,ys[ix],1)
        endpoints.append([[k,slope*k+b] for k in (xs0.min(),xs0.max())])
    mask=roi&(red>145)&(red-green>100)&(red-blue>100)
    lab,n=ndimage.label(mask,np.ones((3,3)))
    bounds=[]
    for j,sl in enumerate(ndimage.find_objects(lab),1):
        if sl[0].start>=825 or sl[0].stop-sl[0].start<150:continue
        y,x=np.where(lab==j)
        pts=np.column_stack([x,y])
        cen=.5*(pts.max(0)+pts.min(0))
        dim=.5*np.ptp(pts,axis=0)
        def cost(c):
            d=c[:2];r=c[2:4]
            return np.linalg.norm((pts-d)/r,axis=1)-1.
        fit=optimize.least_squares(cost,np.r_[cen,dim],loss='soft_l1',f_scale=.05)
        assert fit.success and min(fit.x[2:])>0
        bounds.append(dict(center=fit.x[:2],radius=fit.x[2:],
                           outline_rms_px=np.sqrt((cost(fit.x)**2).mean())*np.mean(fit.x[2:])))
    bounds.sort(key=lambda b:b['center'][0])
    return np.array(endpoints),bounds


def fit(ends,drawn,locations,t):
    x=ends[:7].reshape(-1,2).copy()
    x[:,1]*=-1.
    y=drawn.reshape(-1,2)
    a=np.column_stack((x,np.ones(len(x))))
    b=np.linalg.lstsq(a,y,rcond=None)[0]
    z=x[:,0]+1j*x[:,1]
    v=y[:,0]+1j*y[:,1]
    rot=np.linalg.lstsq(np.column_stack([z,np.ones_like(z)]),v,rcond=None)[0]
    z0,w0=rot
    k=np.array([[z0.real,z0.imag],[-z0.imag,z0.real],[w0.real,w0.imag]])
    out={}
    maps={'drawing':drawn[:,0,None,:]+np.diff(drawn,axis=1)*t[:7,:,None]}
    for key,coef in [('similarity',k),('affine',b)]:
        guess=np.einsum('ij,jk->ik',a,coef)
        d=np.linalg.norm(guess-y,axis=1)
        out[key]=dict(fitted_endpoints=guess.reshape(7,2,2),rms_px=np.sqrt(np.mean(d*d)),
                      max_px=d.max(),residuals_px=d,coefficients=coef)
        maps[key]=np.einsum('ijk,kl->ijl',locations[:7]*[1,-1],coef[:2])+coef[2]
    scale=np.linalg.norm(drawn[:,1]-drawn[:,0],axis=1)/np.linalg.norm(ends[:7,1]-ends[:7,0],axis=1)
    out.update(px_per_m_by_line=scale,median_px_per_m=float(np.median(scale)))
    return maps,out


def in_ellipse(points,ring,extra=0):
    return np.linalg.norm((points-ring['center'])/(ring['radius']+extra),axis=-1)<=1


def composite(img,ring,points,scale):
    ys,xs=np.mgrid[450:840,1100:2050]
    xy=np.stack([xs,ys],axis=-1)
    keep=in_ellipse(xy,ring)
    cut=img[ys,xs].astype(float)
    excess=cut[...,0]-cut[...,1:].mean(-1)
    peak=np.max(excess[keep])
    q=xy[keep&(excess==peak)]
    cells=points[np.isfinite(points).all(-1)]
    sample=cKDTree(cells)
    dists={}
    for limit in [35,60]:
        pixels=xy[keep&(excess>=limit)]
        if not len(pixels):
            dists[limit]=None
            continue
        d,j=sample.query(pixels)
        # Use the full 1 m trajectory between sample points, not only nodes.
        segment=[]
        for row in points:
            v=row[np.isfinite(row).all(-1)]
            start=v[0]
            delta=v[-1]-start
            u=np.clip(np.einsum('ij,j->i',pixels-start,delta)/np.dot(delta,delta),0.,1.)
            segment.append(float(np.linalg.norm(pixels-(start+u[:,None]*delta),axis=1).min()))
        dists[limit]=dict(n=len(d),fraction_in_ring=float(len(d)/keep.sum()),
            closest_sample_m=d.min()/scale,closest_segment_m=min(segment)/scale,
            line_distances_m=np.array(segment)/scale,
            lines_within_one_pixel=int(np.sum(np.array(segment)<=1.)),
            nearest_pixel=pixels[np.argmin(d)],nearest_sample=cells[j[np.argmin(d)]])
    return dict(peak=peak,peak_pixel=q.mean(0),peak_distance_m=float(sample.query(q)[0].min()/scale),thresholds=dists)


def summary(scores,mask,levels):
    if not mask.any() or not levels.any():return None
    v=scores[:,:,levels]
    t=v[mask]
    cells=(v>0)&mask[...,None]
    good=np.flatnonzero(cells.any((1,2)))
    return dict(n=int(mask.sum()),samples=int(t.size),positive=int(cells.sum()),
                positions_with_positive=int(cells.any(2).sum()),lines=(good+27),
                per_line=cells.sum((1,2)),mean=float(t.mean()),sum=float(t.sum()),max=float(t.max()))


def rank0(values,labels):
    n=labels.index(0)
    v=np.array(values)
    return dict(others=len(v)-1,at_least=int((v>=v[n]).sum()-1),strictly_greater=int((v>v[n]).sum()),
                best_shifts=np.array(labels)[v==v.max()],peak=float(v.max()),
                center=float(v[n]),med=float(np.median(v)),labels=labels,scores=v)


def ranks(scores,mask,depth,available,interval):
    if not mask.any():return {}
    lo,hi=interval
    levels=(depth>=lo)&(depth<=hi)
    m=scores[:,:,levels].mean(2)
    sel=scores[mask].mean(0)
    labels=[];vals=[]
    i,p=np.where(mask)
    for k in range(-61,62):
        if min(p+k)<0 or max(p+k)>=mask.shape[1] or not available[i,p+k].all():continue
        labels.append(k)
        vals.append(m[i,p+k].mean())
    seq=[];rel=[]
    for k in range(-99,100):
        q=np.flatnonzero(levels)+10*k
        if min(q)<0 or max(q)>=len(depth):continue
        seq.append(.5*k)
        rel.append(sel[q].mean())
    out=dict(position=rank0(vals,labels),depth=rank0(rel,seq))
    np.testing.assert_allclose(out['depth']['center'],out['position']['center'],atol=1.e-12,rtol=0.)
    return out
def components(scores,depth,locations,altitude,interval,mode):
    lo,hi=interval
    active=(scores>0)&((depth>=lo)&(depth<=hi))[None,None,:]
    n=int(active.sum())
    if mode in ('six','twenty_six'):
        lab,count=ndimage.label(active,ndimage.generate_binary_structure(3,1 if mode=='six' else 3))
    else:
        # one half metre across adjacent lines only. Preserve within-line boundaries.
        lab,count=ndimage.label(active,ndimage.generate_binary_structure(3,1))
        i,p,k=np.where(active)
        links=[]
        for dp,dk in product((-1,0,1),range(-10,11)):
            q=i+1
            r=p+dp
            v=k+dk
            valid=(q<lab.shape[0])&(r>=0)&(r<lab.shape[1])&(v>=0)&(v<len(depth))
            src=lab[i[valid],p[valid],k[valid]]
            dst=lab[q[valid],r[valid],v[valid]]
            j=(dst>0)&(src!=dst)
            if j.any():links.append(np.column_stack([src[j],dst[j]]))
        if links:
            edges=np.unique(np.concatenate(links),axis=0)
            a,b=edges.T
            graph=coo_matrix((np.ones(len(a)),(a-1,b-1)),shape=(count,count))
            count,index=csgraph.connected_components(graph,directed=False)
            lab=np.r_[0,index+1][lab]
    rows=[]
    for k,sl in enumerate(ndimage.find_objects(lab),1):
        a=lab[sl]==k
        line,p,z=[ind+s.start for ind,s in zip(np.where(a),sl)]
        pos=locations[line,p]
        unique=np.unique(pos,axis=0)
        v=scores[line,p,z]
        d=depth[z]
        el=altitude[line,p]-d
        rows.append(dict(n=int(a.sum()),lines=np.unique(line)+27,positions=len(unique),
                         east_span_m=float(np.ptp(unique[:,0])),north_span_m=float(np.ptp(unique[:,1])),
                         depth_m=[float(d.min()),float(d.max())],
                         relative_to_first_m=[float(el.min()),float(el.max())],
                         peak=float(v.max()),total=float(v.sum())))
    assert len(rows)==count and sum(q['n'] for q in rows)==n
    rows.sort(key=lambda x:-x['n'])
    return dict(total_cells=n,objects=len(rows),largest_line_count=max([len(r['lines']) for r in rows] or [0]),
                multi=sum(len(r['lines'])>=2 for r in rows),multi_cells=sum(r['n'] for r in rows if len(r['lines'])>=2),
                largest=rows[:20])


def encode(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('viewer',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'y_profile_results.json')
    args=parser.parse_args()
    depth,a,available,locations,altitude,t,ends=load(args.viewer)
    sheets={}
    for img in ('j3','j4','composite'):
        url,key=DATA[img]
        path=args.folder/url.split('/')[-1]
        assert sha(path)==key
        sheets[img]=np.array(Image.open(path).convert('RGB'))
        assert sheets[img].shape==(2717,3464,3)
    drawn,bounds=regions(sheets['j4'])
    drawn3,bounds3=regions(sheets['j3'])
    assert len(bounds)==2 and len(bounds3)==1
    maps,fit_stats=fit(ends,drawn,locations,t)
    m0=maps['drawing']
    px=fit_stats['median_px_per_m']
    compare=np.linalg.norm(drawn3-drawn,axis=2)
    scores=a[:7]
    post9=ndimage.binary_opening(scores>0,structure=np.ones((1,9,1),bool))*scores
    assert (a[7]==0).all() and np.count_nonzero(a)==11456
    out=dict(plan=LOCK,code=sha(Path(__file__)),marks=drawn,repeated=drawn3,
             bounds=bounds,west_check=bounds3,residuals_px=compare,map_fit=fit_stats,masks={},components={})
    print('map',px,fit_stats['similarity']['rms_px'],fit_stats['affine']['rms_px'],compare.max())
    for k,(name,ring) in enumerate(zip(REGIONS,bounds)):
        mask=in_ellipse(m0,ring)
        center=dict(inside=mask.sum(axis=1),column_indices=[np.flatnonzero(z) for z in mask],
                    composite=composite(sheets['composite'],ring,m0,px),bands={},variations=[])
        print(name,center['inside'],center['composite']['peak_distance_m'])
        for title,interval in RANGES.items():
            levels=(depth>=interval[0])&(depth<=interval[1])
            core=summary(scores,mask,levels)
            assert core is not None
            centers=ranks(scores,mask,depth,available[:7],interval)
            center['bands'][title]=dict(summary=core,comparison=centers,
                     long_only=ranks(scores[:3],mask[:3],depth,available[:3],interval),
                     post9=summary(post9,mask,levels),post9_rank=ranks(post9,mask,depth,available[:7],interval))
            print(title,core['positive'],core['lines'],round(core['mean'],7),
                  [(x,centers[x]['at_least'],centers[x]['others']) for x in ('position','depth')])
        for label,geom in maps.items():
            for enlarge in (0.,2.,5.):
                roi=in_ellipse(geom,ring,enlarge*px)
                a0=dict(placement=label,margin_m=enlarge,inside=roi.sum(axis=1),
                        bands={title:summary(scores,roi,(depth>=i[0])&(depth<=i[1])) for title,i in RANGES.items()})
                center['variations'].append(a0)
        out['masks'][name]=center
    for tag,interval in RANGES.items():
        out['components'][tag]={}
        for label,b in [('eight',scores),('nine',post9)]:
            detail={mode:components(b,depth,locations[:7],altitude[:7],interval,mode)
                    for mode in ['six','twenty_six','relaxed']}
            out['components'][tag][label]=detail
            print(tag,label,[(key,v['objects'],v['largest_line_count'],v['multi_cells'],v['total_cells']) for key,v in detail.items()])
    args.out.write_text(json.dumps(out,indent=1,default=encode,allow_nan=False)+'\n')


if __name__=='__main__':main()

