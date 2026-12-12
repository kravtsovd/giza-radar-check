"""Paired-slice test using the original X33 image values in the public viewer.

Source URLs, selection history, dimensions and diagnostic choices in
swap_plan.json. Run with the downloaded HTML as an argument. Only its
embedded JSON and two raster images are decoded. Its code is never run.
"""
from pathlib import Path
import argparse
import base64
import hashlib
import io
import json
import itertools
import numpy as np
from matplotlib import colormaps
from PIL import Image

HERE=Path(__file__).resolve().parent
sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
LOCK,FILE=(HERE/'swap_plan.sha256').read_text().split()
assert sha(HERE/FILE)==LOCK
SRC=json.loads((HERE/FILE).read_text())
URL=SRC['sources']
BOXES=SRC['boxes_inches']
ROOMS=list(BOXES)
FLOORS=[21.5,43.]
LIMIT=np.array([[0.,72.],[.075,99.975]])
OFFSETS=np.array([(0,0)]+[(x,y) for x,y in itertools.product(range(-16,17,2),repeat=2) if x or y],int)
COLLAR=1.5
PAD=np.array([-1,1])*COLLAR
NAMES=['mean','occupied','luma','upper_decile','maximum','rim','rim_minus_room','contrast_abs']


def read(path):
    assert sha(path)==URL['sha256']
    text=path.read_text(encoding='utf-8')
    data=json.JSONDecoder().raw_decode(text.split('const DATA=',1)[1])[0]
    assert data['settings']==dict(W=1300,P=2,K=3360,b_over_a=.1,color_max=.05)
    assert len(data['curtains'])==2
    return data


def texture(c):
    """Decode a bijection on the observed non-black 8-bit colors."""
    raw=base64.b64decode(c['texture'].split(',')[1],validate=True)
    im=np.asarray(Image.open(io.BytesIO(raw)).convert('RGBA'))
    assert im.shape==(1999,73,4) and (im[:,:,3]==255).all()
    rgb=im[:,:,:3]
    lut=np.floor(colormaps['magma'](np.arange(256))[:,:3]*255).astype('uint8')
    keys=np.array([65536,256,1],dtype='int32')
    colors,inverse,counts=np.unique(rgb@keys,return_inverse=True,return_counts=True)
    lutkeys=lut@keys
    bins=[]
    for color in colors:
        if color==0:
            bins.append(-1)
        else:
            ii=np.flatnonzero(lutkeys==color)
            assert ii.size==1
            bins.append(int(ii[0]))
    indices=np.array(bins)[inverse.ravel()].reshape(rgb.shape[:2])
    on=indices>=0
    assert (lut[indices[on]]==rgb[on]).all()
    bins=np.where(on,indices+.5,0.)
    luma=np.einsum('ijk,k->ij',rgb/255.,[.2126,.7152,.0722])
    receipt=dict(image_hash=hashlib.sha256(raw).hexdigest(),pixels=int(on.size),
                 painted=int(on.sum()),missing=int((~on).sum()),unique_nonzero_colors=int(len(colors)-1),
                 peak_bin=int(indices.max()),parsed_nonblack=float(((bins>0)==(rgb.max(axis=-1)>0)).mean()))
    return np.stack([bins,on.astype(float),luma]),receipt


def axes(c,scale=1.,delta=0.):
    pts=np.array(c['xyz'])
    normal=np.array(c['normal'])
    assert pts.shape==(73,3)
    np.testing.assert_allclose(pts,np.linspace(pts[0],pts[-1],73),rtol=0,atol=1.e-9)
    np.testing.assert_allclose(np.dot(normal,pts[-1]-pts[0]),0.,atol=1.e-9)
    np.testing.assert_allclose(np.linalg.norm(normal),1.,atol=1.e-11)
    o=pts[0,::2]
    v=normal[::2]
    b=np.deg2rad(delta)
    r=np.array([[np.cos(b),-np.sin(b)],[np.sin(b),np.cos(b)]])
    m=np.stack([(pts[-1,::2]-o)/72.,scale*r@v],axis=1)
    return o,m


def corners(rect):
    return np.array(list(itertools.product(*rect)))


def box(i,band=False):
    room=BOXES[ROOMS[i]]
    bounds=np.array([room['east'],room['up']])*.0254
    if band:bounds[1]=FLOORS[i]+np.array([-1.,1.])
    return bounds


def project(o,m,rect):
    return np.linalg.solve(m,(corners(rect)-o).T).T


def fits(p):
    return (p>=LIMIT[:,0]-1.e-9).all() and (p<=LIMIT[:,1]+1.e-9).all()


def inside(z,q):
    return ((z[...,0]>=q[0,0])&(z[...,0]<=q[0,1])&
            (z[...,1]>=q[1,0])&(z[...,1]<=q[1,1]))


def metrics(inside_data,outer_ring):
    raw,occupied,brightness=inside_data
    u=raw.mean()
    v=outer_ring.mean() if len(outer_ring) else np.nan
    return np.array([u,occupied.mean(),brightness.mean(),np.quantile(raw,.9),raw.max(),v,v-u,abs(v-u)])


def plane(c,values,rectangle,offsets=OFFSETS,scale=1.,delta=0.):
    o,m=axes(c,scale,delta)
    res=np.full((len(offsets),len(NAMES)),np.nan)
    samples=np.zeros((len(offsets),2),int)
    for j,shift in enumerate(offsets):
        inner=rectangle+shift[:,None]
        outer=inner+PAD
        p=project(o,m,outer)
        if not fits(p):continue
        lo,hi=p.min(0),p.max(0)
        x0,x1=max(0,int(lo[0])-1),min(73,int(hi[0])+2)
        y0,y1=max(0,int((lo[1]-.075)/.05)-1),min(1999,int((hi[1]-.075)/.05)+2)
        xy=np.stack(np.meshgrid(np.arange(x0,x1),.075+.05*np.arange(y0,y1)),axis=-1)
        z=np.einsum('kj,abj->abk',m,xy)+o
        a=inside(z,inner)
        b=inside(z,outer)&~a
        if not a.any() or not b.any():continue
        sample=values[:,y0:y1,x0:x1]
        res[j]=metrics(sample[:,a],sample[0,b])
        samples[j]=[a.sum(),b.sum()]
        if not j:
            back=np.linalg.solve(m,(z[a]-o).T).T
            np.testing.assert_allclose(back,xy[a],rtol=0,atol=1.e-10)
    return res,samples


def clip(poly,axis,limit,orient):
    points=[]
    for prev,cur in zip(poly[-1:]+poly[:-1],poly):
        a=(prev[axis]-limit)*orient
        b=(cur[axis]-limit)*orient
        if (a>=0)!=(b>=0):
            points.append(prev+(cur-prev)*(a/(a-b)))
        if b>=0:points.append(cur)
    return points


def area(poly):
    if len(poly)<3:return 0.
    a=np.array(poly)-poly[0]
    return abs(a[:,0]@np.roll(a[:,1],1)-a[:,1]@np.roll(a[:,0],1))*.5


def weighted(c,image,rect):
    # integrate cells in the same plane as the projected metrical outline.
    o,m=axes(c)
    domain=project(o,m,rect)
    assert fits(domain)
    rectangle=list(domain[[0,1,3,2]])
    vals,areas=[],[]
    for i in range(int(domain[:,0].min()-.5),int(domain[:,0].max()+.5)+2):
        col=clip(clip(rectangle,0,i-.5,1),0,i+.5,-1)
        if not col:continue
        d=np.asarray(col)[:,1]
        for j in range(max(0,int((d.min()-.1)/.05)),min(1999,int((d.max()-.05)/.05)+2)):
            pixel=clip(clip(col,1,.05+.05*j,1),1,.10+.05*j,-1)
            a=area(pixel)*abs(np.linalg.det(m))
            if a>0:
                vals.append(image[j,i])
                areas.append(a)
    theoretical=np.prod(np.ptp(rect,axis=1))
    assert abs(sum(areas)-theoretical)<1.e-7
    return dict(value=float(np.average(vals,weights=areas)),area=float(sum(areas)),
                known_area_m2=float(theoretical),n=int(len(vals)))
def rank(a):
    if not np.isfinite(a[0]):return None
    ctr=a[1:][np.isfinite(a[1:])]
    if not len(ctr):return dict(value=float(a[0]),controls=0)
    n=int((ctr>=a[0]).sum())
    return dict(value=float(a[0]),controls=int(len(ctr)),at_least=n,better=int((ctr>a[0]).sum()),
                median_control=float(np.median(ctr)),q95_control=float(np.quantile(ctr,.95)),
                passes=bool(a[0]>0 and 20*n<=len(ctr)))


def diagnostic(q):
    # Order is fixed. RoI 0 is Queen at the center. RoI 1 is King 11 m south.
    d=q[0,0]-q[0,1]
    e=q[1,1]-q[1,0]
    return dict(targets=q[:,:,0].tolist() if np.isfinite(q[:,:,0]).all() else None,
                brighter=rank(np.minimum(d,e)),darker=rank(np.minimum(-d,-e)),
                unsigned=rank(np.minimum(abs(d),abs(e))),signed_mean=rank(.5*(d+e)),
                queen=rank(d),king=rank(e),queen_dark=rank(-d),king_dark=rank(-e))


def sample(cs,values,band=False,scale=1.,delta=0.,offsets=OFFSETS):
    rows=[];counts=[]
    for i in range(2):
        v=[];sizes=[]
        for c,t in zip(cs,values):
            a,b=plane(c,t,box(i,band),offsets,scale,delta)
            v.append(a)
            sizes.append(b[0])
        rows.append(v);counts.append(sizes)
    return np.array(rows),np.array(counts)


def run(path):
    all_data=read(path)
    cs=all_data['curtains']
    images,proof=zip(*(texture(c) for c in cs))
    survey=[]
    for i,c in enumerate(cs):
        assert c['id']==BOXES[ROOMS[i]]['plane']
        o,m=axes(c)
        zone=box(i)
        mid=zone.mean(1)
        limits=project(o,m,zone)
        n0=np.array(BOXES[ROOMS[i]]['north'])*.0254
        nominal=c['xyz'][0][1]
        np.testing.assert_allclose([nominal]*73,np.array(c['xyz'])[:,1],atol=1.e-10)
        assert n0.min()<=nominal<=n0.max()
        assert not n0.min()<=cs[1-i]['xyz'][0][1]<=n0.max()
        survey.append(dict(room=ROOMS[i],expected_plane=c['id'],east_height_m=zone.tolist(),north_m=n0.tolist(),
                           viewer_north_m=nominal,north_offset_m=nominal-float(n0.mean()),
                           center_P_depth=np.linalg.solve(m,mid-o).tolist(),
                           corners_P_depth=limits.tolist(),color_receipt=proof[i]))
    results={}
    for band in (False,True):
        matrix,n=sample(cs,images,band)
        report={name:diagnostic(matrix[...,idx]) for idx,name in enumerate(NAMES)}
        target=report['mean']
        assert target['targets'] is not None
        area_values=[[weighted(c,t[0],box(i,band)) for c,t in zip(cs,images)] for i in range(2)]
        valid=np.isfinite(matrix[:,:,:,0]).all(axis=(0,1))
        assert target['brighter']['controls']==valid.sum()-1
        samples=[]
        for j in np.flatnonzero(valid):
            samples.append(dict(translation_m=OFFSETS[j].tolist(),mean=matrix[:,:,j,0].tolist()))
        print('floor' if band else 'chamber',np.round(target['targets'],4).tolist(),
              [(k,target[k]['at_least'],target[k]['controls']) for k in ['brighter','darker','unsigned']])
        results['floor' if band else 'chamber']=dict(metrics=report,samples=n.tolist(),
            area_check=area_values,paired_offsets=samples)
    variations=[]
    for scale,delta in itertools.product([.8,.9,.95,1.,1.05,1.1,1.2],[-3.,0.,3.]):
        q,n=sample(cs,images,scale=scale,delta=delta,offsets=OFFSETS[:1])
        if np.isfinite(q).all():
            v=q[:,:,0,0]
            delta_score=np.array([v[0,0]-v[0,1],v[1,1]-v[1,0]])
            s={'means':v.tolist(),'paired':delta_score.tolist(),
               'both_brighter':bool(delta_score.min()>0.),'both_darker':bool(delta_score.max()<0.)}
            if scale==1. and delta==0.:
                assert s['means']==results['chamber']['metrics']['mean']['targets']
        else:s=None
        variations.append(dict(scale=scale,dip_change_deg=delta,complete_pair=s))
    return dict(source=LOCK,code=sha(Path(__file__)),decoded=survey,rows='Queen then King',
                columns='Center, Minus11',units='Display bins. For a nominal scale multiply by 0.05 / 256. Missing cells count as zero.',
                readings=results,sensitivity=variations)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('viewer',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'swap_results.json')
    args=parser.parse_args()
    result=run(args.viewer)
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')

