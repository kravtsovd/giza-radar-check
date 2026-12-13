"""Fixed bridge sections on both sides, two control banks and their paired geometry.
https://github.com/kravtsovd/giza-radar-check/issues/20
"""
from bridge_register import (Path,np,dump,sha,read,argparse,INDEX,load_raw,projection,grid,STATIONS,PAIRS,SINGLES)
from scipy.spatial import cKDTree
from scipy.ndimage import uniform_filter1d

OFFSETS=np.r_[np.arange(-1100,-169,62),np.arange(170,1101,62)]
assert len(OFFSETS)==32
TRACKS={'172131':(5.9,-.004),'202058':(-6.55,-.005),'202233':(-6.4,-.003),
        '202114U05':(-8.85,-.004),'202140U04':(-8.70,-.003)}
SITES=np.arange(8.,121.,1.)
SITES[np.rint(STATIONS).astype(int)-8]=STATIONS
XY=np.stack(np.broadcast_arrays(SITES[:,None],[-2.25,2.25]),axis=-1)
ORDER=np.array([k for k,x in enumerate(SITES) if x in STATIONS])


def field(d,key):
    cfg,z,y=load_raw(d,key)
    half={'172131':4250,'202058':11000,'202233':4000}.get(key[:6],2200)
    x=z.shape[1]//2-half
    w=abs(z[:,x:x+2*half]).astype(np.float64)
    rms=np.sqrt(np.maximum(0,uniform_filter1d(w*w,7,axis=1)))
    return projection(cfg),np.array([y,x]),20*np.log10(np.maximum(1.e-9,np.stack([w,rms],axis=-1)))


def translate(points,m,b):
    return np.einsum('...j,kj->...k',points,m)+b


def relative_map(a,b,delta):
    r=np.array(b['matrix'])[:,:2]@np.linalg.inv(np.array(a['matrix'])[:,:2])
    return r,np.asarray(b['base'])+np.array(b['matrix'])[:,:2]@delta-r@np.array(a['base'])


def draw(az,band,sec=XY):
    return grid(az,sec[...,0],sec[...,1],(0.,band[0]),slope=band[1])


def brightness(a,pts):
    p,origin,img=a
    r,c=(pts-origin).reshape(-1,2).T
    assert r.min()>=32 and r.max()<len(img)-32 and c.min()>=5 and c.max()<img.shape[1]-5
    return img[r,c].reshape(*pts.shape[:-1],2)


def maxima(a,code,step=.1):
    az,origin,f=a
    center=draw(az,TRACKS[code])
    delta=np.arange(-8,9)*step
    dxy=np.stack(np.meshgrid(delta,delta,indexing='ij'),axis=-1).reshape(-1,2)
    dxy=dxy[(abs(dxy[:,0])<=.46)&(np.hypot(dxy[:,0],dxy[:,1])<=.81)]
    move=np.einsum('ij,kj->ki',az['matrix'][:,:2],dxy)
    choices=np.rint(center[...,None,:]+move).astype(int)
    base=brightness(a,choices)[...,0]
    winners=base.argmax(axis=2)
    selected=np.take_along_axis(choices,winners[...,None,None],axis=2)[:,:,0]
    return center,selected


def other(a,b,trans,targets):
    # use full-image center and local RMS in every satellite before any subaperture is opened.
    _,base,raw=a
    def features(points):
        out=brightness(a,points)
        if b is not None:
            q=np.rint(translate(points,*trans)).astype(int)
            out=np.concatenate([out,brightness(b,q)],axis=-1)
        return out
    mask=np.zeros(raw.shape[:2],bool)
    margin=66 if raw.shape[1]>9000 else 54
    mask[margin:-margin,100:-100]=True
    mid=raw.shape[1]//2
    mask[:,mid-475:mid+476]=False
    if mid>4400:
        # The water dominates the short strip. Keep its full sample and the brighter candidates farther out.
        cutoff=np.median(brightness(a,targets)[:,:,0])-5.
        mask[:,:mid-2200]&=raw[:,:mid-2200,0]>=cutoff
        mask[:,mid+2200:]&=raw[:,mid+2200:,0]>=cutoff
    r,c=np.where(mask)
    coords=np.c_[r,c]+base
    target=features(targets.reshape(-1,2))
    z=features(coords)
    tree=cKDTree(z)
    picked=np.zeros((len(target),32,2),int)
    for j in np.argsort(-np.mean(target,axis=1),kind='stable'):
        k=0
        for batch in [512,8192,65536]:
            _,ix=tree.query(target[j],k=batch)
            for l in ix[mask[r[ix],c[ix]]]:
                y,x=r[l],c[l]
                if not mask[y,x]:continue
                picked[j,k]=[y,x]+base
                mask[y-1:y+2,x-4:x+5]=False
                k+=1
                if k==32:break
            if k==32:break
        assert k==32
    diff=features(picked)-target[:,None,:]
    return picked.reshape(*targets.shape[:-1],32,2),np.max(abs(diff),axis=-1)


def gather(d,code):
    pair=code in PAIRS
    key=code+'U07' if pair else code
    a=field(d,key)
    b=None
    trans=None
    out={}
    if pair:
        b=field(d,code+'U08')
        row=read(d/'bridge_crossreg.json')[code]
        shift=np.array(row['center'][0][:2])
        trans=relative_map(a[0],b[0],shift)
        out['shift']=shift
        out['change']=trans
        out['split_shift_difference_m']=np.linalg.norm(np.array(row['left'][0][:2])-np.array(row['right'][0][:2]))
    center,p= maxima(a,code)
    parallel=p[:,:,None,:]+np.c_[0*OFFSETS,OFFSETS][None,None,:,:]
    controls,error=other(a,b,trans,p)
    bank=np.concatenate([p[:,:,None,:],parallel,controls],axis=2)
    out.update(axis=SITES,sections=ORDER,expected=center,bright=p,matched_error_db=np.quantile(error,[.5,.9,.95,.99,1.]),
               matched_within_3=int(np.sum(error<=3.)),matched=error.size,
               distinct=len(np.unique(p.reshape(-1,2),axis=0)),db=np.median(brightness(a,p),axis=0),
               gap=a[0]['projected_gap'],project=a[0],static=TRACKS[code])
    traces={key:bank}
    if pair:
        kb=code+'U08'
        q=translate(bank,*trans)
        sec=np.rint(q).astype(int)
        out.update(paired_nominal=np.rint(translate(center,*trans)).astype(int),paired_db=np.median(brightness(b,sec[:,:,0]),axis=0),
                   residual_px=np.quantile(abs(sec-q),[.5,.95,1.]))
        traces[kb]=sec
    print(code,out['distinct'],np.round(out['matched_error_db'],2),out['matched_within_3'],out['matched'],
          'levels',out['db'][:,0].round(2),np.asarray(out.get('paired_db',[])).round(1).tolist(),flush=True)
    return traces,out


def digest(pts):
    return sha(b''.join(pts[k].astype('<i4').tobytes() for k in sorted(pts)))


def run(d):
    positions={}
    sites={}
    for key in PAIRS+SINGLES:
        p,v=gather(d,key)
        positions.update(p)
        sites[key]=v
    assert set(positions)==set(INDEX)
    np.savez_compressed(d/'bridge_cross_sites.npz',**positions)
    print('digest',digest(positions))
    dump(d/'bridge_cross_sites.json',dict(digest=digest(positions),sites=sites,shifts=OFFSETS,order=sorted(positions)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

