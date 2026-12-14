"""Track the layout actually drawn on the Malta slides. Plan and sources in printed_plan.json.
Use the same raw SLC files, layout controls and Doppler pairs as protocol.json.
Keep image transforms and offset time series local. Share the geometry, diagnostics and scores.
"""
import argparse
import hashlib
import time
from pathlib import Path
import json
import geometry as g
from geometry import np, write, HERE, tangent, check, BASE, CORNERS, Q, DATES, GAPS
import extract as tracking
import sweep

PLAN=HERE/'printed_plan.json'
LOCK='d5c0cd39e4fc01cc0f0051e41449eb5688f7d5d7cf66bbf6b4177a42016e994f'
check(PLAN,LOCK)
CONFIG=json.loads(PLAN.read_bytes())
for file,h in CONFIG['input_hashes'].items():
    check(HERE/file,h)
VIEWS=json.loads((HERE/'../plates/khafre_views.json').read_bytes())['drawing']
TEXTURE=json.loads((HERE/'../plates/khafre_texture.json').read_bytes())
CONTACT=VIEWS['contacts']
MAPPING=('wire','lift','optical')
SURFACE=('outer','base')
SHAPE=(3,2,33,8)
OLD=40

def digest():
    h=hashlib.sha256((tracking.digest()+LOCK).encode())
    h.update(Path(__file__).read_bytes())
    h.update((HERE/'../plates/khafre_texture.json').read_bytes())
    return h.hexdigest()


def weights(uv):
    u,v=np.moveaxis(uv,-1,0)
    return np.stack(((1-u)*(1-v),u*(1-v),u*v,(1-u)*v),axis=-1)


def en_at(uv):
    return weights(uv)@CORNERS


def invert(points):
    uv=np.full(points.shape,.5)
    for _ in range(6):
        jac=np.stack([(en_at(uv+e)-en_at(uv)) for e in np.eye(2)],axis=-1)
        uv+=np.linalg.solve(jac,(points-en_at(uv))[...,None])[...,0]
    np.testing.assert_allclose(en_at(uv),points,atol=1e-10,rtol=0.)
    return uv


def primary_layouts():
    # drawing axes point east and north, survey fractions east and south.
    xy=np.array(CONTACT['rim']['contacts'])+np.array(VIEWS['primary']['origin_en'])
    ll=xy/np.array(TEXTURE['metres_per_degree_lon_lat'])+np.array(TEXTURE['origin_lon_lat'])
    geo=np.c_[ll[:,::-1],np.zeros(8)]
    en=(g.xyz(geo)-g.xyz(g.ORIGIN))@np.stack([g.EAST,g.NORTH],axis=1)
    uv=np.stack([.5+np.array(CONTACT[v]['wire_uv'])*[1.,-1.] for v in ('rim','center')]+[invert(en)])
    lon_lat=tangent(en,0.)[:,[1,0]]
    np.testing.assert_allclose(lon_lat,ll,atol=1e-9,rtol=0)
    return uv


def displace(uv):
    centered=2*uv-1
    radius=abs(centered).max(-1)
    normal=abs(centered).argmax(-1)
    parallel=1-normal
    i=np.arange(len(uv))
    face=normal*2+(centered[i,normal]>0)
    tangential=centered[i,parallel]/radius
    count=Q['layout_count']
    assert count==32 and np.all(radius>0)
    delta=np.random.default_rng(Q['seed']).uniform(0,2,size=(count,4))[:,face]
    xy=np.tile(centered,(count+1,1,1))
    xy[1:,i,parallel]=radius*((tangential+delta+1)%2-1)
    np.testing.assert_allclose(abs(xy).max(-1),np.broadcast_to(radius,xy.shape[:-1]),atol=1.e-12)
    np.testing.assert_allclose(xy[:,i,normal],np.broadcast_to(centered[i,normal],xy.shape[:-1]))
    return .5*(1+xy),g.P['model_height_m']*np.maximum(0.,1.-radius),face


def locations():
    uv=primary_layouts()
    places,roof,faces=map(np.stack,zip(*(displace(r) for r in uv)))
    en=en_at(places)
    _,old_rise,refs=g.controls()
    prior=g.sites()
    np.testing.assert_allclose(tangent(refs,BASE),prior[-32:],atol=1e-12)
    h=np.zeros(SHAPE)
    h[:,0]=roof[:,None,:]
    target=np.broadcast_to(en[:,None],SHAPE+(2,)).reshape(-1,2)
    geodetic=tangent(target,BASE+h.reshape(-1))
    loc=np.vstack((prior[-32:],prior[:8],geodetic))
    return loc,h,dict(fraction_from_northwest_east_south=uv,points_m=en[:,0],offset_from_base_center_m=en[:,0]-CORNERS.mean(0),
         height_above_base_m=roof,face=faces,
         plan_horiz_m=np.sqrt(np.sum(np.square(en[:,0]-en[:,0].mean(axis=1,keepdims=True)),axis=-1)),
         outside_count=(np.max(abs(uv-.5),axis=-1)>.5).sum(axis=1),
         old_heights_m=old_rise,site_lat_lon=geodetic.reshape(SHAPE+(3,))[:,0,0,:,:2])


def geometry(sc):
    loc,h,read=locations()
    pix=g.pixels(sc,loc)
    pts=np.rint(pix).astype(int)
    old=g.geometry(sc)
    np.testing.assert_array_equal(pts[:32],old['pts'][-32:])
    np.testing.assert_array_equal(pts[32:OLD],old['pts'][:8])
    assert np.all(pts>=64) and np.all(pts<=np.array(old['limits'])-64)
    n=pts[OLD:].reshape(SHAPE+(2,))
    prior=old['pts'][:8]
    read.update(reference_pixels=pts[:32],prior_pixels=prior,proposed_pixels=n[:,:,0],
                distinct_positions=[[len(np.unique(rr.reshape(-1,2),axis=0)) for rr in r] for r in n],
                # Same-index coincidences matter because ranks use a separate matched control set for each shaft.
                repeated_control_by_mark=(n[:,:,0:1]==n[:,:,1:]).all(axis=-1).sum(axis=2))
    return dict(**g.orbit(sc,loc),pts=pts,locations=loc,extra=h,read=read)


def save(dest,**kw):
    f=dest.with_suffix('.pending.npz')
    np.savez_compressed(f,**kw)
    f.replace(dest)


def order_points(pts):
    u,first,rev=np.unique(pts,axis=0,return_index=True,return_inverse=True)
    order=np.argsort(first)
    used=u[order]
    inv=np.argsort(order)[rev.ravel()]
    np.testing.assert_array_equal(used[inv],pts)
    return used,inv

def compare_old(previous,date,gap,pts,y):
    label=sweep.name(date,gap,tracking.BINS)
    with np.load(previous/(label+'_s2.npz'),allow_pickle=False) as x:
        assert str(x['protocol'])==g.LOCK and str(x['key'])==tracking.digest()
        i=x['inv'][np.argsort(x['wanted'])]
        j=np.r_[i[-32:],i[:8]]
        np.testing.assert_array_equal(x['pts'][j],pts)
        reference=x['raw'][j]
    return dict(ref_and_april_marks=len(j),max_offset_error_px=np.max(np.abs(y[:,:,:2]-reference[:,:,:2])),
                max_diff_per_column=np.max(np.abs(y-reference),axis=(0,1)))


def run(root,work,previous,date,gap):
    key=digest()
    shelf=work/date
    shelf.mkdir(parents=True,exist_ok=True)
    label=sweep.name(date,gap,tracking.BINS)
    dest=work/(label+'.npz')
    start=time.monotonic()
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            assert str(f['key'])==key
        print('Cached',label,flush=True)
        return
    with g.scene(root,date) as sc:
        info=geometry(sc)
        pts=info['pts']
        used,inv=order_points(pts)
        assert len(used)>=OLD
        spec,F,err=tracking.transforms(shelf,sc,info,gap,key)
        print('Input',label,len(used),err,flush=True)
        spec['pts']=used
        raw=np.zeros((len(used),g.N,5),float)
        qa=[]
        for i in range(0,len(used),32):
            sl=slice(i,min(i+32,len(used)))
            dst=shelf/f'{label}_part_{i:04d}.npz'
            if not dst.exists():
                data,q=sweep.trace(spec,F,gap,tracking.BINS,subset=sl)
                q.pop('mean_coherence')
                q.pop('cluster_mean_coherence')
                save(dst,key=key,pts=used[sl],data=data,qa=json.dumps(q))
            with np.load(dst,allow_pickle=False) as x:
                assert str(x['key'])==key and np.array_equal(x['pts'],used[sl])
                raw[sl]=x['data']
                qa.append(json.loads(str(x['qa'])))
            if i==32 and previous:
                print('Control',compare_old(previous,date,gap,pts[:OLD],raw[inv[:OLD]]),flush=True)
            print(label,sl.stop,len(used),round(time.monotonic()-start,1),flush=True)
        assert np.isfinite(raw).all()
        checks={k:sum(a[k] for a in qa) for k in ('grid_checks','grid_disagreements')}
        checks.update({k:max(a[k] for a in qa) for k in ('grid_max_error_px','max_direct_look_error')})
        checks.update(plan=LOCK,key=key,source_hashes_verified=True,direct_dft_relative_error=err,
                      unique=len(used),requests=len(pts),coherence_range=np.percentile(raw[:,:,2],[0,50,100]),
                      date=date,gap_hz=gap,dt=info['dt'],spacing=info['spacing'],read=info['read'])
        if previous:
            checks['repeat']=compare_old(previous,date,gap,pts[:OLD],raw[inv[:OLD]])
        write(dest.with_suffix('.json'),checks)
        save(dest,key=key,plan=LOCK,pts=used,inv=inv,raw=raw,scale=info['scale_per_m'],extra=info['extra'],
             dt=info['dt'],gap=gap,spacing=info['spacing'])
        print('Complete',label,len(used),checks.get('repeat'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--previous',type=Path)
    ap.add_argument('--gaps',type=float,choices=GAPS,nargs='+',default=GAPS)
    ap.add_argument('--dates',choices=DATES,nargs='+',default=DATES)
    a=ap.parse_args()
    for gap in a.gaps:
        for date in a.dates:
            run(a.root,a.work,a.previous,date,gap)

