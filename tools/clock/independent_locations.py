"""Four frozen Piramidi reference points, six in-base drawing positions and two independent survey comparisons.
Sources and decision rules in independent_plan.json, independent_survey_plan.json and ../khafre/protocol.json.
"""
from pathlib import Path
import json
import numpy as np
from independent_image import CFG,HERE,theory,PYRAMID,GEOM,PIN,sha,grid,rc

ALT='070496e1a19976b1bd0321dd4eebb6607457babc9bbfcf4249e9eb91ffa0b812'
file=HERE/'independent_survey_plan.json'
assert sha(file.read_bytes())==ALT
SUP=json.loads(file.read_bytes())
assert SUP['primary_sha256']==PIN
basefile=HERE.parent/'khafre/protocol.json'
assert sha(basefile.read_bytes())==SUP['survey_source_sha256']
BASIS=json.loads(basefile.read_bytes())['coordinates']
NAMES=('port','interior','survey','drawing')
SITE_COUNT=15
TARGET=7


def mapped(en,h,g):
    # use the earlier survey origin, not the monument center inferred from image edges.
    pts=np.array(BASIS['gpmp_nw_ne_se_sw'])-BASIS['origin_gpmp']
    u,v=(en/GEOM[2]+.5).T
    weights=np.stack([(1-u)*v,u*v,u*(1-v),(1-u)*(1-v)],axis=1)
    east,north=np.einsum('ij,jk->ik',weights,pts).T
    ll=BASIS['origin_lat_lon']
    lat,lon=np.radians(ll)
    n0=theory.A/np.sqrt(1-theory.E2*np.sin(lat)**2)
    m0=n0*(1-theory.E2)/(1-theory.E2*np.sin(lat)**2)
    dl=north/m0
    dl2=east/(n0*np.cos(lat))
    dphi=dl-.5*np.sin(lat)*np.cos(lat)*n0/m0*dl2**2-1.5*theory.E2*np.sin(lat)*np.cos(lat)*dl**2/(1-theory.E2*np.sin(lat)**2)
    dlon=dl2+dl*dl2*m0/n0*np.tan(lat)
    return theory.earth([ll[0]+np.degrees(dphi),ll[1]+np.degrees(dlon)],BASIS['base_height_hae_m']+h).T-g['ref']


def physical_rc(P,g,gr):
    mid=len(g['p'])//2
    w=16
    sensor=np.stack((g['p'],g['q']),axis=1)[[mid-w,mid,mid+w]]
    # Match total path and its time derivative with a symmetric finite difference across 32 pulses.
    def path(v,gradient=False):
        ray=v[:,None,None,:]-sensor[None,:,:,:]
        norm=np.linalg.norm(ray,axis=-1)
        length=norm.sum(axis=-1)
        val=np.stack((length[:,1],length[:,2]-length[:,0]),axis=1)
        if not gradient:return val
        derivative=(ray/norm[:,:,:,None]).sum(axis=2)
        deriv=np.stack((derivative[:,1],derivative[:,2]-derivative[:,0]),axis=1)
        return val,np.einsum('nki,ji->nkj',deriv,np.stack([g['az'],gr['u']]))
    y=path(P)
    u=np.zeros((len(P),2))
    for _ in range(6):
        m=u[:,:1]*g['az']+u[:,1:]*gr['u']
        x,jac=path(m,True)
        update=np.linalg.solve(jac,(y-x)[:,:,None])[:,:,0]
        u+=update
    assert np.max(abs(update))<1e-4
    return (u-[gr['cy'],gr['cx']])/[g['da']/4,g['dr']]+[gr['rows']//2,gr['cols']//2]


def positions(g,by_path=False):
    s=theory.site(g,PYRAMID)
    b=theory.bank(g,s)
    gr=grid(g,s)
    nn=s['n']
    axis=s['en'][:nn,0]
    drawings=[['rim'+str(i+1),x*GEOM[2],y*GEOM[2],None] for i,(x,y) in enumerate(CFG['rims_E_N_base_fraction']) if max(abs(x),abs(y))<=.5]
    assert len(drawings)==6
    sources=[CFG['known'],SUP['known'],SUP['known'],drawings]
    rows=[]
    for group,src in zip(NAMES,sources):
        for id,e,n,z in src:
            for shift in CFG['displaced']:
                i=int(np.argmin(abs(axis-n)))
                j=int(np.argmin(abs(axis-(e+shift))))
                assert j-TARGET>=0 and j+TARGET<nn
                rows.append(dict(group=group,id=id,shift=shift,ij=[i,j],en=[axis[j],axis[i]],target_m=z,
                                 height=float(s['top'][i*nn+j]),surface_index=int(i*nn+j)))
    # Only the central fifteen east-west positions are needed to test a run of length eight through the center.
    ix=np.array([r['surface_index'] for r in rows])[:,None]+np.arange(-TARGET,TARGET+1)
    ii=ix.ravel()
    truth=np.repeat([r['group']=='survey' for r in rows],SITE_COUNT)
    pos=s['pos'][ii].copy()
    px=rc(g,s,gr,s['en'][ii],s['top'][ii])
    before=px.copy()
    pos[truth]=mapped(s['en'][ii[truth]],s['top'][ii[truth]],g)
    px[truth]=physical_rc(pos[truth],g,gr)
    if by_path:
        # https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7681881313
        # Same points and rates. Only the projection onto the existing image grid changes.
        px[~truth]=physical_rc(pos[~truth],g,gr)
    for k,r in enumerate(rows):
        z=SITE_COUNT*k+TARGET
        r['shift_from_port_m']=((px[z]-before[z])*[g['da']/4,g['dr']]).tolist()
    half=GEOM[2]/2
    ctrl=np.column_stack([np.tile(np.linspace(-half,half,10),2),np.repeat([half+20,-half-20],10)])
    refs=rc(g,s,gr,ctrl,np.zeros(20))
    if by_path:
        pts=s['center']+ctrl[:,:1]*s['east']+ctrl[:,1:]*s['north']
        refs=physical_rc(pts,g,gr)
    alt_refs=physical_rc(mapped(ctrl,np.zeros(20),g),g,gr)
    first=np.floor(np.vstack((px,refs,alt_refs))+.5).astype(int)
    bad=np.flatnonzero(np.any(first+64>[gr['rows'],gr['cols']],axis=1))
    assert bad.tolist()==([len(first)-1] if g['fc']<9.62e9 else [])
    assert np.all(first.min(axis=0)>=64) and np.all(first.max(axis=0)+64<=[len(gr['y']),gr['cols']])
    unique,index=np.unique(first,axis=0,return_inverse=True)
    rate=np.stack([theory.geometry(g,p,b)['rate'] for p in pos])
    assert rate.shape==(len(ii),b['K'])
    center=mapped(np.array([[0.,0.]]),np.zeros(1),g)[0]
    delta=center-s['center']
    physical=physical_rc(center[None],g,gr)[0]
    earlier=rc(g,s,gr,np.array([[0.,0.]]),np.zeros(1))[0]
    meta=dict(rows=gr['rows'],cols=gr['cols'],unique=len(unique),column_count=nn,
              pairs=b['K'],window=b['W'],mask=b['mask'],separation=b['sep'],steps=b['step'],
              spacing_range_az_m=[g['dr'],g['da']/4],base_delta_enu_m=[delta@s['east'],delta@s['north'],delta@g['up']],
              base_delta_plane_az_range_m=((physical-earlier)*[g['da']/4,g['dr']]).tolist(),
              base_plane_port_rc=earlier.tolist(),base_plane_survey_rc=physical.tolist(),
              north_south_flanks=refs.tolist(),survey_flanks=alt_refs.tolist(),bounds=[first.min(0).tolist(),first.max(0).tolist()])
    if by_path:
        meta['projection_only']='https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7681881313'
        meta['base_plane_alternate_rc']=physical_rc(s['center'][None],g,gr)[0].tolist()
    return dict(rows=rows,meta=meta,unique=unique,index=index.reshape(-1),g=g,s=s,b=b,rate=rate.reshape(len(rows),SITE_COUNT,-1),
                position=pos.reshape(len(rows),SITE_COUNT,3),top=s['top'][ix],pixels=first[:-40].reshape(len(rows),SITE_COUNT,2))


def locations_json(d):
    return {k:d[k] for k in ['rows','meta']} | dict(positions=d['pixels'].tolist())
