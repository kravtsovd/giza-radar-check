"""How much of a hypothetical vertical, empty, constant-section shaft could be in a direct ray path?
Sources: openings.json, optical_plan.json, optical_ledger.json and ../khafre/protocol.json.
No acoustic or subsurface sensitivity is assumed. Only a geometric calculation through air.
"""
import argparse,json
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
from optical import load,write,PLAN,CHECK,digest

DIRECTIONS=257
DATES=['20240916','20241004','20250602']
SURVEYS=['2024-01-16','2025-04-17']


def read_orbits(root,heights,high=False):
    import core,sites
    g=sites.locate.g
    rows=[dict(**r['pick2025']) for r in load(PLAN)['selections']]
    geo,_=sites.locate.surface(heights,rows)
    pos=g.xyz(geo)
    lat,lon=np.deg2rad(geo[:,:2].T)
    up=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=1)
    east=np.stack([-np.sin(lon),np.cos(lon),np.zeros_like(lon)],axis=1)
    north=np.cross(up,east)
    axes=np.stack([east,north,up],1)
    np.testing.assert_allclose(np.linalg.det(axes),1,atol=1e-12)
    out={}
    for date in DATES:
        with sites.scene(root,date,verify=high) as sc:
            # use the whole collection as a generous interval for look direction.
            ts=np.linspace(0.,sc.T,DIRECTIONS)
            obs=g.core.orbit(sc,ts)
            v=np.einsum('ijk,itk->itj',axes,obs[None,:,:]-pos[:,None,:])
            assert np.min(v[:,:,2])>0
            slopes=v[:,:,:2]/v[:,:,2:]
            nominal=g.orbit(sc,geo)['incidence']
            midpoint=np.rad2deg(np.arctan(np.linalg.norm(slopes[:,DIRECTIONS//2],axis=1)))
            assert np.max(abs(nominal-midpoint))<1.e-5
            out[date]=dict(seconds=sc.T,nominal_midpoint_deg=nominal,slopes=np.round(slopes,8))
    return dict(derived='Dimensionless east/up and north/up per aperture, in input order at equal time intervals from collection start to end. Ellipsoid normal at the 2025 pick.',order=[r['id'] for r in load(PLAN)['selections']],count=DIRECTIONS,tracks=out)


def analyze(directions,ledger):
    selected=load(PLAN)['selections']
    shapes=load(HERE/'openings.json')['records']
    assert digest(PLAN)==CHECK and directions['order']==[r['id'] for r in shapes]==[r['id'] for r in selected]
    sizes=lambda d:[d['E'],d['N']]
    def shape(tag):
        return np.array([sizes(r['wide'] if tag=='wide' else r['dates'][tag]['upper']) for r in shapes])
    by_id={r['id']:r for r in ledger}
    depths=np.array([by_id[k]['measured_m'] for k in directions['order']])
    reliable=np.array([any(not s['assumed_sides'] for s in r['dates'].values()) for r in shapes])
    assert len(depths)==25 and reliable.sum()==15
    angle={}
    for d,v in directions['tracks'].items():
        s=np.array(v['slopes'])
        incidence=np.rad2deg(np.arctan(np.linalg.norm(s,axis=2)))
        bearing=np.rad2deg(np.arctan2(s[...,0],s[...,1]))%360.
        limits=lambda x:[x.min(),np.median(x[:,DIRECTIONS//2]),x.max()]
        angle[d]=dict(angle_from_vertical_deg=limits(incidence),satellite_bearing_deg=limits(bearing))
    tests={}
    for mode in ['earlier','later','date_pair','wide','wide_diagonal']:
        fits=[]
        views={}
        for date in DATES:
            s=np.abs(np.array(directions['tracks'][date]['slopes']))
            order=0 if mode=='earlier' else 1 if mode=='later' else int(date.startswith('2025'))
            widths=shape('wide' if mode.startswith('wide') else SURVEYS[order])
            c=np.divide(widths[:,None,:],s,out=np.full_like(s,np.inf),where=s>0)
            lim=c.min(axis=2)
            if mode=='wide_diagonal':
                lim=np.linalg.norm(widths,axis=1)[:,None]/np.linalg.norm(s,axis=2)
            assert np.isfinite(lim).all()
            overlap=np.maximum(0.,1.-depths[:,None,None]*s/widths[:,None,:]).prod(-1)
            # This is a necessary geometric upper allowance, not a detection probability.
            if mode!='wide_diagonal':
                assert np.array_equal(lim>depths[:,None],overlap>0.)
            else:overlap=None
            maximum=lim.max(1)
            mid=lim[:,DIRECTIONS//2]
            any_ray=maximum>depths
            fits.append(any_ray)
            views[date]=dict(max_depth_m_min_med_max=np.percentile(maximum,[0,50,100]),max_depth_m=maximum,
                         depth_to_axis_m=maximum*.5 if overlap is not None else None,
                         midpoint_depth_m=mid,any_ray=int(any_ray.sum()),mid_ray=int((mid>depths).sum()),
                         clear_rim_ray=int((any_ray&reliable).sum()),all_times_ray=int(np.sum(lim.min(1)>depths)),
                         center_of_floor_ray=int(np.sum(maximum*.5>depths)) if overlap is not None else None,
                         best_fraction=overlap.max(1) if overlap is not None else None,
                         max_step_m=np.max(abs(np.diff(lim,axis=1))))
        counts=np.sum(fits,axis=0)
        tests[mode]=dict(per_image=views,images_per_opening=np.bincount(counts,minlength=4),
                  any_date=int(np.sum(counts>0)),every_date=int(np.sum(counts==3)),
                  any_clear=int(np.sum((counts>0)&reliable)),minimum_count=int(np.sum(counts>=2)),
                  opportunities=int(counts.sum()))
    return dict(plan=CHECK,ids=directions['order'],depth_m=depths,edges_in_one_date=reliable,angles=angle,modes=tests,
        condition='Straight line through a vertical constant-section rectangle to any point on the floor through air. Includes part of the rim not shadowed by the top edge in this model. No cover, fill or collar height. Width = apparent upper opening in both directions. An invisible upper continuation or narrowing makes the limits optimistic. Unknown lower expansions, inclined shafts, multiple scattering, refraction and surface motion are outside this calculation.',
        formula='At vertical separation d, a ray travels d times (east/up,north/up) across the shaft. For any direct path the absolute components must be smaller than the two widths. The diagonal test instead requires that horizontal displacement be smaller than the enlarged rectangle diagonal. This is intentionally generous and ignores orientation.',
        scope='Uniform sampling time grid on the product trajectory. The intervals are more generous than individual analysis windows. Counts denote potential geometric access at sampled epochs, not observations of a bottom. This does not constrain a proposed indirect surface-vibration mechanism.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ledger',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--root',type=Path)
    p.add_argument('--heights',type=Path)
    p.add_argument('--read',type=Path)
    p.add_argument('--full-hash',action='store_true')
    a=p.parse_args()
    assert bool(a.root)!=bool(a.read)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:o=load(a.read)
    else:
        o=read_orbits(a.root,a.heights,a.full_hash)
        write(a.out/'view_angles.json',o)
    v=analyze(o,load(a.ledger))
    write(a.out/'opening_geometry.json',v)
    for k,m in v['modes'].items():
        print(k,m['images_per_opening'].tolist(),[w['any_ray'] for w in m['per_image'].values()],m['opportunities'])

