"""Bound direct paths between the 257 sampled directions in opening_geometry.py.
Inputs: optical_ledger.json, openings.json, view_angles.json and product tracks in ../replay/slc_core.py.
The proof is conditional on the reported orbit interpolation and apparent shaft shapes.
"""
from pathlib import Path
import numpy as np
from opening_geometry import load,write,PLAN,CHECK,digest,DIRECTIONS,DATES,SURVEYS,HERE
from argparse import ArgumentParser


def smooth_bound(root,heights,directions):
    # allow all arcs inside every interpolation interval, including changes of polynomial.
    import core,sites
    g=sites.locate.g
    rows=[dict(**r['pick2025']) for r in load(PLAN)['selections']]
    geo,_=sites.locate.surface(heights,rows)
    pos=g.xyz(geo)
    lat,lon=np.deg2rad(geo[:,:2].T)
    up=np.stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],axis=1)
    east=np.stack([-np.sin(lon),np.cos(lon),np.zeros_like(lon)],axis=1)
    axes=np.stack([east,np.cross(up,east),up],1)
    receipts={}
    for date in DATES:
        obs=directions['tracks'][date]
        with sites.scene(root,date,verify=False) as sc:
            ts=np.linspace(0.,sc.T,DIRECTIONS)
            xyz=g.core.orbit(sc,ts)
            track=sc._ecef_spline
            assert ts[0]>=track.x[0] and ts[-1]<=track.x[-1]
            assert abs(sc.T-obs['seconds'])<1e-8
            # Cubic on local time t in [0,h]. |3 a t^2 + 2 b t + c| <= 3|a|h^2 + 2|b|h + |c|.
            a,b,c,_=np.linalg.norm(track.c,axis=2)
            h=np.diff(track.x)
            vmax=np.ceil((3*a*h*h+2*b*h+c).max())+1
            v=np.einsum('ijk,itk->itj',axes,xyz[None,:,:]-pos[:,None,:])
            np.testing.assert_allclose(v[:,:,:2]/v[:,:,2:],obs['slopes'],rtol=0.,atol=5.1e-9)
            receipts[date]=dict(speed_limit_mps=vmax,minimum_sample_up_m=np.floor(v[:,:,2].min())-1,
                                nearest_sample_time_s=sc.T/(2*(DIRECTIONS-1)),portions=len(h))
    return receipts


def run(directions,ledger,tables,receipts):
    assert digest(PLAN)==CHECK and DIRECTIONS==directions['count']
    shapes=load(HERE/'openings.json')['records']
    assert directions['order']==tables['ids']==[r['id'] for r in shapes]
    by_id={r['id']:r for r in ledger}
    depths=np.array([by_id[k]['measured_m'] for k in directions['order']])
    def sizes(date):
        rows=[r['wide'] if date=='wide' else r['dates'][date]['upper'] for r in shapes]
        return np.array([[r['E'],r['N']] for r in rows])
    assert np.all(depths==tables['depth_m'])
    results={}
    for name,t in tables['modes'].items():
        diag=name=='wide_diagonal'
        lower=[]; upper=[]
        for date in DATES:
            receipt=receipts[date]
            allowance=receipt['speed_limit_mps']*receipt['nearest_sample_time_s']
            u=receipt['minimum_sample_up_m']-allowance
            assert u>0 and 0<allowance<1000
            width=sizes('wide' if name.startswith('wide') else SURVEYS[
                0 if name=='earlier' else 1 if name=='later' else int(date[:4]=='2025')])
            x=np.abs(np.array(directions['tracks'][date]['slopes']))
            if diag:
                x=np.linalg.norm(x,axis=2,keepdims=True)
                width=np.linalg.norm(width,axis=1,keepdims=True)
            # s=n/u. Nearby change <= position allowance times (1+|s|) over the smallest possible denominator.
            delta=1.e-8+(1.+x+1.e-8)*allowance/u
            def required(y):
                return (np.max(y/width[:,None,:],axis=-1).min(1))*depths
            # The minimum across the finite sample grid is an upper bound for the continuous minimum.
            lo=required(np.maximum(0.,x-delta))
            hi=required(x+1.e-8)
            np.testing.assert_allclose(required(x),depths/t['per_image'][date]['max_depth_m'],rtol=1.e-7,atol=1.e-9)
            lower.append(lo); upper.append(hi)
        lo=np.stack(lower,axis=1)
        hi=np.stack(upper,axis=1)
        assert np.all(lo<=hi)
        def classify(gain):
            return dict(ruled_out_tracks=int(np.sum(lo>=gain)),allowable_tracks=int(np.sum(hi<gain)),
                       uncertain_tracks=int(np.sum((lo<gain)&(hi>=gain))),
                       possible_shafts_upper=int(np.sum(lo.min(1)<gain)),possible_shafts_lower=int(np.sum(hi.min(1)<gain)),
                       all_dates_upper=int(np.sum(lo.max(1)<gain)),all_dates_lower=int(np.sum(hi.max(1)<gain)))
        assert classify(1)['allowable_tracks']==t['opportunities']
        results[name]=dict(needed_multiplier_lower=lo,needed_multiplier_upper=hi,
            easiest_tracks_median_limits=[np.median(z.min(1)) for z in (lo,hi)],
            classification={str(x):classify(x) for x in (.5,1,1.25,1.5,2,3)})
    return dict(scope='Geometric test of continuous trajectories via enclosing intervals. At least one sampled ray proves mathematical access for a rectangle. The diagonal is a necessary test only. No signal strength, cover, physical floor or motion inferred.',
      definition='Scale both apparent dimensions by this factor or divide depth by the factor. A nonzero crossing must strictly exceed the critical multiplier. A factor of 0.5 tests the center of a rectangular floor.',
      axis='Rows in opening_geometry.json order. Columns in collection date order. Bounds include rounding of directions to 8 decimals.',
      dates=DATES,plan=CHECK,limits=receipts,modes=results)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--root',type=Path)
    p.add_argument('--heights',type=Path)
    p.add_argument('--read',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert bool(a.root)!=bool(a.read)
    directions=load(a.work/'view_angles.json')
    ledger=load(a.work/'optical_ledger.json')
    tables=load(a.work/'opening_geometry.json')
    receipts=load(a.read)['limits'] if a.read else smooth_bound(a.root,a.heights,directions)
    data=run(directions,ledger,tables,receipts)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    write(a.out,data)
    for name,r in data['modes'].items():
        print(name,r['easiest_tracks_median_limits'],r['classification']['1'])

