"""Convert an anonymous list of coordinates to radar addresses.

This step never opens an answer file. See protocol.json for sources and
../khafre/protocol.json for the public SLC inputs. Heights follow the 30 m
surface model plus the geoid. The model cannot resolve local masonry.
"""
from pathlib import Path
import hashlib
import json
import sys
import argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'khafre'))
import geometry as g
import extract as radar
from geometry import np, check, write, scene, DATES, N, GAPS
from scipy.ndimage import map_coordinates
from pyproj import Geod
from scipy.spatial.distance import cdist
import rasterio
from rasterio.windows import Window
import sweep
import focus

def lock(name):
    h,filename=(HERE/(name+'.sha256')).read_text().split()
    check(HERE/filename,h)
    return h,json.loads((HERE/filename).read_text())
LOCK,PLAN=lock('protocol')
EXTRA,SENS=lock('location_sensitivity')
assert PLAN['sources']['slc_hash']==g.LOCK
GAP=GAPS[0]
GEOD=Geod(ellps='WGS84')
Z=np.arange(1,201)*.25

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def inputs(file):
    x=json.loads(file.read_text())['targets']
    assert len({item['id'] for item in x})==len(x)
    assert all(set(item)<={'id','building_group','lat','lon','horizontal_uncertainty_m'} for item in x)
    x=sorted(x,key=lambda a:a['id'])
    return x

def surface(path,x):
    lon=np.array([j['lon'] for j in x])
    lat=np.array([j['lat'] for j in x])
    parts=[]
    for name,k in PLAN['sources']['height_grids'].items():
        check(path/name,k['sha256'])
        with rasterio.open(path/name) as grid:
            col,row=~grid.transform*(lon,lat)
            i,j=np.floor(row-.5).astype(int),np.floor(col-.5).astype(int)
            b=Window(j.min(),i.min(),j.max()-j.min()+2,i.max()-i.min()+2)
            tile=grid.read(1,window=b,masked=True)
            assert not np.ma.getmaskarray(tile).any()
            parts.append(map_coordinates(tile.data.astype(float),[row-.5-i.min(),col-.5-j.min()],order=1))
    elev=parts[0]+parts[1]
    assert np.min(elev)>0 and np.max(elev)<250
    return np.column_stack([lat,lon,elev]),np.stack(parts,axis=1)

def stencil():
    along=np.r_[np.arange(-7.,8),np.tile(np.linspace(-7.,7,10),2)]
    normal=np.r_[np.zeros(15),5*np.ones(10),-5*np.ones(10)]
    return np.column_stack([along,normal])

def footprint(centers):
    vec=stencil()
    pts=np.repeat(centers,len(vec),axis=0)
    e,n=np.tile(vec,(len(centers),1)).T
    lon,lat,_=GEOD.fwd(pts[:,1],pts[:,0],np.degrees(np.arctan2(e,n)),np.hypot(e,n))
    pts[:,0],pts[:,1]=lat,lon
    np.testing.assert_allclose(pts[7::35],centers,atol=1.e-9,rtol=0)
    return pts

def mapping(sc,pts):
    info=g.orbit(sc,pts)
    native=g.pixels(sc,pts)
    centers=np.rint(native).astype(int)
    limits=(sc.cols,sc.rows) if isinstance(sc,g.iceye.Iceye) else (sc.im['rows'],sc.im['columns'])
    assert (centers>=64).all() and (centers<=np.array(limits)-64).all()
    info.update(pts=centers,native=native)
    return info

def quality(sc,pts,info):
    c=pts[7::35]
    px=info['native'][7::35]
    ticks=np.stack([g.pixels(sc,c+[0,0,dh])-px for dh in (-3,3)])
    shifts=[]
    for axis in np.eye(2):
        e,n=axis
        pair=[]
        for sign in [1,-1]:
            lon,lat,_=GEOD.fwd(c[:,1],c[:,0],np.full(len(c),np.degrees(np.arctan2(sign*e,sign*n))),np.full(len(c),.5))
            pair.append(g.pixels(sc,np.stack([lat,lon,c[:,2]],axis=1)))
        shifts.append(pair[0]-pair[1])
    ground=np.linalg.solve(np.stack(shifts,axis=-1),ticks[...,None]).squeeze(-1)
    az,rg=abs(info['pts'][7::35,None]-info['pts'][None,7::35]).transpose(2,0,1)
    count=lambda a,b:int(np.triu((az<a)&(rg<b),1).sum())
    scale=info['scale_per_m'][7::35]*.0807481657/info['dt']
    ratio=np.percentile(np.linalg.norm(ground,axis=-1),[0,50,100])
    return dict(center_azimuth_range=info['pts'][7::35],ground_error_for_3m_height_min_med_max=ratio,
          pairs_of_shafts=len(c)*(len(c)-1)//2,pairs_overlapping_128=count(128,128),pairs_overlapping_fine=count(24,32),
          alias_period_m_median=np.median(scale),one_cycle_at_W_median=np.median(scale)/g.W,
          actual_points=len(info['pts']),unique_pixels=len(np.unique(info['pts'],axis=0)),
          dt=info['dt'],prf=info['prf'],spacing=info['spacing'])

def initialize(args):
    rows=inputs(args.targets)
    center,parts=surface(args.heights,rows)
    pts=footprint(center)
    ids=[row['id'] for row in rows]
    groups=np.array([r['building_group'] for r in rows])
    d=cdist(g.xyz(center),g.xyz(center))
    report=dict(protocol=LOCK,sensitivity=EXTRA,targets_sha256=digest(args.targets),
                site_count=len(rows),n_groups=len(set(groups)),ids=ids,groups=groups,
                horizontal_uncertainty_m=[r['horizontal_uncertainty_m'] for r in rows],
                heights_dsm_geoid_m=parts,elevation_hae_m=center[:,2],
                nearest_site_3D_m=np.min(d+np.eye(len(d))*1.e6,axis=1),scenes={})
    for date in DATES:
        with scene(args.root,date,verify=False) as sc:
            info=mapping(sc,pts)
            report['scenes'][date]=q=quality(sc,pts,info)
            print(date,q['unique_pixels'],q['pairs_overlapping_128'],q['pairs_overlapping_fine'],
                  q['ground_error_for_3m_height_min_med_max'])
    write(args.work/'locations.json',report)
    return rows,pts

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--heights',required=True,type=Path)
    p.add_argument('--targets',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    return p

if __name__=='__main__':
    args=parser().parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    initialize(args)
