"""Extract exterior height profiles at the two candidate offsets and verify all five original tracks.
Sources are named in the companion terrain128/profile.json, terrain131/placement.json and design.json.
Use python terrain_lines.py --terrain /path/to/terrain128 --geoid /path/to/us_nga_egm96_15.tif --output terrain_lines.json
"""
from pathlib import Path
import argparse,sys,json,hashlib
import requests

def extract(args):
    # keep these candidate positions independent of radar results.
    sys.path.insert(0,str(args.terrain.resolve()))
    import measure_surface as t
    from measure_surface import np
    base=json.loads((args.terrain/'profile.json').read_text())
    ref={v['url']:v['decompressed_sha256'] for v in base['tile_sources']}
    t.OFFSETS=(-11.5,-10,-5,-1.74,0,5,10)
    chord,paths=t.make_path()
    xy=np.vstack([p[:,[1,0]] for p in paths.values()])
    with requests.Session() as s:
        geoid=t.Geoid(args.geoid.read_bytes() if args.geoid else t.read_resource(s,t.GEOID_URL,3_000_000))
        assert geoid.sha256==base['geoid_sha256']
        tiles=list(t.mesh_tiles(s,xy,args.cache))
    source=[]
    for *_,m in tiles:
        if m['url'] in ref:assert m['decompressed_sha256']==ref[m['url']]
        source.append({k:m[k] for k in ('node','url','decompressed_sha256')})
    out={}
    total=0
    for k,p in paths.items():
        phase=[]
        for i,row in enumerate(p):
            loc=row[[1,0]]
            hit=t.sample_mesh(loc,tiles)
            assert hit is not None,(k,i)
            h=round(hit['egm96_m']+geoid.sample(loc),4)
            if str(k) in base['profiles'][i]['passes']:
                old=base['profiles'][i]['passes'][str(k)]
                assert h==old['mesh_ellipsoid_m'] and hit['tile']==old['tile']
                assert np.max(abs(np.asarray(old['lon_lat'])-loc))<1e-12
                total+=1
            phase.append([h,hit['tile'],hit['triangle_max_horizontal_edge_m'],hit['vertical_spread_of_intersecting_faces_m']])
        out[str(k)]=phase
    assert total==1250
    return dict(source_mesh=t.LAYER,source_geoid=t.GEOID_URL,geoid_sha256=geoid.sha256,
        methods='Coordinates are from measure_surface.make_path() at the stated signed offsets, positive north. Use the highest exterior surface. The two extra tracks are the 3D model position and a position inferred from the conditional south portal identification. No interpolation between the original profiles.',
        profile_sha256=hashlib.sha256((args.terrain/'profile.json').read_bytes()).hexdigest(),checks=total,
        ordered_fields=['mesh_ellipsoid_m','tile','longest_horizontal_edge_m','spread_m'],
        tiles=source,offset_north_m=out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--terrain',type=Path,required=True)
    p.add_argument('--geoid',type=Path)
    p.add_argument('--cache',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(extract(a),indent=1,allow_nan=False)+'\n')

