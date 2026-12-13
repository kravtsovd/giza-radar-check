"""New measurements at the repaired G 6034 marks. Never change signed files.

Plan: https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663847012
W2 plan and tie points: https://giza.fas.harvard.edu/mapsandplans/51079/full/
This is a post-release sensitivity study. Coordinates were read off a printed map.
"""
from types import SimpleNamespace
from pathlib import Path
import sys,json,argparse
import numpy as np
import sites
import refine

NOTICE='https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663808383'
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663847012'
CORRECTIONS={'G 6034 H':(930,332),'G 6034 K':(930,375),'G 6034 L':(930,391)}


def adjust(args):
    # the survey is fixed. Use exactly the original linear map and its seven-decimal rounding, with only the point picks changed.
    for file,h in sites.field().items():
        sites.check(args.labels/file,h)
    old=sites.roster(args.labels/'targets.json')
    doc=sites.load(args.labels/'key.json')
    geo=doc['horizontal_registration']
    fit=geo['registrations']['W2']
    assert fit['coordinate_raster']['bounds_px']==[1100,804]
    def ll(xy):
        en=np.einsum('i,ij->j',np.r_[xy,1.],np.array(fit['affine_rows_x_y_constant_to_east_north_m']))
        lon,lat=np.round(en/geo['east_north_metres_per_degree']+geo['local_origin_lon_lat_deg'],7)
        return dict(lat=float(lat),lon=float(lon))
    metadata=[]
    rows=[]
    for row in old:
        y=doc['answers'][row['id']]
        name=y['object']
        if name not in CORRECTIONS:continue
        before=y['plan_mouth_pixel']
        assert ll(before)==y['mouth_wgs84']
        xy=CORRECTIONS[name]
        point=ll(list(xy))
        new={**row,**point}
        distance=sites.GEOD.inv(row['lon'],row['lat'],new['lon'],new['lat'])[2]
        rows.append(new)
        metadata.append(dict(id=row['id'],object=name,old_pixel=before,new_pixel=list(xy),original=y['mouth_wgs84'],
                             repaired=point,distance_m=float(distance)))
    assert len(rows)==3
    order={r['object']:r for r in metadata}
    assert order['G 6034 K']['original']==order['G 6034 L']['repaired']
    terrain,parts,points=sites.footprint(rows,args.heights)
    spec=dict(plan=PLAN,correction=NOTICE,source=sites.field(),method=sites.code_id(),secondary=refine.code_id(),
              marks=metadata,rows=rows,positions=terrain.tolist(),surface=parts.tolist())
    sites.fixed_json(args.work/'specification.json',spec)
    return rows,metadata,points


def calculate(args,label,module,rows,metadata,points):
    base=args.work/label
    base.mkdir(exist_ok=True)
    if not args.signed.is_dir():raise ValueError('Need signed results as separate inputs')
    forecast=sites.load(args.signed/label/'forecast.json')
    assert forecast['code']==module.code_id() and forecast['field']==sites.field()
    result={}
    audits={}
    for day in sites.DATES:
        q=SimpleNamespace(root=args.root,work=base)
        tag=module.measure(q,day,rows,points)
        result[day]=sites.compute(base,rows,day,tag)
        audits[day]=sites.load(base/day/'audit.json')
        assert audits[day]['measurements']==315 and audits[day]['grid_disagreements']==0
    bysite={}
    for key in sites.SITES:
        profiles={day:result[day][key] for day in sites.DATES}
        estimates=sites.combine(rows,profiles)
        old={r['id']:r['predicted_m']['open'] for r in forecast['records'][key]}
        pairs={}
        for prior,now in zip(metadata,estimates,strict=True):
            assert prior['id']==now['id']
            pairs[prior['object']]=dict(id=now['id'],before=old[now['id']],after=now['predicted_m']['open'])
        assert pairs['G 6034 L']['after']==pairs['G 6034 K']['before']
        bysite[key]=pairs
    data=dict(plan=PLAN,inputs=sites.digest(args.work/'specification.json'),program=sites.digest(Path(__file__)),
              method=module.code_id(),dates=audits,open_estimates_m=bysite,
              rule='All three series measured again in a new folder. Compare the same open statistic only. Corrected L repeats the previous K coordinate.')
    sites.fixed_json(base/'repeat.json',data)
    print(label,sites.digest(base/'repeat.json'),bysite['center'],flush=True)


def main(args):
    args.work.mkdir(exist_ok=True,parents=True)
    if args.work.resolve()==args.signed.resolve():raise ValueError('Use a fresh output folder')
    rows,meta,points=adjust(args)
    if args.inspect:
        print([(a['object'],a['repaired'],a['distance_m']) for a in meta])
        for date in sites.DATES:
            with sites.scene(args.root,date,verify=False) as scene:
                addresses=sites.locate.mapping(scene,points)['pts']
                print(date,len(np.unique(addresses,axis=0)),len(addresses))
        return
    for label,module in [('original',sites),('finer',refine)]:
        calculate(args,label,module,rows,meta,points)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('root','heights','labels','work','signed'):
        p.add_argument('--'+field,required=True,type=Path)
    p.add_argument('--inspect',action='store_true')
    main(p.parse_args())

