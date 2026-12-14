"""Measure two omitted openings, one repeat and one optical sensitivity check.
Use only in a fresh folder after the original score of trial 3.
https://github.com/kravtsovd/giza-radar-check/issues/25
"""
import argparse
import math
from pathlib import Path
import numpy as np
import core
from core import digest,load,require
import forecast
import sites
import exact
import review

HERE=Path(__file__).resolve().parent
PLAN=load(HERE/'additional.json')


def run(a):
    # the four inputs test different issues and are never merged with the blind observations.
    config=PLAN['apply_offset_before_tracking']
    rows=[dict(r) for r in PLAN['records']]
    d=a.work
    d.mkdir(exist_ok=True,parents=True)
    east,north=config['east_m'],config['north_m']
    assert rows[-1]['id']==config['id'] and len(rows)==4
    lon,lat,_=sites.GEOD.fwd(rows[-1]['lon'],rows[-1]['lat'],math.degrees(math.atan2(east,north)),math.hypot(east,north))
    rows[-1].update(lon=round(lon,7),lat=round(lat,7))
    terrain,levels,positions=sites.footprint(rows,a.heights)
    method=sites.code_id()
    tag=sites.fixed_json(d/'specification.json',dict(method=method,source=PLAN['basis'],
              plan=digest(HERE/'additional.json'),rows=rows,terrain=terrain,levels=levels))
    profiles={}
    audits={}
    for date in sites.DATES:
        if a.inspect:
            with sites.scene(a.root,date,verify=False) as scene:
                p=sites.locate.mapping(scene,positions)['pts']
                print(date,len(np.unique(p,axis=0)),len(p))
            continue
        with forecast.roster_binding(tag):
            signature=sites.measure(a,date,rows,positions)
        profiles[date]=sites.compute(d,rows,date,signature)
        audit=load(d/date/'audit.json')
        require(audit['measurements']==420 and audit['grid_disagreements']==0 and audit['files_verified'],'read')
        audits[date]=audit
    if a.inspect:return
    result={r['id']:{} for r in rows}
    for k in sites.SITES:
        samples={date:q[k] for date,q in profiles.items()}
        estimates=sites.combine(rows,samples)
        for r in estimates:
            result[r['id']][k]=r['predicted_m']['open']
    out=dict(source=PLAN['basis'],measurements=audits,peaks=result,coordinates=rows,
             input_sha256=tag,method=method,code=digest(Path(__file__)))
    sites.fixed_json(d/'relocated.json',out)
    print('new readings',result,flush=True)


def compare(a):
    saved=load(a.original/'score.json')['rows']
    by=load(a.original/'review.json')['rows']
    add=load(a.work/'relocated.json')
    peaks=add['peaks']
    fields={r['id']:r for r in add['coordinates']}
    agree=next(r['estimates_m'] for r in saved if by[r['id']]['shaft']=='G 8746 S 1002')
    require(agree==peaks['S1002'],'Failure to repeat the unchanged location')
    samples={}
    for n in (0,1,2):
        for change in (False,True):
            rows=[]
            points={**by}
            for r in saved:
                identifier=r['id']
                rec=by[identifier]
                if n and rec['building']=='G 8402':continue
                datum=rec['measured_m'] if 'section' in rec else rec['alternative']
                more=dict(r,measured_m=datum)
                if change and rec['shaft']=='G 3030 B':
                    more['estimates_m']=peaks['G3030B']
                    points[identifier]=dict(rec,lat=fields['G3030B']['lat'],lon=fields['G3030B']['lon'])
                rows.append(more)
            for k,depth in [('S1004',3.85),('S1003',5.)][:n]:
                loc=fields[k]
                identifier='B'+k
                points[identifier]=dict(loc,radius=loc['horizontal_uncertainty_m'])
                rows.append(dict(id=identifier,area='B',group=loc['building_group'],measured_m=depth,estimates_m=peaks[k]))
            assert len(rows)==(55,54,55)[n]
            name=['keep_list','add_1004','add_both'][n]+('_move_3030' if change else '')
            samples[name]=review.assess(rows,points,True)
    final=dict(location_check=agree,assessed=samples,limits=PLAN['tests'])
    sites.fixed_json(a.work/'rescored.json',final)
    print('assessment',[(k,v['forecast']['within_3m'],round(v['forecast']['mae_m'],3)) for k,v in samples.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    p.add_argument('--heights',type=Path)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--original',type=Path)
    p.add_argument('--score',action='store_true')
    p.add_argument('--inspect',action='store_true')
    args=p.parse_args()
    if args.score:compare(args)
    else:run(args)
