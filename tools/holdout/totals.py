"""Run the separate total-shaft diagnostic in issue 25 after the roster is fixed.
This file only adapts the additional survey manifest and target names.
"""
from pathlib import Path
import argparse,fcntl
import core as c
from core import require,digest,load
import forecast as f
import score


def enrollment(folder):
    # never pass a mixed-reference total to the primary trial.
    info=load(c.HERE/'supplement.json')
    require(digest(c.HERE/'supplement.json')=='1654445d968dd1751954c55b4fa429e8439b4fffd7f6dff6b8d9bc945adad2d5','Register change')
    for n in ['supplement_targets.json','supplemental_protocol.json']:
        require(digest(folder/n)==info[n],'Supplement changed')
    data=load(folder/'supplement_targets.json')['targets']
    require(all(set(r)=={'id','building_group','lat','lon','horizontal_uncertainty_m'} for r in data),'Bad row')
    require(len(data)==28==len({r['id'] for r in data}) and len({r['building_group'] for r in data})==11,'Bad size')
    rows=[dict(r,id='S'+r['id'],building_group='S'+r['building_group']) for r in data]
    return rows,info


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['predict','score'])
    for k in ('work','pool'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--training',type=Path,nargs=2,required=True)
    for k in ('root','heights'):
        p.add_argument('--'+k,type=Path)
    p.add_argument('--expected')
    return p.parse_args()


def generate(args,rows,manifest):
    s=f.s
    d=args.work
    require(s.code_id()==manifest['code']['parent'],'Parent changed')
    prior=c.train(args.training)
    terrain,levels,points=s.footprint(rows,args.heights)
    tag=s.fixed_json(d/'locations.json',dict(**manifest,terrain_lat_lon_hae=terrain,dsm_geoid=levels))
    samples={}
    for date in s.DATES:
        with f.roster_binding(tag):
            sig=s.measure(args,date,rows,points)
        samples[date]=s.compute(d,rows,date,sig)
    audits={day:digest(d/day/'audit.json') for day in s.DATES}
    path=d/'forecast.json'
    s.fixed_json(path,dict(**manifest,locations_sha256=tag,measurement_audits=audits,
                           **f.freeze(rows,samples,prior)))
    print('SEALED',s.checksum(path),len(rows),flush=True)


def assess(args,rows,manifest):
    d=args.work
    path=d/'forecast.json'
    require(digest(path)==c.locked(d,'forecast.sha256')==args.expected,'External forecast digest needed')
    data=load(path)
    require(all(data[k]==v for k,v in manifest.items()),'Changed manifest')
    require(data['dates']==list(c.e.DATES) and digest(d/'locations.json')==data['locations_sha256'],'Dates')
    for day in c.e.DATES:
        p=d/day/'audit.json'
        require(digest(p)==data['measurement_audits'][day] and load(p)['files_verified'],'Measurement audit')
    key=args.pool/'supplement_key.json'
    require(digest(key)==manifest['register']['supplement_key.json'],'Answer mismatch')
    original=load(key)['answers']
    require(set(original)=={r['id'][1:] for r in rows},'Membership change')
    labels={}
    for r in rows:
        a=original[r['id'][1:]]
        require('S'+a['structure_group']==r['building_group'],'Group change')
        labels[r['id']]=float(a['depth_m'])
    res=score.report(score.individual(rows,data,labels))
    final=dict(note='Different vertical datum. This is a diagnostic only.',forecast_sha256=args.expected,**res)
    print(f.s.fixed_json(d/'score.json',final))


if __name__=='__main__':
    args=options()
    rows,field=enrollment(args.pool)
    manifest=dict(code=c.code(),register=field,implementation=f.s.PREDICTOR,ordered_targets=rows,
                  supplement_code=c.locked(c.HERE,'totals.sha256'))
    args.work.mkdir(exist_ok=True,parents=True)
    with (args.work/'measurement.lock').open('a') as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.mode=='predict':generate(args,rows,manifest)
        else:assess(args,rows,manifest)

