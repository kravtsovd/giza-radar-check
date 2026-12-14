"""New roster, unchanged imaging and open peak. See plan.json and issue 25.
--register maps A and B to digests of each protocol, unknown key and target file.
--fields are directories in A, B order. Only targets and field protocols are read here.
"""
from pathlib import Path
import argparse,fcntl
from contextlib import contextmanager
import numpy as np
import core as c
import sites as s
from core import require,load,digest


@contextmanager
def roster_binding(tag):
    # only the input receipt changes inside the legacy measurement call.
    original=s.field
    try:
        s.field=lambda: {'targets.json':tag}
        yield
    finally:
        s.field=original


def freeze(rows,profiles,prior):
    names=[r['id'] for r in rows]
    records={}
    curves={}
    for site in s.SITES:
        samples={d:profiles[d][site] for d in s.DATES}
        records[site]=s.combine(rows,samples)
        curves[site]=s.predict.combine(samples,rows)['open']
        require([r['id'] for r in records[site]]==names,'Order changed')
        require([r['predicted_m']['open'] for r in records[site]]==
                [s.predict.guess(x) for x in curves[site]],'Peak mismatch')
    distributions=[]
    for i,k in enumerate(names):
        values={site:curves[site][i] for site in s.SITES}
        distributions.append(dict(id=k,open_curves=values,models=c.reweight(prior,values)))
    return dict(dates=s.DATES,records=records,distributions=distributions,grid_m=s.Z)


def run(args):
    code=c.code()
    require(code['parent']==s.code_id() and np.array_equal(s.Z,c.GRID),'Parent calculation changed')
    fields=load(args.register)
    rows=c.read_fields(fields,args.fields)
    prior=c.train(args.training)
    terrain,levels,points=s.footprint(rows,args.heights)
    manifest=dict(code=code,implementation=s.PREDICTOR,register=fields,ordered_targets=rows)
    work=args.work
    tag=s.fixed_json(work/'locations.json',dict(**manifest,terrain_lat_lon_hae=terrain,dsm_geoid=levels))
    samples={}
    for date in args.dates:
        if args.geometry_only:
            with s.scene(args.root,date,verify=False) as sc:
                geom=s.locate.mapping(sc,points)
                print(date,s.site_pair_counts(geom['pts'],len(rows)),flush=True)
        else:
            with roster_binding(tag):
                sig=s.measure(args,date,rows,points)
            samples[date]=s.compute(work,rows,date,sig)
    if set(samples)!=set(s.DATES):
        return
    audits={d:digest(work/d/'audit.json') for d in s.DATES}
    report=dict(**manifest,locations_sha256=tag,measurement_audits=audits,**freeze(rows,samples,prior))
    dest=work/'forecast.json'
    s.fixed_json(dest,report)
    print('SEALED',s.checksum(dest),len(rows),len(s.SITES),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('register','root','heights','work'):
        p.add_argument('--'+k,required=True,type=Path)
    for k in ('fields','training'):
        p.add_argument('--'+k,nargs=2,required=True,type=Path)
    p.add_argument('--dates',nargs='+',choices=s.DATES,default=s.DATES)
    p.add_argument('--geometry-only',action='store_true')
    args=p.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    with (args.work/'measurement.lock').open('a') as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)

