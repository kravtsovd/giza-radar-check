"""Fourth Giza collection. Only public protocol, anonymous coordinates and two historical keys enter here.
https://github.com/kravtsovd/giza-radar-check/issues/35
"""
import argparse,fcntl,re
from pathlib import Path
import numpy as np
import core as c
from core import load,digest,require
import sites as s
import forecast

HERE=Path(__file__).resolve().parent
PLAN='4f8bbd3732e215f7a7c3ba4a06815c342f31dbe3fbf71444c8330fbaaca8b17c'
PAPER='https://github.com/kravtsovd/giza-radar-check/issues/35'

def code():
    require(digest(HERE/'south_plan.json')==PLAN and load(HERE/'south_plan.json')['predecessor_sha256']==c.PLAN_SHA,'Wrong design')
    older=c.code()
    require(older['parent']==s.code_id() and np.array_equal(s.Z,c.GRID),'Parent calculation changed')
    return dict(plan=PLAN,previous=older,algorithm={n:digest(HERE/n) for n in
            ['south_measure.py','south_score.py','cohort_contrast.py']})

def anonymous(path,registration):
    require(set(registration)=={'targets.json','key.json'},'Two hashes required')
    require(all(re.fullmatch(r'[a-f0-9]{64}',v) for v in registration.values()),'Invalid receipt')
    require(digest(path)==registration['targets.json'],'Coordinate hash differs')
    raw=load(path)['targets']
    items=[]
    for r in raw:
        require(set(r)=={'id','building_group','lat','lon','horizontal_uncertainty_m'},'Unexpected fields')
        require(28<r['lat']<31 and 30<r['lon']<32 and 0<=r['horizontal_uncertainty_m']<float('inf'),'Bad geometry')
        require(all(isinstance(r[k],str) and r[k].strip()==r[k] and r[k] for k in ['id','building_group']),'Bad codes')
        items.append(dict(r,id='J'+r['id'],building_group='J'+r['building_group']))
    require(items and len({r['id'] for r in items})==len(items),'Empty or duplicate roster')
    require(len({(r['lat'],r['lon']) for r in items})==len(items),'Duplicate locations')
    return items

# the earlier injected case stores the gated estimate only. Compute the open twin from the same signal.
def added(work,day,original,rows):
    src=work/(day+'.npz')
    require(s.checksum(src)==digest(src),'Changed inputs')
    with np.load(src,allow_pickle=False) as f:
        require(f['ids'].tolist()==[v['id'] for v in rows],'Order differs')
        raw,scale,spacing,dt=f['raw'][0],f['scale'][0],f['spacing'],float(f['dt'])
    n=len(rows)
    pred=s.predict
    t=(np.arange(s.N)-(s.N-1)/2)*dt
    phases=np.random.default_rng(771021).uniform(0,2*np.pi,n)
    target=pred.TUNE[np.arange(n)%4]
    checks=[]
    for i,rec in enumerate(raw):
        y=pred.focus.correct(dict(raw=rec,spacing=spacing))
        sc=scale[i,:15]
        amp=3*np.sqrt(np.mean(abs(y)**2,axis=1))
        wave=amp[:,None]*np.exp(1j*(2*np.pi*target[i]*t[None,:]/(sc[:,None]*pred.LAM)+phases[i]))
        now,_=pred.fit(y+wave,sc,dt)
        np.testing.assert_allclose(pred.central(now['b0.3_p5']),original['injected'][i],atol=1e-9,rtol=1e-7)
        checks.append(pred.central(now['open']))
    return checks

def run(a):
    receipt=load(a.receipt)
    rows=anonymous(a.targets,receipt)
    prior=c.train(a.training)
    terrain,levels,points=s.footprint(rows,a.heights)
    manifest=dict(public_plan=PAPER,code=code(),implementation=s.PREDICTOR,register=receipt,ordered_targets=rows)
    w=a.work
    tag=s.fixed_json(w/'locations.json',dict(**manifest,terrain_lat_lon_hae=terrain,dsm_geoid=levels))
    samples={}
    signal={}
    for day in s.DATES:
        if a.geometry_only:
            with s.scene(a.root,day,verify=False) as sc:
                geom=s.locate.mapping(sc,points)
                print(day,s.site_pair_counts(geom['pts'],len(rows)),flush=True)
            continue
        with forecast.roster_binding(tag):
            sig=s.measure(a,day,rows,points)
        samples[day]=s.compute(w,rows,day,sig)
        signal[day]=added(w,day,samples[day]['center'],rows)
        s.fixed_json(w/day/'open_control.json',dict(date=day,ids=[r['id'] for r in rows],profiles=signal[day]))
    if a.geometry_only:return
    ctrl=np.median(np.stack([s.predict.normalize(np.array(signal[d])) for d in s.DATES]),axis=0)
    controls=dict(peak_m=[s.predict.guess(x) for x in ctrl],files={d:digest(w/d/'open_control.json') for d in s.DATES})
    audit={day:digest(w/day/'audit.json') for day in s.DATES}
    profiles={day:s.checksum(w/(day+'_profiles.npz')) for day in s.DATES}
    bundle=dict(**manifest,locations_sha256=tag,measurement_audits=audit,profile_files=profiles,
        open_control=controls,**forecast.freeze(rows,samples,prior))
    dest=w/'forecast.json'
    s.fixed_json(dest,bundle)
    print('SEALED',s.checksum(dest),len(rows),len(set(r['building_group'] for r in rows)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('receipt','targets','root','heights','work'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--training',nargs=2,type=Path,required=True)
    p.add_argument('--geometry-only',action='store_true')
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    with (a.work/'measurement.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)

