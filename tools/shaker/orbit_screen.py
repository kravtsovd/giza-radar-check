"""Check Table 2 against historical orbit data, not an acquisition catalogue.

Run orbit_read.py first. The plan was recorded before propagation for Giza.
https://github.com/kravtsovd/giza-radar-check/issues/16
"""
import argparse
from datetime import datetime,timezone,timedelta,date
import hashlib,json
from pathlib import Path

import numpy as np

from orbit_read import GIZA,VOLCANO,PUBLIC
import vesuvius_orbit as v

TABLE='https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872#page=16'
GUIDE='https://www.asi.it/wp-content/uploads/2021/02/CSG-Mission-and-Products-Description_issue-A-1.pdf#page=23'
OUT=Path(__file__).with_name('orbit_screen.json')
BEAMS={int(k):vals for k,vals in {"6":[23.73,24.35,24.98],"8":[25.78,26.36,26.93],"39":[47.83,48.1,48.38],"46":[50.85,51.08,51.3],"48":[51.6,51.83,52.05]}.items()}
CENTRE=(29.97918,31.13420,75.)
SATELLITES={44873:'CSG1',51444:'CSG2',31598:'CSK1',32376:'CSK2',33412:'CSK3',37216:'CSK4'}
DESIGNATORS={44873:'19092A',51444:'22008A',31598:'07023A',32376:'07059A',33412:'08054A',37216:'10060A'}


def date_start(d):
    return (date.fromisoformat(d)-v.EPOCH.date()).days


def points(site):
    lat,lon,alt=site
    radius=6371.
    step=np.rad2deg(2/radius)
    return [v.site((lat+a*step,lon+b*step/np.cos(np.deg2rad(lat)),alt+c))
            for a,b,c in [(0,0,0),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,145)]]


def receive(d):
    all_tles={}
    groups=[]
    for path in sorted(d.glob('orbit_*.json')):
        data=json.loads(path.read_text())
        assert data['dataset']==PUBLIC.format(data['year'])
        groups.append({k:data[k] for k in ['year','group','span','sha256']})
        for k in data['near']:
            sat=k['norad_id']
            assert DESIGNATORS[sat]==k['intl_designator']
            rec=all_tles.setdefault(sat,{})
            assert rec.get(k['epoch'],k)==k
            rec[k['epoch']]=k
    assert len(groups)==67 and set(all_tles)==set(SATELLITES)
    return {k:sorted((seconds(t),r) for t,r in z.items()) for k,z in all_tles.items()},groups


def seconds(t):
    return (datetime.fromisoformat(t)-v.EPOCH).total_seconds()


def unit(x):
    return x/np.linalg.norm(x,axis=-1)[...,None]


def geodetic_nadir(r):
    # Normal to WGS84 at the subsatellite point, for sensitivity to the boresight convention.
    e2=1-(1-1/298.257223563)**2
    lat=np.arctan2(r[:,2],np.hypot(r[:,0],r[:,1])*(1-e2))
    lon=np.arctan2(r[:,1],r[:,0])
    for _ in range(5):
        N=6378.137/np.sqrt(1-e2*np.sin(lat)**2)
        lat=np.arctan2(r[:,2]+e2*N*np.sin(lat),np.hypot(r[:,0],r[:,1]))
    return np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])


def dot(a,b):
    return np.sum(a*b,axis=-1)


def deg(x):
    return np.rad2deg(np.arccos(np.clip(x,-1.,1.)))


def code(row):
    return ('R' if row['right_km']>0 else 'L')+('A' if row['ascending'] else 'D')


def arc(sat,t0,station,claim,beam):
    # include every visible second, so a nonzero squint cannot silently repair or disqualify the table.
    dt=np.arange(-550,551,dtype=float)
    t=dt+t0
    err,R,W=sat.sgp4_array(np.full(len(t),v.DAY),t/86400)
    assert not np.any(err)
    angles=np.array([v.gstime(v.DAY+dt0/86400) for dt0 in t])
    a,b=np.cos(angles),np.sin(angles)
    def spin(u):
        return np.column_stack([a*u[:,0]+b*u[:,1],-b*u[:,0]+a*u[:,1],u[:,2]])
    r=spin(R)
    w=spin(W)
    s=w-np.cross([0.,0.,7.29211514670698e-5],r)
    site,normal,_=station
    target=unit(site-r)
    ground=deg(dot(-target,normal))
    ok=ground<90.
    assert not ok[0] and not ok[-1] and ok[len(t)//2]
    angle=deg(dot(unit(r),-target))
    alt=deg(dot(geodetic_nadir(r),-target))
    right=dot(site,unit(np.cross(s,r)))
    inert=dot(site,unit(np.cross(w,r)))
    vt=unit(s-unit(r)*dot(unit(r),s)[:,None])
    # The squint below is the angle off the zero-Doppler plane in a local tangential frame.
    sq=np.rad2deg(np.arcsin(np.clip(dot(target,vt),-1.,1.)))
    side=(right>0)==(claim[0]=='R')
    inert_side=(inert>0)==(claim[0]=='R')
    direction=(s[:,2]>0)==(claim[1]=='A')
    plausible=ok&direction&side
    plausible_i=ok&direction&inert_side
    def minimum(x,mask):
        return round(float(x[mask].min()),5) if np.any(mask) else None
    def bounds(x):
        return [round(float(op(x[ok])),5) for op in [np.min,np.max]]
    def witness(hi,lo,mask):
        # lo and hi allow both boresight conventions.
        if beam is None:
            accept=mask&(ground>=20.)&(ground<=60.)
        else:
            accept=mask&(lo<=beam[2])&(hi>=beam[0])
        if not np.any(accept):return None
        i=int(np.argmin(np.where(accept,abs(dt),np.inf)))
        return dict(offset_s=int(dt[i]),utc=v.canonical(t[i]),angle=float(round(angle[i],4)),
                    ellipsoid=float(round(alt[i],4)),squint=float(round(sq[i],4)),incidence=float(round(ground[i],4)))
    return dict(visible_range_s=bounds(dt),right_km=bounds(right),inertial_right_km=bounds(inert),incidence=bounds(ground),
                off_nadir=bounds(angle),ellipsoid_off_nadir=bounds(alt),boresight_at_closest=round(float(alt[550]),6),
                side_changes=bool(np.ptp((right[ok]>0).astype(int))),direction_changes=bool(np.ptp((s[ok,2]>0).astype(int))),
                seconds_in_direction=int(plausible.sum()),min_incidence=minimum(ground,plausible),min_incidence_inertial=minimum(ground,plausible_i),
                at_beam=witness(angle,angle,plausible),at_beam_ellipsoid=witness(alt,alt,plausible),
                allow_extra_degree=witness(np.maximum(angle,alt)+1,np.minimum(angle,alt)-1,plausible|plausible_i))


def summarize(report,claim,b):
    same=code(report)==claim
    off=report['off_nadir_deg']
    if b is None:
        ok=20<=report['incidence_deg']<=60
        return dict(direction=same,nominal=bool(same and ok),ordinary=ok)
    diff=max(0.,b[0]-off,off-b[2])
    return dict(direction=same,nominal=bool(same and diff==0.),inside_one=bool(same and diff<=1.),
                miss_deg=round(diff,5),ordinary=20<=report['incidence_deg']<=60)


def changes(tles,site_list,center):
    items=[]
    for t,row in tles:
        if abs(center-t)>86400:continue
        sat=v.orbit(row)
        for p in site_list:
            w=v.earliest(sat,center,p)
            items.append([w['seconds']-center,w['off_nadir_deg'],w['incidence_deg'],w['right_km'],w['inertial_right_km']])
    x=np.array(items)
    assert len(x)>=len(site_list)
    return dict(n=len(items),bands=np.round(np.column_stack([x.min(axis=0),x.max(axis=0)]),6).tolist())


def day_report(tles,d,claim,b,sites,full=True):
    day=date_start(d)
    def at(t):
        el,record=min(tles,key=lambda pair:abs(t-pair[0]))
        return v.orbit(record),record['epoch'],round((t-el)/3600,4)
    ref=sites[0]
    base=at((day+.5)*86400)[0]
    prelim=v.passes(base,ref,day)
    views=[]
    for u in prelim:
        t=u['seconds']
        sat,ep,age=at(t)
        nominal=v.earliest(sat,t,ref)
        out=dict(epoch=ep,age_h=age,at=nominal,orientation=code(nominal),**summarize(nominal,claim,b))
        if full:
            out['track']=arc(sat,nominal['seconds'],ref,claim,b)
            out['vary']=changes(tles,sites,nominal['seconds'])
        views.append(out)
    return views


def entry(rec,records,centre=CENTRE):
    i,d,claim,beam,pol=rec
    limits=BEAMS.get(beam)
    result=dict(row=i,date=d,claimed=claim,beam=beam,polarization=pol,by_platform={},other_day={},first_generation={})
    stations=points(centre)
    for cat,name in SATELLITES.items():
        if cat==51444 and d<'2022-02-01':continue
        tles=records[cat]
        main=name.startswith('CSG')
        items=day_report(tles,d,claim,limits,stations,main)
        if not main:
            # CSK has a different beam table. Only flag matching side, direction and ordinary angle here.
            result['first_generation'][name]=[dict(utc=x['at']['utc'],angle=x['at']['off_nadir_deg'],incidence=x['at']['incidence_deg'])
                                             for x in items if x['direction'] and x['ordinary']]
            continue
        result['by_platform'][name]=items
        for j in [-1,1]:
            dd=(date.fromisoformat(d)+timedelta(days=j)).isoformat()
            z=day_report(tles,dd,claim,limits,stations,False)
            result['other_day'][name+'_'+str(j)]=[dict(utc=x['at']['utc'],angle=x['at']['off_nadir_deg'],incidence=x['at']['incidence_deg'])
                                                  for x in z if x['direction'] and x['ordinary']]
    views=[k for p in result['by_platform'].values() for k in p]
    result['meet']=dict(direction=any(w['direction'] for w in views),ordinary=any(w['direction'] and w['ordinary'] for w in views),
                        nominal=any(w['nominal'] for w in views),plus_one=any(w.get('inside_one',w['nominal']) for w in views),
                        alternative_normal=any(w['direction'] and (limits[0]<=w['track']['boresight_at_closest']<=limits[2] if limits else w['ordinary']) for w in views),
                        offset=any(w['track']['at_beam'] or w['track']['at_beam_ellipsoid'] for w in views),
                        relaxed_offset=any(w['track']['allow_extra_degree'] for w in views))
    return result

def run(path):
    sat,sources=receive(path)
    rows=[entry(r,sat) for r in GIZA]
    volcano=entry([0,VOLCANO,'RA',None,'HH'],sat,v.STATIONS['midpoint'])
    groups={'exterior':rows[:6],'interior':rows[6:],'all':rows}
    counts={k:{criterion:[r['row'] for r in part if r['meet'][criterion]] for criterion in rows[0]['meet']} for k,part in groups.items()}
    pairs={k:[(a+1,a+2) for a in [0,2,4] if all(rows[j]['meet'][k] for j in [a,a+1])] for k in rows[0]['meet']}
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/16',source=TABLE,table10=GUIDE,
                limits=BEAMS,site=CENTRE,platforms=SATELLITES,summary=counts,exterior_pairs=pairs,rows=rows,vesuvius=volcano,inputs=sources,
                definitions=['Directions give look side R or L followed by travel A or D. The station is fixed. No acquisition is inferred.',
                             'Ordinary means the claimed side and direction and 20 to 60 degrees incidence at closest approach.',
                             'Nominal compares the radial off-nadir angle with Table 10 and the claimed orientation at closest slant range. Plus one adds one degree at either end.',
                             'Alternative normal uses the ellipsoid instead of the radius. Offset permits either at any sampled visible instant, with the same claim.',
                             'Relaxed offset adds one degree on each side and also allows the inertial definition of right.',
                             'A nonzero offset can give a numerical fit without being an available instrument setting. The arc is sampled every second.',
                             'Vary lists ranges for time offset, off nadir, incidence, Earth-fixed and inertial cross track in km using elements within one day. It includes four 2 km offsets and 145 m extra height.',
                             'Adjacent days and the four first-generation craft check side, direction and incidence only. They have no role in the score.',
                             'Vesuvius uses 20 to 60 degrees incidence throughout as there is no beam number. Its height offset is also 145 m.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--inspect',action='store_true')
    a=parser.parse_args()
    result=run(a.groups)
    body=json.dumps(result,separators=(',',':'),allow_nan=False)+'\n'
    if a.check:assert json.loads(body)==json.loads(OUT.read_text())
    elif not a.inspect:
        with OUT.open('x') as f:f.write(body)
    print(result['summary']['all'])
    for r in result['rows']+[result['vesuvius']]:
        print(r['row'],r['claimed'],r['beam'],[(k,w['orientation'],round(w['at']['off_nadir_deg'],2),round(w['at']['incidence_deg'],2)) for k,views in r['by_platform'].items() for w in views if w['at']['incidence_deg']<63 or w['direction']])
    print(hashlib.sha256(body.encode()).hexdigest())
