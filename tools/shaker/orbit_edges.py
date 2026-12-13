"""Post hoc cross-track and date-cycle checks for Giza and Vesuvius.

https://github.com/kravtsovd/giza-radar-check/issues/16
The main comparison remains in orbit_screen.py. This script never changes a date or beam in it.
"""
import argparse
from datetime import date,timedelta
import hashlib,json
from pathlib import Path
import numpy as np

import orbit_screen as g
from orbit_screen import v

OUT=Path(__file__).with_name('orbit_edges.json')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def envelope(row,records,station,claim,b):
    # distinguish the radial cone from an antenna roll in a plane normal to the track.
    el,raw=min(records,key=lambda t:abs(row['at']['seconds']-t[0]))
    assert raw['epoch']==row['epoch']
    sat=v.orbit(raw)
    dt=np.arange(-550.,551.)
    t=dt+row['at']['seconds']
    e,P,V=sat.sgp4_array(np.full_like(t,v.DAY),t/86400.)
    assert not np.any(e)
    M=np.array([v.rotate(v.DAY+j/86400.) for j in t])
    r=np.einsum('ijk,ik->ij',M,P)
    w=np.einsum('ijk,ik->ij',M,V)
    s=w-np.cross([0.,0.,7.29211514670698e-5],r)
    ray=g.unit(station[0]-r)
    inc=g.deg(g.dot(-ray,station[1]))
    ok=inc<90
    assert ok[len(t)//2] and not ok[0] and not ok[-1]
    radar=g.deg(g.dot(-ray,g.unit(r)))
    assert abs(radar[len(t)//2]-row['at']['off_nadir_deg'])<.001
    result={}
    for name,vel,vertical in [('fixed',s,g.unit(r)),('inertial',w,g.unit(r)),('ellipsoid',s,g.geodetic_nadir(r))]:
        right=g.unit(np.cross(vel,vertical))
        tangent=g.unit(np.cross(vertical,right))
        angle=np.rad2deg(np.arctan2(g.dot(ray,right),-g.dot(ray,vertical)))
        deviation=np.rad2deg(np.arcsin(np.clip(g.dot(ray,tangent),-1.,1.)))
        match=(angle>0)==(claim[0]=='R')
        ok_claim=ok&match&((s[:,2]>0)==(claim[1]=='A'))
        def summarize(test):
            if not test.any():return None
            a=abs(angle)
            ix=np.flatnonzero(test)
            miss=np.maximum(0.,np.maximum(b[0]-a,a-b[-1]))
            best=ix[np.lexsort((abs(dt[ix]),miss[ix]))[0]]
            return dict(roll_range=np.round([a[test].min(),a[test].max()],5).tolist(),closest_miss=round(float(miss[best]),5),
                        offset_s=int(dt[best]),squint=round(float(deviation[best]),4),incidence=round(float(inc[best]),4))
        z=ok_claim&(inc>=20)&(inc<=60)
        result[name]=dict(visible=summarize(ok_claim),ordinary=summarize(z),within_30_s=summarize(z&(abs(dt)<=30)))
    return dict(utc=row['at']['utc'],angle=row['at']['off_nadir_deg'],orientation=row['orientation'],projections=result)


def on_date(d,claim,beam,tles,site):
    for q in g.day_report(tles,d,claim,beam,[site],False):
        yield dict(utc=q['at']['utc'],orientation=q['orientation'],angle=q['at']['off_nadir_deg'],
                   incidence=q['at']['incidence_deg'],epoch=q['epoch'],age_h=q['age_h'],ordinary=q['ordinary'],
                   as_printed=bool(q['nominal']))


def analyze(directory):
    sat,sources=g.receive(directory)
    main=json.loads(g.OUT.read_bytes())
    assert sources==main['inputs']
    witnesses=[]
    cycles=[]
    frames=[]
    for i,d,claim,code,pol in g.GIZA+[[0,g.VOLCANO,'RA',None,'HH']]:
        beam=g.BEAMS.get(code)
        site=v.site(g.CENTRE if i else v.STATIONS['midpoint'])
        local=main['rows'][i-1] if i else main['vesuvius']
        group=dict(row=i,date=d,orientation=claim,beam=code,options=[],roll=[])
        for cat,name in [(44873,'CSG1'),(51444,'CSG2')]:
            if name not in local['by_platform']:continue
            records=sat[cat]
            if i:
                for q in local['by_platform'][name]:
                    if q['direction']:
                        group['roll'].append(dict(satellite=name,**envelope(q,records,site,claim,beam)))
            for shift in range(-3,4):
                dd=(date.fromisoformat(d)+timedelta(days=shift)).isoformat()
                for q in on_date(dd,claim,beam,records,site):
                    if q['ordinary'] or (beam and beam[0]<=q['angle']<=beam[-1]):
                        group['options'].append(dict(satellite=name,shift=shift,**q))
        witnesses.append(group)
    for seq in [[(1,0,'RD',6),(2,0,'RD',6)],[(3,0,'RA',8),(4,0,'RA',8),(10,0,'RA',8)],
                [(5,0,'RA',39),(6,0,'RA',39)],[(8,1,'RD',48),(9,-1,'RD',48),(11,0,'RD',48),(12,0,'RD',48)]]:
        line=[]
        previous=None
        for ix,offset,code,beam in seq:
            row=witnesses[ix-1]
            low,_,high=g.BEAMS[beam]
            q,=[q for q in row['options'] if q['satellite']=='CSG1' and q['orientation']==code and
                q['shift']==offset and low<=q['angle']<=high]
            day=date.fromisoformat(q['utc'][:10])
            interval=(day-previous).days if previous else 0
            assert not interval%16
            line.append(dict(source_row=ix,as_written=[row['date'],row['orientation'],row['beam']],
                             evaluated_beam=beam,interval_days=interval,cycles=interval//16,**q))
            previous=day
        cycles.append(line)
    for path in sorted(directory.glob('orbit_*.json')):
        q=json.loads(path.read_bytes())
        frames.append(dict(group=path.name,range_sha256=q['sha256'],entries=len(q['near']),
                           selection_sha256=digest(json.dumps(q['near'],sort_keys=True,separators=(',',':')).encode())))
    return dict(primary='https://github.com/kravtsovd/giza-radar-check/issues/16',
                source=g.TABLE,reference=g.GUIDE,baseline_hash=digest(g.OUT.read_bytes()),
                tests=witnesses,cycles=cycles,inputs=frames,
                notes=['Row 0 is the separate Vesuvius paper. Dates are UTC. The survey is not a record of which images were collected.',
                 'The options cover nearby days with either ordinary incidence or a numerical cone-angle match at closest approach, regardless of side. The as_printed flag refers to the original geometry at that offset date.',
                 'For same-direction passes, project the line of sight onto the radial cross-track plane. The signed angle uses ground velocity, inertial velocity, or an ellipsoid normal. Evaluate at one second intervals, holding side and direction fixed.',
                 'Options are exploratory. A combination that closes a 16-day series does not resolve which record was used. Epoch ages in hours are signed and grow at the edge of the search.'])


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--groups',type=Path,required=True)
    a.add_argument('--check',action='store_true')
    args=a.parse_args()
    result=analyze(args.groups)
    buf=(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode()
    if args.check:assert OUT.read_bytes()==buf
    else:
        with OUT.open('xb') as stream:stream.write(buf)
    print(digest(buf))
    for group in result['cycles']:
        print([(row['source_row'],row['utc'],row['angle'],row['cycles']) for row in group])
