"""Look for the claimed pass over Vesuvius. Coordinates and time in UTC.

The purpose is a historical geometry check of Table 1 of the 2022 paper.
https://github.com/kravtsovd/giza-radar-check/issues/15
Input is one archive row group from the Space-Track history mirror.
No orbit or pass geometry can prove that the instrument collected an image.
"""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from sgp4.api import Satrec,WGS72
from sgp4.propagation import gstime

OUT=Path(__file__).with_name('vesuvius_orbit.json')
PAPER='https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-03828/article_deploy/remotesensing-14-03828.pdf#page=9'
PLATFORM='https://database.eohandbook.com/database/missionsummary.aspx?missionID=634'
GUIDE='https://www.asi.it/wp-content/uploads/2021/03/CSG-Mission-and-Products-Description-defpdf.pdf#page=14'
EPOCH=datetime(2022,1,17,tzinfo=timezone.utc)
DAY=2459596.5
STATIONS={'VCRE':[40.818999,14.431419,1175.4],'VBKN':[40.829959,14.429881,1004.18]}
STATIONS['midpoint']=np.mean(list(STATIONS.values()),axis=0).tolist()
ORBITS='https://huggingface.co/datasets/oxzoid/space-track-tle-history/resolve/main/data/tle_2022.parquet'
INPUT='55b1631aaa1970ef157ac1847f7dffb01525ab0feedbb22fa4eb7b0eba41da0b'


def canonical(t):
    return (EPOCH+timedelta(seconds=float(t))).isoformat(timespec='milliseconds')


def site(lla):
    lat,lon=np.deg2rad(lla[:2])
    alt=lla[2]*.001
    e=1-(1-1/298.257223563)**2
    normal=6378.137/np.sqrt(1-e*np.sin(lat)**2)
    up=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    north=np.array([-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)])
    pos=(normal+alt)*up
    pos[2]-=e*normal*up[2]
    return pos,up,north


def orbit(t):
    epoch=(datetime.fromisoformat(t['epoch'])-EPOCH).total_seconds()/86400
    conv=2*np.pi/1440
    degree=np.pi/180
    a=Satrec()
    a.sgp4init(WGS72,'i',int(t['norad_id']),DAY-2433281.5+epoch,t['bstar'],
               t['mean_motion_dot']*conv/1440,0.,t['eccentricity'],t['arg_perigee']*degree,
               t['inclination']*degree,t['mean_anomaly']*degree,t['mean_motion']*conv,t['raan']*degree)
    return a


def rotate(j):
    th=gstime(j)
    c,s=np.cos(th),np.sin(th)
    return np.array([[c,s,0],[-s,c,0],[0.,0.,1.]])


def state(sat,seconds,ut1=0.):
    # rotate velocity as well. Subtract the Earth spin for the heading of the ground track.
    e,p,v=sat.sgp4(DAY,seconds/86400)
    assert e==0
    q=rotate(DAY+(seconds+ut1)/86400)
    r=q@p
    vel=q@v
    return r,vel-np.cross([0.,0.,7.29211514670698e-5],r),vel


def unit(v):
    return v/np.linalg.norm(v)


def local(sat,seconds,station,ut1=0.):
    target,up,north=station
    r,v,w=state(sat,seconds,ut1)
    L=r-target
    signed=float(np.dot(target,unit(np.cross(v,r))))
    inertial=float(np.dot(target,unit(np.cross(w,r))))
    return dict(utc=canonical(seconds),seconds=round(seconds,4),range_km=round(float(np.linalg.norm(L)),4),
                incidence_deg=round(float(np.rad2deg(np.arccos(np.clip(np.dot(unit(L),up),-1.,1.)))),5),
                off_nadir_deg=round(float(np.rad2deg(np.arccos(np.clip(np.dot(unit(L),unit(r)),-1.,1.)))),5),
                right_km=round(signed,4),inertial_right_km=round(inertial,4),ascending=bool(v[2]>0),
                northward_km_s=round(float(np.dot(v,north)),4),side='right' if signed>0 else 'left')


def earliest(sat,approx,station,ut1=0.):
    pos=station[0]
    def dist(t):
        return np.linalg.norm(state(sat,t,ut1)[0]-pos)
    res=minimize_scalar(lambda dt:dist(approx+dt),bounds=(-61.,61.),method='bounded',options={'xatol':.0001})
    assert res.success and abs(res.x)<60.99
    return local(sat,approx+res.x,station,ut1)


def passes(sat,station,day=0):
    times=np.arange(-60,86400+61,30.)+day*86400
    e,r,v=sat.sgp4_array(np.full_like(times,DAY),times/86400)
    assert not np.any(e)
    M=np.array([rotate(DAY+t/86400) for t in times])
    diff=np.einsum('ijk,ik->ij',M,r)-station[0]
    d=np.linalg.norm(diff,axis=1)
    candidates=1+np.flatnonzero((d[1:-1]<=d[2:])&(d[1:-1]<d[:-2])&(d[1:-1]<3600.))
    crossings=[earliest(sat,times[i],station) for i in candidates]
    return [k for k in crossings if day*86400<=k['seconds']<(day+1)*86400 and k['incidence_deg']<90]


def run(data):
    assert data['dataset']==ORBITS and data['sha256']==INPUT
    rows=[r for r in data['near'] if r['norad_id']==44873 and '2022-01-15'<=r['epoch'][:10]<='2022-01-19']
    assert all(r['norad_id']==44873 and r['intl_designator']=='19092A' for r in rows)
    records=list({json.dumps(t,sort_keys=True):t for t in rows}.values())
    ref=site(STATIONS['midpoint'])
    def at(t):return min(records,key=lambda a:abs((datetime.fromisoformat(a['epoch'])-EPOCH).total_seconds()-t))
    near=at(43200.)
    first=passes(orbit(near),ref)
    events=[]
    for provisional in first:
        t=provisional['seconds']
        best=at(t)
        sat=orbit(best)
        nominal=earliest(sat,t,ref)
        checks=[]
        for r in records:
            for s in STATIONS:
                b=earliest(orbit(r),t,site(STATIONS[s]))
                checks.append(dict(epoch=r['epoch'],station=s,**b))
        ranges={k:[min(v[k] for v in checks),max(v[k] for v in checks)] for k in ['seconds','incidence_deg','right_km','inertial_right_km']}
        events.append(dict(epoch=best['epoch'],nominal=nominal,across_elements=ranges,observations=checks,
                           uncertainty=[earliest(sat,t,ref,u) for u in [-.9,.9]],
                           along_track=[local(sat,nominal['seconds']+d,ref) for d in (-60,-14,14,60)]))
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/15',claim=PAPER,mission=PLATFORM,incidence_reference=GUIDE,
                archive=ORBITS,group=2,bytes_start_stop=data['span'],sha256=INPUT,elements=len(records),
                station_table=STATIONS,events=events,
                notes=['The paper gives the station coordinates to the displayed precision. Elevations come from the Italian station inventory.',
                       'Use distinct element rows from 15 to 19 January inclusive. Propagate with SGP4 WGS72 and express station positions on WGS84.',
                       'Use GMST for TEME to rotating Earth. Approximate UT1 by UTC and bracket it by 0.9 seconds. No polar motion.',
                       'Positive cross-track distances put the station to the right. The rotating and inertial definitions are reported separately.',
                       'Incidence is measured against the station normal. Check at closest slant range per visible pass. No camera time has been assumed.',
                       'The guide gives nominal access ranges. A special command or another date needs separate evidence.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--inspect',action='store_true')
    a=p.parse_args()
    result=run(json.loads(a.data.read_text()))
    if a.check:assert result==json.loads(OUT.read_text())
    elif not a.inspect:
        with OUT.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(result['elements'],len(result['events']))
    for ev in result['events']:
        d=ev['nominal']
        print(d['utc'],d['ascending'],d['side'],d['incidence_deg'],d['range_km'],ev['across_elements']['right_km'])
