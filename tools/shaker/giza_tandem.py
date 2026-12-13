"""Check Copernicus DEM footprints and orbit consistency for Giza.
Source table documentation https://source.coop/portolan-mirrors/copernicus-dem/source-acquisitions
Agency mission IDs https://ilrs.gsfc.nasa.gov/missions/satellite_missions/current_missions/index.html
Products https://tandemx-science.dlr.de/cgi-bin/wcm.pl?page=TDM-Proposal-Submission-Procedure-CoSSC
"""
import argparse
import hashlib
import json
import struct
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from giza_tandem_read import NAMES,SCENES
import vesuvius_orbit as v

SRC='https://data.source.coop/portolan-mirrors/copernicus-dem/source-acquisitions/source-acquisitions.parquet'
DIGEST='ae9a94042a5783877edf65fed27ce68bf4b1e4388d41f1315dec0e06d365fcff'
SITES=dict(plateau=(31.13,29.976),Khufu=(31.1342,29.9792),Khafre=(31.1308,29.9761),Menkaure=(31.12825,29.9725))
CAT={31698:'07026A',36605:'10030A'}


def footprints(p):
    # test the actual quadrilaterals. A DEM tile alone spans more than a hundred kilometers.
    with p.open('rb') as h:
        assert hashlib.file_digest(h,'sha256').hexdigest()==DIGEST
    file=pq.ParquetFile(p)
    assert file.metadata.num_rows==455308
    records=[]
    for group in file.iter_batches(batch_size=8192,use_threads=False):
        b=group.column('bbox')
        use=np.ones(len(b),dtype=bool)
        for c,x,op in [('xmin',31.135,np.less_equal),('xmax',31.128,np.greater_equal),('ymin',29.98,np.less_equal),('ymax',29.972,np.greater_equal)]:
            use&=op(b.field(c).to_numpy(),x)
        for r in group.filter(use).to_pylist():
            z=r['geometry']
            endian='<' if z[0]==1 else '>'
            code,n,nv=struct.unpack_from(endian+'III',z,1)
            assert (code,n,nv)==(3,1,5) and len(z)==93
            q=np.array(list(struct.iter_unpack(endian+'dd',z[13:])))
            assert np.array_equal(q[0],q[-1])
            d=q[1:]-q[:-1]
            def covers(pt):
                a=pt-q[:-1]
                s=d[:,0]*a[:,1]-d[:,1]*a[:,0]
                return bool(min(s)>0 or max(s)<0)
            inside=[name for name,pt in SITES.items() if covers(pt)]
            if not inside:continue
            t=r['acquisition_time'].isoformat()
            assert SCENES[r['name']]==t
            records.append(dict(scene=r['name'],stamp=t,order=r['acquisition_set'],shape_lon_lat=q.tolist(),
                         sites=inside,unwrapping=r['phase_unwrap'],height_of_ambiguity_m=r['height_of_ambiguity']))
    assert sorted(r['scene'] for r in records)==sorted(SCENES)
    return sorted(records,key=lambda r:r['stamp'])


def orbits(d):
    files=sorted((d/'tdx_elements').glob('orbit_*.json'))
    assert len(files)==64
    records={}
    sources=[]
    for p in files:
        data=json.loads(p.read_bytes())
        for z in data.pop('near'):
            sat=z['norad_id']
            assert CAT[sat]==z['intl_designator']
            key=(sat,z['epoch'])
            assert records.setdefault(key,z)==z
        sources.append(data)
    return list(records.values()),sources


def propagate(data,sat,record):
    stamp=datetime.fromisoformat(record['stamp']).replace(tzinfo=timezone.utc)
    minute=(stamp-v.EPOCH).total_seconds()
    def age(row):
        return (datetime.fromisoformat(row['epoch'])-stamp).total_seconds()
    rows=sorted([r for r in data if r['norad_id']==sat and abs(age(r))<72*3600],key=lambda r:abs(age(r)))
    assert len(rows)>1
    station=v.site((29.976,31.13,75.))
    day=(stamp.date()-v.EPOCH.date()).days
    candidates=v.passes(v.orbit(rows[0]),station,day=day)
    nearest=min(candidates,key=lambda q:abs(q['seconds']-minute))
    center=nearest['seconds']
    series=[]
    for r in rows:
        loc=v.earliest(v.orbit(r),center,station)
        series.append(dict(epoch=r['epoch'],seconds_from_minute=round(loc['seconds']-minute,4),
               incidence_deg=loc['incidence_deg'],range_km=loc['range_km']))
    times=[u['seconds_from_minute'] for u in series]
    assert nearest['ascending'] and nearest['side']=='right'
    return dict(mission=NAMES[sat],norad=sat,age_s=age(rows[0]),nearest=nearest,
             offsets_s=[min(times),max(times)],checks=series,number_visible_passes=len(candidates),
             next_difference_s=min(abs(u['seconds']-minute) for u in candidates if u!=nearest))


def lineage(p,data):
    # a minute attached to the source scene need not refer to the pass over the site.
    records=[]
    for group in pq.ParquetFile(p).iter_batches(batch_size=8192,columns=['name','geometry','acquisition_time'],use_threads=False):
        names=group.column('name').to_pylist()
        for i,n in enumerate(names):
            if not n.startswith(('1043518_','1083071_')):continue
            raw=group.column('geometry')[i].as_py()
            assert len(raw)==93
            q=np.array(list(struct.iter_unpack(('<' if raw[0]==1 else '>')+'dd',raw[13:])))[:4]
            z=q[np.argsort(q[:,1])]
            t=group.column('acquisition_time')[i].as_py().replace(tzinfo=timezone.utc)
            lo=(t-v.EPOCH).total_seconds()
            slots={}
            for sat in NAMES:
                entries=[r for r in data if r['norad_id']==sat]
                s=v.orbit(min(entries,key=lambda r:abs((t-datetime.fromisoformat(r['epoch'])).total_seconds())))
                points=[z[:2].mean(axis=0),z.mean(axis=0),z[2:].mean(axis=0)]
                moments=[]
                for lon,lat in points:
                    g=v.site((lat,lon,75.))
                    item=v.earliest(s,lo+30,g)
                    assert item['ascending'] and item['side']=='right'
                    moments.append(round(item['seconds']-lo,4))
                slots[NAMES[sat]]=moments
            records.append(dict(id=n,minute=t.isoformat(),offset_seconds=slots))
    records.sort(key=lambda r:r['id'])
    stats={sat:np.sum([(np.array(a['offset_seconds'][sat])>=0)&(np.array(a['offset_seconds'][sat])<60)
                    for a in records],axis=0).tolist() for sat in NAMES.values()}
    print('all tiles in two strips',len(records),'within start / center / end minute',stats)
    return dict(tiles=records,hits=stats,columns=['southern edge','center','northern edge'],
                note='After noticing that the first site pass occurs just past the boundary, compare floor minutes for three reference locations on every available tile in both strips. Site-independent check of plausibility only.')


def main(d,p):
    data,sources=orbits(d)
    cases=footprints(p)
    for r in cases:
        r['orbits']=[propagate(data,s,r) for s in NAMES]
        print(r['scene'],r['sites'],r['height_of_ambiguity_m'])
        for a in r['orbits']:
            v0=a['nearest']
            print(a['mission'],v0['utc'],v0['range_km'],v0['incidence_deg'],a['offsets_s'],v0['ascending'],v0['side'])
    summary=dict(lineage=lineage(p,data),source=SRC,sha256=DIGEST,rows=455308,targets=SITES,cases=cases,element_ranges=sources,
       scope='Times in the mirrored table have no zone. The orbit comparison tries UTC. A closest approach is an estimate at a geographic point, not a product timestamp. SGP4 uses UTC for UT1 here. Height ambiguity pertains to interferometric surface height. Synchronized signal, transmitter role, absolute clock and access to either complex data channel have not been verified from these footprints.')
    (d/'giza_tandem.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--footprints',type=Path,required=True)
    a=parser.parse_args()
    main(a.folder,a.footprints)

