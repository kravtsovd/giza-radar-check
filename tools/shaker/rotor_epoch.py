"""Check which clock origin puts this phase history on the companion image orbit.
Use rotor_fetch.py FOLDER (index) or --full before this script. See issue 30.
All three products represent one acquisition. This is an internal consistency test.
"""
# work with nanosecond offsets while comparing rounded header times, not floats since 1970.
from pathlib import Path
from argparse import ArgumentParser
from hashlib import sha256
import numpy as np
import json
from scipy.interpolate import CubicHermiteSpline
from xml.etree import ElementTree as ET
from rotor import meta,save
from rotor_fetch import Reader,URL

SLC=URL.replace('_CPHD_', '_SLC_').replace('.cphd','_extended.json')
SICD=URL.replace('_CPHD_', '_SICD_').replace('.cphd','.ntf')
def digest(b):
    return sha256(b).hexdigest()
def obtain(folder):
    folder.mkdir(exist_ok=True,parents=True)
    def part(url,name,origin,n,expected):
        file=folder/name
        b=file.read_bytes() if file.is_file() else Reader(url,None).block(origin,n)
        assert len(b)==n and digest(b)==expected
        if not file.exists():file.write_bytes(b)
        return b
    a=part(SLC,'hartel_slc.json',0,148903,'cbe691392e2f5f0b4e732ec6e2c5e41b252f73e1f8fd270aaa42be77f3ae3b15')
    h=part(SICD,'hartel_sicd.head',0,4096,'095304a8125ffd2aec3ad6094d9ab5d0086e4c432ba07835c04b975eb07fe889')
    offset=int(h[354:360])+int(h[363:369])+int(h[369:379])
    n=int(h[342:354])-offset
    assert n==32674
    b=part(SICD,'hartel_sicd.tail',offset,n,'3fb8f2979a3888df2d83859a0637390159b0a606351758c7a7fb51ee2e1a15f6')
    m=ET.fromstring(b[b.index(b'<SICD'):])
    for r in m.iter():r.tag=r.tag.split('}')[-1]
    detail=dict(slc_url=SLC,slc_hash=digest(a),sicd_url=SICD,sicd_header_hash=digest(h),sicd_metadata_offset=offset,sicd_tail_hash=digest(b))
    return json.loads(a)['collect'],m,detail

def ns(x):
    assert x.endswith('Z')
    return np.datetime64(x[:-1],'ns')
def seconds(x,zero):
    return float((ns(x)-ns(zero))/np.timedelta64(1,'s'))
def utc(t,zero):
    return str(ns(zero)+np.timedelta64(round(t*1e9),'ns'))+'Z'
def report(x):
    return dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max()),rms=float(np.sqrt(np.mean(x*x))))
def length(delta):
    return np.linalg.norm(delta,axis=-1)
def calculate(path,folder):
    p,t,dt,d=meta(path)
    s,m,info=obtain(folder)
    assert s['collect_id']==m.findtext('CollectionInfo/Parameter')=='72aaa515-51c3-4322-8c42-fa882321e4a5'
    assert s['state']['coordinate_system']['type']=='ecef'
    start=min(t for row in s['radar']['time_varying_parameters'] for t in row['start_timestamps'])
    epoch=m.findtext('Timeline/CollectStart')
    offset=seconds(d['phase_origin'],start)
    info.update(collect=s['collect_id'],source=URL,phase_header=d['phase_origin'],image_header=s['start_timestamp'],
        earliest_prf_epoch=start,sicd_epoch=epoch,phase_epoch_offset_s=offset,
        sicd_epoch_offset_s=seconds(epoch,start),slc_epoch_offset_s=seconds(s['start_timestamp'],start),
        last_receive_utc=utc(p[-1,7],start),phase_span_s=float(p[-1,7]-p[0,0]),
        duration_sicd_s=float(m.findtext('Timeline/CollectDuration')),tx_pulses=len(p))
    v=s['state']['state_vectors']
    x=np.array([seconds(q['time'],start) for q in v])
    f=CubicHermiteSpline(x,[q['position'] for q in v],[q['velocity'] for q in v],extrapolate=False)
    a=m.find('Position/ARPPoly')
    c=np.column_stack([[float(w.text) for w in a.find(i).findall('Coef')] for i in 'XYZ'])
    assert all([int(w.get('exponent1')) for w in a.find(i).findall('Coef')]==list(range(len(c))) for i in 'XYZ')
    info['state_vectors']=len(v)
    info['vectors_span_s']=[x.min().item(),x.max().item()]
    for i,label in [(0,'transmit'),(7,'receive')]:
        tm=np.asarray(p[:,i],dtype='d')
        xyz=np.asarray(p[:,i+1:i+4],dtype='d')
        speed=f(tm,1)
        delta=xyz-f(tm)
        along=(delta*speed).sum(axis=1)/(speed*speed).sum(axis=1)
        pos=np.polynomial.polynomial.polyval(tm+seconds(start,epoch),c).T
        r=info[label]=dict(
            slc_position_error_m=report(length(delta)),
            equivalent_along_track_shift_us=report(along*1.e6),
            transverse_m=report(length(delta-speed*along[:,None])),
            error_at_header_epoch_m=report(length(xyz-f(tm+offset))),
            sicd_cubic_position_error_m=report(length(xyz-pos)))
        assert r['slc_position_error_m']['max']<.002 and r['error_at_header_epoch_m']['min']>1.e5
    info['group_center_utc']=[utc(t[j],start) for j in (0,-1)]
    return info

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    o=parser.parse_args()
    file=o.folder/URL.split('/')[-1]
    out=calculate(file if file.exists() else file.with_suffix('.partial'),o.folder)
    save(o.output,out)
    print(out['earliest_prf_epoch'],out['phase_epoch_offset_s'],out['transmit'])

