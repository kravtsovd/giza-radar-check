"""Inventory the real January 17 records from the network cited in the paper.

Source: Istituto Nazionale di Geofisica e Vulcanologia, Italian National Seismic Network,
https://doi.org/10.13127/SD/X0FXNH7QFY , served via https://eida.ingv.it/it/networks/network/IV .
Exclude records beyond the requested UTC interval from the statistics.
"""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import numpy as np
from pymseed import MS3RecordReader

D=Path(__file__).resolve().parent
OUT=D/'vesuvius_records.json'
DATE='2022-01-17'
OFFICIAL='https://doi.org/10.13127/SD/X0FXNH7QFY'
META='https://webservices.ingv.it/fdsnws/station/1/query?net=IV&sta=VCRE,VBKN&cha=HH%3F&start=2022-01-17&end=2022-01-18&level=channel&format=text'
DATA='https://webservices.ingv.it/fdsnws/dataselect/1/query?net=IV&sta={}&cha={}&start={}&end={}'
CHANNELS=["IV.VCRE..HHZ","IV.VCRE..HHN","IV.VCRE..HHE","IV.VBKN..HHZ","IV.VBKN..HHN","IV.VBKN..HHE"]
NS=1_000_000_000
HZ=100
DT=NS//HZ
N=HZ*86400


def endpoints(day=DATE,after='2022-01-18'):
    return {name:DATA.format(name.split('.')[1],name.split('.')[3],day+'T00:00:00',after+'T00:00:00') for name in CHANNELS}


def fetch(url,dest):
    import requests
    if dest.exists():return
    with requests.get(url,timeout=(10,100),stream=True) as answer:
        if answer.status_code!=200:raise RuntimeError('station service status',answer.status_code)
        body=bytearray()
        for block in answer.iter_content(65536):
            body.extend(block)
            if len(body)>50000000:raise ValueError('oversize')
    assert b'IV' in body[:35]
    with dest.open('xb') as f:f.write(body)


def read(path,name,date=DATE):
    # check all times from the record headers. Rounding a microsecond to the 10 ms grid cannot hide a missing grid sample.
    base=int(datetime.fromisoformat(date+'T00:00:00+00:00').timestamp())*NS
    previous=None
    prev_raw=None
    max_t=0
    errors=0
    count=0
    total=0
    result=np.empty(N,dtype='<i4')
    encodings=set()
    rate=set()
    expected='FDSN:IV_'+name.split('.')[1]+'__H_H_'+name[-1]
    with MS3RecordReader(str(path),unpack_data=True) as parts:
        for b in parts:
            assert b.sourceid==expected and b.samprate==HZ
            assert b.samplecnt==b.numsamples>0
            u=b.starttime-base
            ix=(u+DT//2)//DT
            err=abs(u-ix*DT)
            assert err<=1000 and (previous is None or previous==ix)
            if prev_raw is not None and u!=prev_raw:errors+=1
            max_t=max(max_t,err)
            end=ix+b.samplecnt
            assert b.formatversion==2
            prev_raw=u+b.samplecnt*DT
            previous=end
            value=np.asarray(b.datasamples)
            assert value.dtype.kind=='i' and value.itemsize==4 and len(value)==b.samplecnt
            lo=max(0,ix)
            hi=min(N,end)
            if lo<hi:
                result[lo:hi]=value[lo-ix:hi-ix]
                total+=hi-lo
            count+=1
            rate.add(b.samprate)
            encodings.add(b.encoding)
    assert total==N and count>0 and rate=={HZ} and np.ptp(result)>0
    return result,dict(channel=name,records=count,samples=total,binary_sample_rate_Hz=sorted(rate),encoding=sorted(encodings),
                max_header_offset_ns=max_t,nonzero_boundary_timing_changes=errors,grid_gaps=0,grid_overlaps=0,
                min_count=int(result.min()),max_count=int(result.max()),raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                counts_sha256=hashlib.sha256(result.tobytes()).hexdigest())


def parse(path):
    sites={}
    for line in path.read_text().splitlines():
        if line.startswith('#') or not line.strip():continue
        f=line.split('|')
        sites['.'.join(f[:4])]=dict(position=[float(k) for k in f[4:7]],sensor=f[10],sensitivity=float(f[11]),
            unit=f[13],metadata_Hz=float(f[14]),start=f[15],stop=f[16] or None)
    assert set(sites)==set(CHANNELS)
    return sites


def run(folder,download):
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'check0.txt'
    if download:fetch(META,f)
    sites=parse(f)
    report=[]
    for i,(ch,url) in enumerate(endpoints().items(),20):
        path=folder/f'check{i}.mseed'
        if download:fetch(url,path)
        y,k=read(path,ch)
        assert sites[ch]['metadata_Hz']==HZ
        report.append(dict(url=url,**sites[ch],**k))
    return dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/15',source=OFFICIAL,
                paper='https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-03828/article_deploy/remotesensing-14-03828.pdf#page=16',
                provider='Italian National Seismic Network, INGV',metadata=META,metadata_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                day_utc=DATE,records=report,total_samples=sum(v['samples'] for v in report),unaliased_limit_Hz=HZ/2,
                notes=['All six components from the two named stations. No radar timing is inferred.',
                       'The grid is complete if every 10 ms slot is occupied exactly once after rounding. Report timing deviations separately.',
                       'The measured counts are raw. No propagation direction, component choice or physical normalization is inferred.',
                       'The limit refers to ordinary uniformly sampled series. Interpolation alone cannot add physical bandwidth.'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    result=run(a.folder,a.fetch)
    if a.check:assert result==json.loads(OUT.read_text())
    else:
        with OUT.open('x') as f:f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(result['total_samples'],sum(x['records'] for x in result['records']),
          [x['max_header_offset_ns'] for x in result['records']],hashlib.sha256(OUT.read_bytes()).hexdigest())
