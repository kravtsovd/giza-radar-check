"""Read the complete phase series from pull.py. Shared conventions for both frequency tests."""
from argparse import ArgumentParser
from pathlib import Path
from xml.etree import ElementTree
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
PLAN=read(ROOT/'motion-plan.json')
CENTERS=np.arange(0,33*8,33)
DAYS=('20240916','20241004')
PRIOR=2.2488953934747853
LIMIT=.7167326934
INJECT_PHASE=.37


def filehash(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def unpack(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v))


def data(work,day):
    folder=work/'pass'/day
    file=folder/'complete.json'
    report=read(file)
    meta=report['layout']
    f='capella-cphd-'+('sep' if day==DAYS[0] else 'oct')
    xml=work/f/'source.xml'
    fx=[float(r.text) for r in ElementTree.parse(xml).iter() if r.tag.split('}')[-1]=='FxC']
    assert len(fx)==1 and 9.59e9<fx[0]<9.66e9
    assert meta['day']==day and filehash(ROOT/'pull.py')==meta['code'] and meta['geometry']['labels'][0:264:33]==[x+'/0' for x in PLAN['sites']]
    for code,name in (l.split() for l in (ROOT/'motion-plan.sha256').read_text().splitlines()):
        assert code==filehash(ROOT/name)==meta['pins'][name]
    for a,b in [('time','time_array'),('signals','signal_array')]:
        assert filehash(folder/(a+'.npy'))==report[b]
    t=np.load(folder/'time.npy',allow_pickle=False)
    y=np.load(folder/'signals.npy',mmap_mode='r',allow_pickle=False)
    assert len(t)==len(y)==meta['valid'] and np.all(np.diff(t)>0) and y.shape[1]==296
    ref=dict(date=day,sha256_complete=filehash(file),xml_sha256=filehash(xml),fxc_hz=fx[0],pulses=len(t),
             support_s=[t[0],t[-1]],first_pulse_origin=True,full_interval_s=np.ptp(t),
             raw=meta['source']['source'],source_sha256=meta['source']['sha256'],series=report['signal_array'],time=report['time_array'])
    return t-t[0],y,4*np.pi*fx[0]/299792458000.,ref


def metric(a,b):
    return np.sum(a*b,axis=-1)/np.maximum(1.e-20,np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))


def bins(t,duration):
    block=np.floor(t/duration).astype(int)
    ix=np.r_[0,np.flatnonzero(np.diff(block))+1,len(t)]
    assert np.all(np.diff(block[::1])<=1) and np.min(np.diff(ix))>=6
    return ix


def inject(t,y,k,high=False):
    # the paired stationary point sees exactly the same background, timing and nominal brightness.
    hz=12500. if high else PRIOR
    median=np.median(abs(y[:,CENTERS]),axis=0).astype(float)
    assert np.all(median>0)
    configurations=[]
    cols=[y]
    i=y.shape[1]
    for db in (0,20):
        base=i
        for mm in ((0.,.1) if high else (0.,.1,1.)):
            term=mm*np.sin((2*np.pi*hz)*t+INJECT_PHASE)
            extra=(np.exp((1j*k)*term)*10**(db/20))[:,None]*median
            cols.append((y[:,CENTERS]+extra).astype(np.complex64))
            if mm:
                configurations.append(dict(db=db,mm=mm,hz=hz,static=base,dynamic=i))
            i+=len(CENTERS)
    return np.hstack(cols),median,configurations


def win(x):
    assert len(x)==33 and np.isfinite(x).all()
    return int(np.count_nonzero(x[0]>x[1:]))


def perturbation(amp,am0,q,ok):
    amp_ok=abs(amp/q['mm']-1)<=.25
    quiet=am0/q['mm']<.25
    return dict(added_peak_mm=q['mm'],level_db=q['db'],f_hz=q['hz'],fit_peak_mm=amp,stationary_mm=am0,
                within_quarter=amp_ok,stationary_below_quarter=quiet,frequency_or_phase=ok,
                recovered=ok and quiet and amp_ok)


def run(source,function,notes):
    ap=ArgumentParser()
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    meta=dict(plan=filehash(ROOT/'motion-plan.json'),method=notes,code={p.name:filehash(p) for p in [Path(source),Path(__file__)]},
        sensitivity='A coherent synthetic perturbation is added to the measured per-pulse result with zero initial carrier phase. Fit amplitude is read at the specified frequency. Compare the fitted stationary control amplitude to 25% of the added amplitude.',
        sites=list(PLAN['sites']),records={})
    for day in DAYS:
        t,y,k,ref=data(args.work,day)
        report=function(t,y,k,ref)
        meta['records'][day]=report
        print(day,report['totals'],flush=True)
    args.output.write_text(json.dumps(meta,default=unpack,indent=2,allow_nan=False)+'\n')
    print(filehash(args.output),flush=True)

