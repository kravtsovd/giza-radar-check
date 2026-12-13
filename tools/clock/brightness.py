"""Repeat the bidirectional chirp test at diminishing local carrier strength.
https://github.com/kravtsovd/giza-radar-check/issues/22#issuecomment-7667839989
One independent score per addition. Nearby controls are unchanged.
"""
from geographic_score import get_series
from motion_io import ROOT, json, read, filehash, np, Path, ArgumentParser, CENTERS, PLAN, DAYS, unpack
import chirp as c

SPEC=ROOT/'brightness-plan.json'
assert filehash(SPEC)=='ac60616d7d91422bfe3da45b32081c3c23eb6e0db5046f8ac06b2ec32d527051'
SETTING=read(SPEC)
assert SETTING['base']==filehash(c.SPEC)
assert SETTING['path']==filehash(ROOT/'geographic-plan.json')
DOSES=[str(j) for j in SETTING['fraction']]+['observed']
CODES=[*c.MODES,'none']
PATHS=['vacuum','image']


def binned(bank,levels,mean):
    # the current mean is already in the real data. Remove the static term of the added phasor once.
    shifted={}
    for (b,k),d in bank.items():
        r=d['mean'].copy()
        r[CENTERS]-=mean[b]
        shifted[b,k]=dict(d,mean=r)
    native=[]
    control=[]
    for i,hz in enumerate(c.F):
        base=c.transfer(bank,i)
        for j,site in enumerate(CENTERS):
            native.append(dict(hz=hz,site=PLAN['sites'][j],call=c.judge(base,site,base,site)))
        for name in DOSES:
            for deg in ([None] if name=='observed' else [0,90,180]):
                amp=mean if deg is None else levels*float(name)*np.exp(1j*np.deg2rad(deg))
                calls=[]
                for kind in c.KINDS:
                    response=c.transfer(shifted if deg is None else bank,i,kind,amp)
                    if deg is None and kind=='fixed':
                        np.testing.assert_allclose(response['means'],base['means'][...,CENTERS],rtol=1.e-10,atol=1.e-12)
                    calls.append(''.join(str(CODES.index(c.judge(response,j,base,site))) for j,site in enumerate(CENTERS)))
                control.append(dict(hz=hz,dose=name,deg=deg,calls=calls))
    return native,control


def measured(work,day,path,holder):
    if path=='image':
        t,src,header=c.inputs(work,day)
    else:
        t,src,header=get_series(work,day,path,{})
    x=np.stack([z[:,CENTERS].astype(complex) for z,_ in src[1:]])
    holder['mean']=x.mean(axis=1)
    holder['ratios']=abs(holder['mean'])/np.median(abs(x),axis=1)
    return t,src,header


def run(a,day,path,prior):
    holder={}
    def reader(work,d):return measured(work,d,path,holder)
    def eval_cases(data,levels):return binned(data,levels,holder['mean'])
    result=c.day_record(a,day,reader,eval_cases)
    result['ratio']=holder['ratios']
    actual={(r['hz'],r['site']):r['call'] for r in prior['measured']}
    bright={(r['hz'],r['site'],r['input'],r['phase_deg']):r['call']
            for r in prior['controls'] if r['db']==0}
    assert actual=={(r['hz'],r['site']):r['call'] for r in result['measured']}
    assert len(actual)==64 and len(bright)==960
    for r in result['controls']:
        if r['dose']=='1':
            for kind,labels in zip(c.KINDS,r['calls']):
                for site,code in zip(PLAN['sites'],labels):
                    assert bright[r['hz'],site,kind,r['deg']]==CODES[int(code)]
        if r['dose']=='observed':
            for site,code in zip(PLAN['sites'],r['calls'][-1]):
                assert actual[r['hz'],site]==CODES[int(code)]
    return result

def summarize(rows,hz=None):
    bins={}
    for label in DOSES:
        ids=[u['calls'] for u in rows if (hz is None or u['hz']==hz) and u['dose']==label]
        n=len(ids)*len(CENTERS)
        assert n==(128 if label=='observed' else 384)//(8 if hz is not None else 1)
        counts={kind:sum(v[j].count('0') for v in ids) for j,kind in enumerate(c.KINDS)}
        passed=counts['signed']>=.90*n and max(x for k,x in counts.items() if k!='signed')<=.05*n
        bins[label]=dict(n=n,positive=counts,pass_rule=bool(passed))
    return bins


def main(a):
    meta={}
    for path in PATHS:
        old=a.work/('geo_vacuum.json' if path=='vacuum' else 'chirp.json')
        prior=read(old)
        assert prior['plan']==SETTING['base']
        portion={day:run(a,day,path,prior['inputs'][day]) for day in DAYS}
        values=[u for d in portion.values() for u in d['controls']]
        totals=summarize(values)
        freq={str(hz):summarize(values,hz) for hz in c.F}
        print(path,[(label,d['positive']['signed']) for label,d in totals.items()],flush=True)
        meta[path]=dict(inputs=portion,prior=filehash(old),totals=totals,frequency=freq)
    rec=dict(source='https://github.com/kravtsovd/giza-radar-check/issues/22#issuecomment-7667839989',plan=filehash(SPEC),paths=meta,
             sites=PLAN['sites'],labels=c.KINDS,codes=CODES,
             dimensions='Each calls array has one string per input label. Each character is the call code at one site. Index the list of codes from zero. The ratio is absolute complex mean divided by median magnitude for each band and site.')
    outfile=a.work/'brightness.json'
    outfile.write_text(json.dumps(rec,default=unpack,allow_nan=False,separators=(',',':'))+'\n')
    print(filehash(outfile))


if __name__=='__main__':
    p=ArgumentParser()
    for name in ['work','root','raw']:p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
