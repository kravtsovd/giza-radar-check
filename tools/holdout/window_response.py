"""Window length and rejected linear signals.
https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7685255366
Run after line_windows.py. No survey depths enter this program.
"""
from pathlib import Path
import json,argparse
import numpy as np
from polarization import DEST,digest,peaks,DAYS

# change only W, including in the reference at the same points. Keep every center and missing estimate.
WINDOWS=(1000,1300,1550)
FACTOR=1.4303

def one(path,n,d):
    import core,sites,predict
    src=path/(d+'.npz')
    assert digest(src)==src.with_suffix('.sha256').read_text().split()[0]
    with np.load(src,allow_pickle=False) as f:
        assert str(f['signature'])==json.loads((path/d/'audit.json').read_text())['signature']
        raw,sc,spacing,dt,ids=f['raw'][0],f['scale'][0],f['spacing'],float(f['dt']),f['ids'].tolist()
    assert raw.shape==(n,35,1701,5)
    time=(np.arange(sites.N)-(sites.N-1)/2)*dt
    phi=np.random.default_rng(771021).uniform(0,2*np.pi,n)
    out=np.zeros((len(WINDOWS),2,n,200))
    ms=lambda a:np.sqrt(np.mean(abs(a)**2,axis=1))[:,None]
    for i,r in enumerate(raw):
        y=predict.focus.correct(dict(raw=r,spacing=spacing))
        s=sc[i,:15]
        angle=2*np.pi*DEST[i%4]*time[None,:]/(s[:,None]*predict.LAM)+phi[i]
        stim=np.exp(1j*angle).real
        z=y+3*ms(y)*stim/ms(stim)
        for j,w in enumerate(WINDOWS):
            m,_=predict.focus.focus(z,s*.0807,dt,w=w,z=predict.Z,boundary=0.,ratios=(.3,),positions=(5,),lambda_m=predict.LAM)
            for k,g in enumerate(['open','b0.3_p5']):out[j,k,i]=predict.central(m[g])
        if i%20==0:print(n,d,i+1,flush=True)
    expected=FACTOR*np.median(sc[:,5:10],axis=1)[None,:]*predict.LAM/(np.asarray(WINDOWS)[:,None]*dt)
    return out,expected,dict(n=n,day=d,ids=ids,dt_s=dt,digest=digest(src),median_scale=float(np.median(sc[:,5:10])))

def cohort(path,n,cache,reference):
    xs=[];ps=[];rs=[]
    for d in DAYS:
        f=cache/('w_'+str(n)+'_'+d+'.npz')
        if not f.exists():
            x,p,r=one(path,n,d)
            with f.with_suffix('.part').open('wb') as g:
                np.savez_compressed(g,values=x,offset=p,receipt=json.dumps(r),code=digest(Path(__file__)))
            f.with_suffix('.part').replace(f)
        with np.load(f,allow_pickle=False) as q:
            assert str(q['code'])==digest(Path(__file__))
            r=json.loads(str(q['receipt']))
            assert r['digest']==digest(path/(d+'.npz')) and r['day']==d and r['n']==n
            xs.append(q['values']);ps.append(q['offset']);rs.append(r)
    x=np.stack(xs);p=np.stack(ps)
    a=x.max(-1,keepdims=True)
    norm=np.divide(x,a,out=np.zeros_like(x),where=a>0)
    combined=np.median(norm,axis=0)
    assert rs[0]['ids']==rs[1]['ids']==rs[2]['ids']
    assert peaks(combined[1,1])==reference['b0.3_p5']['peak_m'] and peaks(combined[1,0])==reference['open']['peak_m']
    ptr=np.concatenate((p,np.median(p,axis=0)[None]),axis=0)
    data=np.concatenate((norm,combined[None]),axis=0)
    return rs,[dict(id=rs[0]['ids'][i],assigned_m=DEST[i%4],window=w,day=d,expected_m=float(ptr[k,j,i]),
            open_m=peaks([data[k,j,0,i]])[0],gated_m=peaks([data[k,j,1,i]])[0])
        for i in range(n) for k,d in enumerate((*DAYS,'combined')) for j,w in enumerate(WINDOWS)]

def summarize(rows):
    pred=np.array([r['expected_m'] for r in rows])
    true=np.array([r['assigned_m'] for r in rows])
    abs_error=lambda col:abs(np.array([r[col] if r[col]!=None else np.nan for r in rows])-true)
    e=abs_error('gated_m')
    dynamic=abs(e-pred)<=2
    fixed=abs(e-13.)<=2
    return dict(n=len(rows),predicted_m=float(np.median(pred)),median_abs_error_m=float(np.nanmedian(e)) if np.isfinite(e).any() else None,
        open_hits=int((abs_error('open_m')<=3).sum()),near_target=int((e<=3).sum()),missing=int(np.isnan(e).sum()),
        tracks_window=int(dynamic.sum()),tracks_13=int(fixed.sum()),both=int(np.sum(dynamic&fixed)),
        predicted_mae_m=float(np.nanmean(abs(e-pred))) if np.isfinite(e).any() else None,
        constant_mae_m=float(np.nanmean(abs(e-13.))) if np.isfinite(e).any() else None)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['second','third','cache','reference','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True)
    ref=json.loads(a.reference.read_bytes())
    records=[];receipt=[]
    for k,n in [('second',80),('third',55)]:
        rs,rows=cohort(getattr(a,k),n,a.cache,ref[k]['cases']['az3'])
        receipt.extend(rs);records.extend([{**r,'cohort':k} for r in rows])
    total={}
    for name in ('all','upper_two'):
        rr=[r for r in records if name=='all' or r['assigned_m']>18]
        for w in WINDOWS:
            for d in (*DAYS,'dates_pooled','combined'):
                selected=[r for r in rr if r['window']==w and (r['day']==d or (d=='dates_pooled' and r['day']!='combined'))]
                label=f'{name}_{w}_{d}'
                total[label]=summarize(selected)
                if d=='combined':print(label,total[label],flush=True)
    report=dict(plan='https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7685255366',
        model='First rectangular-window sidelobe, 1.4303 = approximate first positive nonzero root of tan(pi*x)=pi*x. Frequency offset mapped using median scale over central positions. No sign chosen.',
        definitions='Open and gated hits use 3 m. The two error matches use 2 m. Missing counts in denominators, excluded only from summaries of returned errors. Pooled entries across dates are repeated measures.',
        inputs=receipt,source=digest(a.reference),results=total,rows=records)
    a.out.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')

