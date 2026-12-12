"""Paired plan and depth tests of the locked Khafre prediction.

A rank measures robustness against listed competitors. It is not a p-value.
The area is not independently labeled, and control positions share pixels.
Sources, input hashes and all choices appear in protocol.json and
analysis_choices.json.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import hashlib
import json
import geometry as const
from geometry import np,write,W,N,DATES,WAVELENGTHS,DEPTH,GAPS,LOCK,HERE,check,controls
import extract as radar
import focus
import sweep
from scipy.stats import rankdata

CHOICES,NAME=(HERE/'analysis_choices.sha256').read_text().split()
check(HERE/NAME,CHOICES)
M=16
assert DEPTH[M]==648 and len(DEPTH)==33
LAYOUTS=33
DRAWS=(.1,.3,1.,3.)
SHAPE=(2,2,33,8)
PROJECT=(('roof_base',0,True),('roof_local',0,False),('base_base',1,False))
H=controls()[1]
MODES=('median','none')
METHODS=('open','axis','whole_open','whole_axis')
assert N==sweep.N and W==1300

def code_hash():
    code=radar.digest()+LOCK+CHOICES
    for src in (Path(__file__),Path(focus.__file__)):
        code+=hashlib.sha256(src.read_bytes()).hexdigest()
    return hashlib.sha256(code.encode()).hexdigest()

def get_arrays(work,date,gap):
    src=work/(sweep.name(date,gap,850)+'_s2.npz')
    with np.load(src,allow_pickle=False) as z:
        assert str(z['protocol'])==LOCK and str(z['key'])==radar.digest()
        assert z['surfaces']==2 and float(z['gap'])==gap
        order=np.argsort(z['wanted'])
        assert np.array_equal(z['wanted'][order],np.arange(np.prod(SHAPE)+32))
        raw=z['raw'][z['inv'][order]]
        spacing=z['spacing']
        scale=z['scale'][:-32].reshape(SHAPE)
        dt=float(z['dt'])
    median=focus.geometric_median(raw[-32:,:,:2].transpose(1,0,2))
    multiplier=np.array([spacing[0],1j*spacing[1]])
    vectors=np.einsum('ijk,k->ij',raw[:-32,:,:2],multiplier).reshape(*SHAPE,N)
    ref=np.einsum('ik,k->i',median,multiplier)
    summary=dict(dt=dt,spacing=spacing,period_m_primary=np.percentile((scale[0,0,0]*.24/dt),[0,50,100]),
             reference_rms_m=np.sqrt(np.mean(abs(ref)**2)),
             uncorrected_plan_rms_m=np.sqrt(np.mean(abs(vectors[0,0,0])**2,axis=-1)),
             corrected_plan_rms_m=np.sqrt(np.mean(abs(vectors[0,0,0]-ref)**2,axis=-1)),
             median_coherence_by_mark=np.median(raw[:8,:,2],axis=1))
    return vectors,ref,scale,dt,summary

def scores(y,k,dt,wavelength,extra,whole=True,check_fit=False):
    # Fit each depth at each position. No peak from one mark can set another mark's depth.
    shape=y.shape[:-1]
    assert k.shape==shape and shape[-1]==8
    phase_scale=2*np.pi*dt*(np.arange(N)-(N-1)/2)/wavelength
    y=y.reshape(-1,N)
    k=k.reshape(-1)
    z=(DEPTH[None,:]+(H if extra else np.zeros(8))[:,None])
    result=np.zeros((4 if whole else 2,len(y),len(DEPTH)))
    checked=0
    for i,u in enumerate(y):
        phi=(z[i%8]/k[i])[:,None]*phase_scale
        for m,w in ((0,W),(2,N)) if whole else ((0,W),):
            sc,ax=focus.fits(u,phi,w)
            result[m,i]=np.maximum(sc.max(axis=1),0)
            result[m+1,i]=np.max(sc,axis=1,initial=0.,where=ax>.3)
            if check_fit and (i<8 or i%97==0):
                for depth,start in [(0,0),(M,(N-w)//2),(len(DEPTH)-1,N-w)]:
                    expected=focus.direct(u,phi[depth],w,start)
                    err=max(abs(expected[0]-sc[depth,start]),abs(expected[1]-ax[depth,start]))
                    assert err<1e-7
                    checked=max(checked,err)
    assert np.isfinite(result).all() and (result>=0.).all() and (result<=1.+1e-10).all()
    return result.reshape(len(result),*shape,len(DEPTH)),float(checked)

def axes(x):
    # Candidate 0 at depth index M. Compare to every displacement except the reference.
    assert x.shape== (33,8,33)
    q=x.mean(1)
    anchors=x[0,:,M]
    above=anchors>np.median(x[1:,:,M],axis=0)
    h=int((q[1:,M]>=q[0,M]).sum())
    d=int((np.delete(q[0],M)>=q[0,M]).sum())
    okay=h<=1 and d<=1 and int(above.sum())>=6
    return dict(score=q[0,M],layout_at_least=h,depth_at_least=d,above_spatial_median=above.sum(),
              passed=bool(okay),spatial_means=q[:,M],depth_means=q[0],best_depth_grid_m=DEPTH[q[0]==q[0].max()],
              mark_scores=anchors,median_spatial_scores=np.median(x[1:,:,M],axis=0),
              layout_medians=np.median(x[:,:,M],axis=1),depth_medians=np.median(x[0],axis=0),
              mark_layout_at_least=(x[1:,:,M]>=anchors).sum(0),
              mark_depth_at_least=(np.delete(x[0],M,axis=-1)>=anchors[:,None]).sum(1),
              depth_counts_above=(x[0]>np.median(x[1:],axis=0)).sum(0))

def cross_rank(values,source):
    assert np.shape(values)==(3,33)
    mid=(rankdata(values,axis=1,method='average')-.5)/33
    q=mid.min(0)
    return dict(target_weakest_midrank=q[source],others_at_least=int((np.delete(q,source)>=q[source]).sum()),
                best_indices=np.flatnonzero(q==q.max()),weakest_midrank=q)

def cross(x):
    assert x.shape==(3,33,8,33)
    s=[axes(row) for row in x]
    spatial=np.stack([a['spatial_means'] for a in s])
    vertical=np.stack([a['depth_means'] for a in s])
    return dict(by_date=dict(zip(DATES,s)),passed=all(a['passed'] for a in s),
              layout=cross_rank(spatial,0),depth=cross_rank(vertical,M))

def reassignment(table):
    # Leave each of the other layouts out in turn. This is descriptive, not randomization inference.
    def middle(i):return np.r_[i,np.delete(np.arange(33),i)]
    tmp=[cross(table[:,middle(i)]) for i in range(33)]
    return dict(passing_layouts=[i for i,p in enumerate(tmp) if p['passed']],
             scores=[[[x['layout_at_least'],x['depth_at_least'],int(x['above_spatial_median'])]
                       for x in item['by_date'].values()] for item in tmp])

def injection(y,scale,dt,amp):
    phi=np.random.default_rng(610840).uniform(0,2*np.pi,8)
    hz=(648+H)/(scale*.24)
    t=dt*(np.arange(N)-(N-1)/2)
    rms=np.sqrt(np.mean(abs(y)**2,axis=1))
    return y+amp*rms[:,None]*np.exp(1j*(2*np.pi*hz[:,None]*t[None,:]+phi[:,None]))

def scene_scores(work,date,gap):
    label=sweep.name(date,gap,850)
    key=code_hash()
    dest=work/('scores_'+label+'.npz')
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:
            assert str(z['key'])==key
            return z['table'],z['inject'],z['shuffle']
    vectors,ref,k,dt,report=get_arrays(work,date,gap)
    table=np.zeros((3,2,3,2,4,33,8,33))
    extra_test=np.zeros((len(DRAWS),8,33))
    shuffle=np.zeros((33,8,33))
    errors=[]
    t0=time.monotonic()
    for a,(_,index,use_height) in enumerate(PROJECT):
        for b,mode in enumerate(MODES):
            y=vectors[index]-ref if b==0 else vectors[index]
            for c,length in enumerate(WAVELENGTHS):
                cache=work/f'scores_{label}_{a}{b}{c}.npz'
                if not cache.exists():
                    sample,err=scores(y,k[index],dt,length,use_height,check_fit=True)
                    tmp=cache.with_suffix('.tmp.npz')
                    np.savez(tmp,key=key,score=sample,err=err)
                    tmp.replace(cache)
                with np.load(cache,allow_pickle=False) as res:
                    assert str(res['key'])==key
                    table[a,b,c]=res['score'].swapaxes(0,1)
                    errors.append(float(res['err']))
                print('fit',date,gap,a,b,c,round(time.monotonic()-t0,2),flush=True)
    if gap==GAPS[0]:
        y=vectors[0,0]-ref
        for i,amp in enumerate(DRAWS):
            mixed=injection(y[0],k[0,0,0],dt,amp)
            f,err=scores(mixed,k[0,0,0],dt,.24,True,False,True)
            extra_test[i]=f[0]
            errors.append(err)
        perm=np.random.default_rng(538813+int(date)).permutation(N)
        q,err=scores(y[:, :,perm],k[0,0],dt,.24,True,False,True)
        shuffle=q[0]
        errors.append(err)
    report.update(max_OLS_error=max(errors),key=key,protocol=LOCK,choices=CHOICES)
    write(dest.with_suffix('.json'),report)
    tmp=dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,key=key,table=table,inject=extra_test,shuffle=shuffle)
    tmp.replace(dest)
    return table,extra_test,shuffle

def interpretation(headline,dates):
    """Require all dates and the locked software check before interpreting a miss."""
    if not headline:
        return dict(status='sensitivity_only',primary_available=False)
    obs=headline['primary']
    positive=headline['injection']['3']
    dates_ok=all(sorted(row['by_date'])==sorted(DATES) for row in [obs,positive]) and sorted(dates)==sorted(DATES)
    check=dates_ok and all(positive['by_date'][d]['passed'] for d in DATES)
    if not dates_ok or not check:
        status='inconclusive'
    else:
        status='pass' if obs['passed'] else 'fail'
    return dict(status=status,all_dates=dates_ok,primary_available=True,control_passed=check,
                at_three_times_rms=[d for d in DATES if positive['by_date'].get(d,{}).get('passed')],
                note='Raw flags are arithmetic checks. The control starts after tracking. No geological sensitivity follows.')

def combine(work,gaps):
    records=[]
    headline={}
    for gap in gaps:
        rows=[scene_scores(work,date,gap) for date in DATES]
        table,positive,shuffled=[np.stack(items) for items in zip(*rows)]
        if gap==GAPS[0]:
            base=table[:,0,0,0,0,0]
            headline.update(primary=cross(base),other_centers=reassignment(base),time_shuffle=cross(shuffled))
            headline['injection']={}
            for i,amp in enumerate(DRAWS):
                x=base.copy()
                x[:,0]=positive[:,i]
                headline['injection'][f'{amp:g}']=cross(x)
        for a,b,c,o,m in np.ndindex(table.shape[1:6]):
            x=table[:,a,b,c,o,m]
            d=cross(x)
            describe=[[u['layout_at_least'],u['depth_at_least'],u['above_spatial_median'],u['score']]
                   for u in d['by_date'].values()]
            records.append(dict(gap_Hz=gap,projection=PROJECT[a][0],mode=MODES[b],wavelength_m=WAVELENGTHS[c],
              orientation=int(o),criterion=METHODS[m],dates=describe,
              layout_at_least_across_dates=d['layout']['others_at_least'],
              depth_at_least_across_dates=d['depth']['others_at_least'],passed=d['passed']))
    assert len(records)==144*len(gaps)
    report=dict(protocol=LOCK,analysis=CHOICES,code=code_hash(),dates=DATES,depths_m=DEPTH,
      interpretation=interpretation(headline,DATES),
      columns=['layout_competitors_at_least','depth_competitors_at_least','marks_above_control_median','mean'],
      families=len(records),passing=[i for i,r in enumerate(records) if r['passed']],headline=headline,details=records)
    label='result' if gaps==GAPS else 'partial_'+str(gaps[0]).replace('.','d')
    write(work/(label+'.json'),report)
    print('families',len(records),'pass',report['passing'])
    if headline:
        print('primary',records[0])
        print('injections',{key:q['passed'] for key,q in headline['injection'].items()})
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--gaps',type=float,choices=GAPS,nargs='+',default=list(GAPS))
    p.add_argument('--available-only',action='store_true',help='Run completed acquisitions only. No joint verdict.')
    a=p.parse_args()
    if a.available_only:
        for gap in a.gaps:
            for date in DATES:
                if (a.work/(sweep.name(date,gap,850)+'_s2.npz')).exists():scene_scores(a.work,date,gap)
    else:combine(a.work,tuple(a.gaps))

if __name__=='__main__':main()
