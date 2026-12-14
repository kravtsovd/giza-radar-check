"""Source trace and optical retest for issues 1, 2 and 25.
The sealed study results are never overwritten. Acquisition files stay with the providers.
See optical_plan.json and optical_sites.json for the scope and every decision about placement.
"""
from pathlib import Path
import argparse, hashlib, json, os
import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
PLAN=HERE/'optical_plan.json'
CHECK='a966ce4da2f0ffc82952553cb744e02b2fda6b2b81bfc81abeb3b98a3a9e9e33'
LABELS=['first','second','main','supplement']
SUBSETS=['R','V','FB','S']
CASES=['pick2025','pick2024','matched']
SITES=['center','north','south']


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):
    return json.loads(p.read_text())


def write(p,v):
    a=p.with_suffix('.pend')
    a.write_text(json.dumps(v,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
    os.replace(a,p)


def member(shaft):
    return next(k for k,series in zip(LABELS,SUBSETS) if shaft['field'] in series)


def compare(obs,y):
    v=np.array([x if x is not None else 25. for x in obs],float)
    e=abs(v-y)
    hits=(e<=3.+1.e-10)&np.array([x is not None for x in obs])
    return dict(n=len(y),mae_m=e.mean(),hits=hits.sum(),median_error_m=np.median(e),
                nulls=sum(x is None for x in obs),rho=spearmanr(v,y).statistic if np.ptp(v)>0 and np.ptp(y)>0 else None)


def permutation(rows,obs,y):
    rng=np.random.default_rng(131225)
    v=np.array([x if x is not None else 25. for x in obs],float)
    g=np.asarray([r['field'] for r in rows])
    draws=19999
    q=np.empty((draws,len(rows)))
    for source in sorted(set(g)):
        ix=np.flatnonzero(g==source)
        q[:,ix]=rng.permuted(np.broadcast_to(y[ix],(draws,len(ix))),axis=1)
    e=np.abs(q-v).mean(1)
    actual=np.abs(y-v).mean()
    n=np.sum(e<=actual+1.e-12)
    return dict(better_or_equal=n,fraction=(n+1)/(draws+1),count=draws,median_mae=np.median(e),seed=131225,
                draw_order='Roster order within each source. Ascending source ID. Generate 19999 permutations before moving to next source.')


def reference(folders):
    # keep the separate mouth-to-floor group even when buildings cross study pools.
    output={}
    roster=load(HERE/'optical_sites.json')['records']
    for label,d in zip(LABELS,folders):
        score=load(d/'score.json')
        truth={r['id']:r for r in score.get('rows',score.get('records'))}
        pred=load(d/'forecast.json')['records']
        if label=='first':pred={'center':pred}
        estimates={s:{r['id']:r['predicted_m']['open'] for r in a} for s,a in pred.items()}
        members=[s for s in roster if member(s)==label]
        assert sorted(r['id'] for r in members)==sorted(truth)
        groups={k:r.get('group',r.get('building_group')) for k,r in truth.items()}
        assert None not in groups.values()
        for r in members:
            k=r['id']
            assert k not in output
            med=np.median([s['measured_m'] for j,s in truth.items() if groups[j]!=groups[k]])
            output[k]=dict(id=k,field=r['field'],index=r['index'],grade=r['grade'],cohort=label,
                   measured_m=truth[k]['measured_m'],median_m=med,group=groups[k],open_m={s:a[k] for s,a in estimates.items()})
    return list(output.values())


def baseline(data):
    out={}
    for label in LABELS+['all']:
        rows=[r for r in data if r['cohort']==label or label=='all']
        table={}
        for grade in sorted({r['grade'] for r in rows})+['combined']:
            subset=[r for r in rows if grade in [r['grade'],'combined']]
            y=np.array([r['measured_m'] for r in subset])
            cols={s:compare([r['open_m'][s] for r in subset],y) for s in SITES if all(s in r['open_m'] for r in subset)}
            cols['other_buildings']=compare([r['median_m'] for r in subset],y)
            table[grade]=cols
        out[label]=table
    return out


def result(truth,pred):
    by_id={r['id']:r for r in truth}
    rows=[by_id[k['id']] for k in load(PLAN)['selections']]
    assert len(set((r['cohort'],r['group']) for r in rows))==len(rows)==25
    assert set(r['id'] for r in truth if r['grade']=='repeatable_exposed_aperture_candidate')==set(k['id'] for k in rows)
    y=np.array([r['measured_m'] for r in rows])
    med=np.array([np.median(np.delete(y,i)) for i in range(len(y))])
    out=dict(loaded_records=len(truth),visibility=baseline(truth),proposal_sha256=CHECK,
             selected=dict(ids=[r['id'] for r in rows],measured_m=y,sample_median=compare(med,y),
                           source_median=compare([r['median_m'] for r in rows],y),other_open=compare([r['open_m']['center'] for r in rows],y)))
    if not pred:return out
    answer={}
    for case in CASES:
        forecasts=pred[case]
        reports={}
        for site in SITES:
            assert [r['id'] for r in forecasts[site]]==out['selected']['ids']
            scores=[r['open_m'] for r in forecasts[site]]
            result=compare(scores,y)
            result['injection_checks']=sum(r['injected_peak'] is not None and abs(r['injected_peak']-r['injected_target'])<=3 for r in forecasts[site])
            result['permutation']=permutation(rows,scores,y)
            result['by_source']={}
            for field_name in sorted({r['field'] for r in rows}):
                idx=[i for i,r in enumerate(rows) if r['field']==field_name]
                result['by_source'][field_name]=compare([scores[i] for i in idx],y[idx])
            reports[site]=result
        q=reports['center']
        decoy=.5*(reports['north']['mae_m']+reports['south']['mae_m'])
        qa=q['injection_checks']>=20
        valid=qa and q['hits']>=13 and q['mae_m']<=.8*out['selected']['sample_median']['mae_m'] and q['rho'] is not None and q['rho']>0 and q['mae_m']<decoy and q['permutation']['fraction']<.05
        reports.update(mean_decoy_mae_m=decoy,quality=qa,passes=bool(valid),status='primary' if case==CASES[0] else 'sensitivity')
        answer[case]=reports
    out['readings']=answer
    return out


def instrument(root,heights,d,mode,inspect):
    import core
    import forecast
    import sites
    choices=load(PLAN)['selections']
    rows=[dict(id=r['id'],building_group=r['ref'],horizontal_uncertainty_m=r['horizontal_uncertainty_m'],**r[mode]) for r in choices]
    levels,parts,p=sites.footprint(rows,heights)
    assert p.shape==(25*3*35,3)
    sign=sites.fixed_json(d/'positions.json',dict(plan=CHECK,measurements=sites.code_id(),mode=mode,roster=rows,
                                terrain_lat_lon_hae=levels,dsm_geoid=parts))
    profiles={}
    checks={}
    for date in sites.DATES:
        if inspect:
            with sites.scene(root,date,verify=False) as sc:
                geom=sites.locate.mapping(sc,p)
                print(mode,date,len(p),len(np.unique(geom['pts'],axis=0)))
                continue
        with forecast.roster_binding(sign):
            tag=sites.measure(argparse.Namespace(root=root,work=d),date,rows,p)
        checks[date]=load(d/date/'audit.json')
        a=checks[date]
        assert a['measurements']==2625 and a['grid_disagreements']==0 and a['files_verified'] and a['n']==25
        profiles[date]=sites.compute(d,rows,date,tag)
    return rows,profiles,checks


def remeasure(a):
    import core
    import sites
    all_profiles={}
    checks={}
    forecasts={}
    for mode in CASES[:2]:
        if mode not in a.modes:continue
        d=a.work/mode
        d.mkdir(parents=True,exist_ok=True)
        rows,all_profiles[mode],checks[mode]=instrument(a.root,a.heights,d,mode,a.inspect)
        if a.inspect:continue
        forecasts[mode]=compute(rows,all_profiles[mode])
        sites.fixed_json(d/'peaks.json',forecasts[mode])
    if a.inspect or len(all_profiles)!=2:return
    hybrid={date:all_profiles['pick'+date[:4]][date] for date in sites.DATES}
    forecasts['matched']=compute(rows,hybrid)
    sites.fixed_json(a.work/'optical_peaks.json',dict(plan=CHECK,measurements=checks,forecasts=forecasts))


def compute(rows,data):
    import sites
    output={}
    for s in SITES:
        profiles={date:v[s] for date,v in data.items()}
        samples=sites.combine(rows,profiles)
        output[s]=[dict(id=r['id'],open_m=r['predicted_m']['open'],injected_peak=r['predicted_m']['injected'],
                       injected_target=sites.predict.TUNE[i%4]) for i,r in enumerate(samples)]
    return output


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--folders',nargs=4,type=Path)
    parser.add_argument('--peaks',type=Path)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--heights',type=Path)
    parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--modes',nargs='+',choices=CASES[:2],default=CASES[:2])
    a=parser.parse_args()
    assert digest(PLAN)==CHECK
    a.work.mkdir(parents=True,exist_ok=True)
    if a.root:
        assert not a.folders and not a.reference and not a.peaks
        remeasure(a)
    else:
        assert bool(a.folders)!=bool(a.reference)
        if a.folders:
            data=reference(a.folders)
            write(a.work/'optical_ledger.json',data)
        else:data=load(a.reference)
        assert len(data)==193
        snapshots=load(a.peaks) if a.peaks else None
        if snapshots:assert snapshots['plan']==CHECK
        r=result(data,snapshots['forecasts'] if snapshots else None)
        write(a.work/('optical_read.json' if snapshots else 'optical_first.json'),r)
        print('original',r['selected']['other_open'])
        print('within subset',r['selected']['sample_median'])
        for case,v in r.get('readings',{}).items():
            q=v['center']
            print(case,q['hits'],q['mae_m'],q['rho'],q['permutation']['fraction'],v['mean_decoy_mae_m'],v['passes'])

