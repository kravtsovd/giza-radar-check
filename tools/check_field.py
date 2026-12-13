"""Source checks after opening the 80 survey labels, never replacement forecasts.

Plan for the first two exclusions: https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663847012
Additional contrasts, cue categories and label alternatives are exploratory.
The public archaeological scans are linked in the two field reviews.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import spearmanr
from check_survey import SIGNED,DATA,read,digest,verify,METHODS,OFFSETS,shuffles

D=DATA.parent.parent
NOTE='https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663808383'


def source_labels():
    ledger=read(DATA/'key.json')['answers']
    rows={}
    sources={}
    for name,expected,stamp in [('w1',41,'8c09bf2d756e1300aaea66339ca76f1ace392bd7f5b5dfac7ba6665e769174f2'),
                               ('w2',39,'8deedc271e1e887f94d409601a66e16d364ef8728adaae2e809ae5040e5e9d9c')]:
        p=D/(name+'-crosscheck.json')
        study=read(p)
        verify(digest(p)==stamp and len(study['rows'])==expected,'source check')
        sources[p.name]=digest(p)
        for r in study['rows']:
            i=r['id']
            q=ledger[i]
            verify(i not in rows and q['object']==r['shaft'] and q['survey_area']==name.upper(),i)
            verify(q['source']['printed_page']==r['printed_page'],i+' page')
            verify(q['depth_m']==r['reisner_rock_depth_m' if name=='w1' else 'weeks_reported_m'],i+' print')
            if name=='w1':
                verify(q['structure_group']==r['group_id'] and r['key_depth_matches'],i+' group')
                verify(q['plan_mouth_pixel']==r['original_plan']['pick_xy_in_registered_preview'],i+' location')
            else:
                verify(q['structure_group_name']==r['group'],i+' group')
            rows[i]=dict(name=q['object'],group=q['structure_group'],m=q['depth_m'],area=q['survey_area'],
                         cue=r.get('optical',{}).get('cue',''),verdict=r.get('verdict','supports_key'))
    verify(len(rows)==80==len(set(t['name'] for t in rows.values())),'all')
    return sources,rows


def analysis(y,x,group,area,index):
    # exclusions can change the comparator, grouping weights and shuffle strata. Rebuild each within its retained cohort.
    groups=sorted(set(group))
    weight=np.array([1./(len(groups)*sum(group==g)) for g in group])
    comp=np.array([np.median(y[group!=g]) for g in group])
    readings={}
    for key,v in x.items():
        verify(np.isfinite(v).all(),'these estimates must be complete')
        loss=abs(v-y)
        balanced=float(np.sum(weight*loss))
        against=np.sum(abs(y[index]-v)*weight,axis=1)
        fraction=(1+int(np.sum(against<=balanced+1.e-12)))/20000.
        readings[key]=dict(hits=int(np.sum(loss<=3.)),mae=float(loss.mean()),balanced=balanced,
                           rho=float(spearmanr(v,y)[0]),fraction=fraction)
    threshold=.8*float(np.mean(abs(comp-y)))
    cent=readings['center']
    cost=.5*(readings['north']['balanced']+readings['south']['balanced'])
    return dict(models=readings,control_mean=cost,comparator=dict(mae_m=float(np.mean(abs(comp-y))),hits=int(np.sum(abs(comp-y)<=3.))),
                components=dict(direction=cent['rho']>0,restricted=cent['fraction']<.05,
                            beats_displaced=cent['balanced']<cost-1.e-12,half_hits=cent['hits']*2>=len(y),
                            twenty_percent=cent['mae']<=threshold+1.e-12))


def cases(rows):
    choices={}
    names={r['name']:k for k,r in rows.items()}
    four={r['name'] for r in rows.values() if r['verdict']=='exclude'}
    five={r['name'] for r in rows.values() if r['verdict'] in ('exclude','qualified')}
    verify(four=={'G 6031 B','G 6034 H','G 6034 K','G 6034 L'} and five==four|{'G 6023 C'},'exclusions')
    alt={'G 4150 A':7.,'G 4860 A':7.30}
    for label,omit,changes in [('omit_four',four,{}),('omit_five',five,{}),
        ('omit_nine',five|set(alt)|{'G 4250 A','G 4760 A'},{}),('alternative_w1',five,alt),
        ('alternative_with_deeper_void',four,{**alt,'G 6023 C':7.62})]:
        verify(omit<=set(names) and set(changes)<=set(names)-omit,'correct names')
        choices[label]=(sorted(k for k,r in rows.items() if r['name'] not in omit),changes)
    choices['w1']=([k for k in sorted(rows) if rows[k]['area']=='W1'],{})
    choices['w2_strict']=([k for k in sorted(rows) if rows[k]['area']=='W2' and rows[k]['name'] not in five],{})
    choices['dark25']=([k for k in sorted(rows) if rows[k]['cue'].startswith('dark_')],{})
    choices['dark23']=([k for k in sorted(rows) if rows[k]['cue']=='dark_aperture_candidate_nearby'],{})
    return choices


def run():
    sources,rows=source_labels()
    signed={name:read(SIGNED/name/'forecast.json') for name in METHODS}
    maps={name:{place:{r['id']:r['predicted_m']['open'] for r in doc['records'][place]} for place in OFFSETS}
          for name,doc in signed.items()}
    tests={}
    for label,(ids,changes) in cases(rows).items():
        g=np.array([rows[k]['group'] for k in ids])
        area=np.array([rows[k]['area'] for k in ids])
        y=np.array([changes.get(rows[k]['name'],rows[k]['m']) for k in ids])
        assert len(y)>=20 and len(set(g))>=10
        index=shuffles(g,area)
        test=dict(ids=ids,n=len(ids),groups=len(set(g)),changed_values=changes)
        for name in METHODS:
            x={place:np.array([m[k] for k in ids]) for place,m in maps[name].items()}
            test[name]=analysis(y,x,g,area,index)
        tests[label]=test
        print(label,len(ids),len(set(g)),test['original']['models']['center'],test['original']['comparator'],flush=True)
    return dict(notice=NOTE,reviews=sources,tests=tests,
                limitations=['The two reviews compare all printed depths, pages and archaeological names. Which reference surface matters is a separate question.',
                 'A dark mark in the optical image need not be a shaft. Current occupancy, the absolute rock reference and the exact modern coordinates remain unknown.',
                 'These subsets were selected after scoring. They describe sensitivity and cannot pass or replace the original test. Nearby openings are correlated.',
                 'The recorded alternative of 7.62 at G 6023 C includes a deeper irregular cavity of unresolved origin. It is a stress test only.'])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    result=run()
    if args.out:
        with args.out.open('x') as f:f.write(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
        print(digest(args.out))

