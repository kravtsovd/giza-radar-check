"""Judge the fixed secondary method against the same targets as the original.

See precision_plan.json for the public rule. The addendum uses a stricter
two-method rank for any claim after comparing the results. The original
verdict in the primary folder is never replaced by this program.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import judge
import refine
from sites import digest, field, require, load, locked, fixed_json, ROOT, DATES, SITES
from evaluate import group_rows, rho


def receipt(folder, targets):
    # verify the context search and both forecast digests before opening answers.
    require(judge.code()==refine.EXT['code_sha256'], 'Original code changed')
    require(locked(ROOT,'judge_precision.sha256')==digest(Path(__file__)), 'Secondary judge changed')
    require(locked(ROOT,'refine.sha256')==digest(ROOT/'refine.py'), 'Secondary wrapper changed')
    lib=ROOT.parent/'osiris'
    require(locked(lib,'precision.sha256')==digest(Path(refine.precision.__file__)), 'Tracker changed')
    h=locked(folder,'forecast.sha256')
    data=load(folder/'forecast.json')
    require(h==digest(folder/'forecast.json') and data['code']==refine.code_id(), 'Forecast or code changed')
    require(data['protocol']==judge.DESIGN and data['refinement']==refine.ADDENDUM, 'Plan changed')
    require(data['implementation']==judge.METHOD and data['model']=='open', 'Wrong estimator')
    require(data['field']==field() and field()['targets.json']==digest(targets), 'Wrong field data')
    require(data['dates']==list(DATES) and set(data['records'])==set(SITES), 'Forecast coverage')
    rows=refine.roster(targets)
    for date in DATES:
        path=folder/date/'audit.json'
        q=load(path)
        require(data['measurement_audits'][date]==digest(path) and q['files_verified'], 'Source receipt')
        require(q['n']==len(rows) and q['measurements']==len(rows)*105, 'Missing sample')
        require(q['grid_checks']>0 and q['grid_disagreements']==q['context_disagreements']==0, 'Tracker check')
        require(q['context_px']==q['core_px']==.0001, 'Inexact registration')
    return h,rows,data


def paired(before,after):
    a,b=before['rows'],after['rows']
    require([(r['id'],r['group'],r['area'],r['measured_m']) for r in a]==
            [(r['id'],r['group'],r['area'],r['measured_m']) for r in b], 'Paired comparison required')
    idx=group_rows(np.asarray([r['group'] for r in a]))
    cols={}
    for site in SITES:
        x,y=[[r['estimates_m'][site] for r in rows] for rows in [a,b]]
        pred=np.array([[25. if t is None else t for t in arm] for arm in [x,y]])
        delta=abs(pred[1]-pred[0])
        cols[site]=dict(changed=sum(u!=v for u,v in zip(x,y)), n=len(a), shift_over_3m=int((delta>3.).sum()),
                        median_shift_m=float(np.median(delta)), mean_shift_m=float(delta.mean()), max_shift_m=float(delta.max()),
                        rank_agreement=rho(*pred), missing=[z.count(None) for z in [x,y]])
    gain=np.array([u['evaluated_loss_m']-v['evaluated_loss_m'] for u,v in zip(a,b)])
    gains=np.array([gain[ix].mean() for ix in idx])
    lower=int(np.sum(gains>judge.TOL))
    higher=int(np.sum(gains < -judge.TOL))
    ties=len(idx)-lower-higher
    joint={}
    for case,doc in [('original',before),('refined',after)]:
        r=doc['restricted']['fraction']
        aok=doc['decision']['association']=='replicated'
        joint[case]=dict(restricted=r, below_two_choice_cut=r<.025,
                         qualifies_after_two_choices=aok and r<.025,
                         useful_after_two_choices=doc['decision']['useful_metres']=='passed' and r<.025)
    return dict(shifts=cols,buildings=len(idx),lower_loss=lower,tied_loss=ties,higher_loss=higher,
                building_fractions=dict(lower=lower/len(idx),same=ties/len(idx),higher=higher/len(idx)),
                balanced_gain_m=float(gains.mean()), raw_gain_m=float(gain.mean()), two_method_rule=joint)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True)
    p.add_argument('--key',type=Path,required=True)
    p.add_argument('--forecast-sha256',required=True)
    p.add_argument('--original-sha256',required=True)
    a=p.parse_args()
    h,rows,data=receipt(a.work,a.targets)
    ref,base_rows,base=judge.receipt(a.original,a.targets)
    require(h==a.forecast_sha256 and ref==a.original_sha256 and h!=ref, 'Two distinct published hashes required')
    require(rows==base_rows and data['field']==base['field'], 'Populations differ')
    require(data['field']['key.json']==digest(a.key), 'Changed answer file')
    key=load(a.key)
    require(key['target_file_sha256']==digest(a.targets), 'Wrong coordinates')
    old=load(a.original/'score.json')
    require(old['forecast']==ref and old['judge']==digest(ROOT/'judge.py'), 'Wrong original result')
    again=json.loads(json.dumps(judge.compare(rows,base,key),allow_nan=False))
    require(all(old[k]==v for k,v in again.items()), 'Inconsistent original score')
    score=judge.compare(rows,data,key)
    result=dict(protocol=judge.DESIGN, refinement=refine.ADDENDUM, method=data['code'],
                judge=digest(Path(__file__)), forecast=h, field=data['field'], **score)
    comparison=paired(old,result)
    checksum=fixed_json(a.work/'score.json',result)
    print('SCORE',checksum,score['decision'])
    comp=fixed_json(a.work/'comparison.json',dict(primary=digest(a.original/'score.json'), secondary=checksum,
                                                 **comparison))
    print('PAIRED',comp,comparison['two_method_rule'])


if __name__=='__main__':
    main()

