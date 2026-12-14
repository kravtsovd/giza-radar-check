"""Recreate trial two before scoring any new targets. Uses the archived number arrays.
Source https://github.com/kravtsovd/giza-radar-check/issues/2
"""
from pathlib import Path
import argparse
import numpy as np
import forecast as f
import score
from core import load,digest,train


def verify(args):
    # the old labels enter this regression only, never third-trial estimates.
    old=args.old
    expected=load(old/'score.json')
    reference=load(old/'forecast.json')
    assert digest(old/'forecast.json')==expected['forecast']
    assert reference['code']==f.s.code_id()
    rows=f.s.roster(args.targets)
    labels=load(args.training[1])['answers']
    profiles={}
    for d in reference['dates']:
        path=old/(d+'_profiles.npz')
        sig=f.s.locked(old,d+'_profiles.sha256')
        assert digest(path)==sig
        with np.load(path,allow_pickle=False) as arrays:
            profiles[d]={s:{k:arrays[s+'_'+k] for k in f.s.predict.CASES} for s in f.s.SITES}
    p=train(args.training)
    curves=f.freeze(rows,profiles,p)
    assert curves['records']==reference['records']
    data=score.individual(rows,curves,{k:float(v['depth_m']) for k,v in labels.items()})
    for r in data:
        r['area']=labels[r['id']]['survey_area']
    now=score.summary(data)
    for k in ('decision','n','buildings','out_of_grid','restricted','software_check','baseline'):
        assert now[k]==expected[k],k
    for site in f.s.SITES:
        assert all(v==expected[site][k] for k,v in now[site].items()),site
    assert abs(now['shifted_mean_balanced_mae_m']-expected['shifted_mean_balanced_mae_m'])<1.e-12
    for k,metrics in now['other_variants'].items():
        assert all(expected['other_variants'][k][t]==v for t,v in metrics.items()),k
    print('Previous predictions matched',len(data),len(f.s.SITES),len(now['other_variants']))
    print('Prior median',f.c.lower(p),'Double CRPS checks',4*len(data))
    print('Prior decision matched',now['restricted']['fraction'],now['center']['mae_m'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,nargs=2,required=True)
    p.add_argument('--targets',type=Path,required=True)
    p.add_argument('--old',type=Path,required=True)
    verify(p.parse_args())

