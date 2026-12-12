"""Audit the forecast without field answers. This code does not choose new scores."""
import argparse
from pathlib import Path
import numpy as np
from evaluate import load, digest, locked, require, HERE, DATES

PREDICTOR="f2a20da6c7e3bc162fe638d9cdff9879893218f1a9806a24da74087e267d972a"
EVALUATOR="ad8d6f3d2b4714ab0a63399cb0348cf18fcae5014fc15a7b864a1b7c3b294df2"
STUDY="fb1ee34c7cbff990f4ea2ae90d50c7d6b6122bfbf1254025a663d259b747eaa4"
TOLERANCE="83bbff58b6d6efc103eefc9f7c88acf47d95b71a1f317eea37d1d6d94d8dcd2b"

def audit(d,targets):
    from predict import code_hash, identity, hashes
    require(locked(HERE,'protocol.sha256')==STUDY,'Study changed')
    require(locked(HERE,'location_sensitivity.sha256')==TOLERANCE,'Addendum changed')
    require(locked(HERE,'evaluate.sha256')==EVALUATOR,'Evaluator changed')
    require(PREDICTOR==code_hash(),'Forecast code changed')
    require(digest(targets)==hashes()['targets.json'],'Coordinate file changed')
    identities=sorted(i['id'] for i in load(targets)['targets'])
    require(len(identities)==len(set(identities))==30,'Roster changed')
    seal=locked(d,'forecast.sha256')
    doc=load(d/'forecast.json')
    require(doc['dates']==list(DATES),'Product sequence changed')
    require(doc['field_sha256']==hashes() and doc['protocol_sha256']==STUDY and
            doc['code_sha256']==PREDICTOR and doc['sensitivity_sha256']==TOLERANCE,'Provenance mismatch')
    require([q['id'] for q in doc['records']]==identities,'Identifiers changed')
    z=np.arange(.25,50.01,.25)
    counts=[]
    signals=[]
    for date in DATES:
        measure=load(d/date/'measurements.json')
        require(measure['input_files_verified'] and measure['protocol']==STUDY and
           measure['digest']==identity() and measure['anonymous_input']==digest(targets),'Wrong source')
        require(measure['grid_checks']>0 and measure['grid_disagreements']==0,'Grid error')
        counts.append(measure['grid_checks'])
        with np.load(d/(date+'.npz'),allow_pickle=False) as data:
            require(str(data['digest'])==identity() and data['ids'].tolist()==identities,'Measurement cache')
            raw=data['raw']
            require(raw.shape[:2]==(30,35) and np.isfinite(raw).all(),'Measurement missing')
        with np.load(d/(date+'_profiles.npz'),allow_pickle=False) as data:
            require(str(data['key'])==PREDICTOR and data['ids'].tolist()==identities,'Profile cache')
            p=data['primary']
            require(p.shape==(30,len(z)) and (p>=0).all() and np.isfinite(p).all(),'Invalid profile')
            signals.append(p/np.where(p.max(1,keepdims=True)==0,1,p.max(1,keepdims=True)))
    independent=np.sort(np.stack(signals),axis=0)[1]
    with np.load(d/'profiles.npz',allow_pickle=False) as data:
        np.testing.assert_array_equal(data['z'],z)
        np.testing.assert_array_equal(data['primary'],independent)
        names=sorted(set(data.files)-{'z'})
        for i,x in enumerate(doc['records']):
            require(sorted(x['predicted_m'].keys())==names,'Missing forecast variant')
            for k in names:
                row=data[k][i]
                require(np.isfinite(row).all(),'Nonfinite profile')
                tied=z[row==max(row)]
                v=tied[int(np.floor(.5*(len(tied)-1)))] if max(row)>0 else None
                require(x['predicted_m'][k]==v,'Peak mismatch '+k)
    print('PASS',seal,len(identities),len(names),counts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True)
    args=p.parse_args()
    audit(args.work,args.targets)
