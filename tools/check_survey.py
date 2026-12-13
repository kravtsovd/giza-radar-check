"""Rebuild the second shaft trial from the six score cubes, with no SAR products.

Inputs and timestamp record: https://github.com/kravtsovd/giza-radar-check/issues/2
Independently reconstruct each discrete forecast before reading survey depths.
The images and the alignment of the survey plans are outside this check.
"""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]/'data'
SIGNED=ROOT/'signed'/'validation'
DATA=ROOT/'evidence'/'validation'
DATES=['20240916','20241004','20250602']
METHODS=['original','finer']
OFFSETS=['center','north','south']


def read(path):
    return json.loads(path.read_bytes())


def verify(test, tag):
    if not test:
        raise ValueError(str(tag))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rebuild(method,stamp,ids,groups):
    folder=DATA/method
    original=SIGNED/method
    forecast=original/'forecast.json'
    audit=original/'forecast_audit.json'
    verify(digest(forecast)==stamp['forecast'] and digest(audit)==stamp['audit'],method+' seals')
    doc=read(forecast)
    for k,v in doc['field'].items():
        verify(k in {'targets.json','key.json'} and digest(DATA/k)==v,k)
    verify(doc['model']=='open' and doc['dates']==DATES,'held-out protocol')
    arrays={}
    for day in DATES:
        evidence=folder/(day+'_profiles.npz')
        verify(digest(evidence)==evidence.with_suffix('.sha256').read_text().split()[0],day)
        with np.load(evidence,allow_pickle=False) as z:
            arrays[day]={k:z[k] for k in z.files if k!='signature' and not k.endswith('_err')}
    seen=0
    for name in OFFSETS:
        keys={k[len(name)+1:] for k in arrays[DATES[0]] if k.startswith(name+'_')}
        verify(len(keys)==9,keys)
        curves={}
        for rule in sorted(keys):
            stack=np.stack([arrays[d][name+'_'+rule] for d in DATES])
            verify(stack.shape==(3,80,200) and np.isfinite(stack).all(),name+' '+rule)
            maxima=stack.max(2)
            for a in range(3):
                for b in range(80):
                    stack[a,b]=stack[a,b]/maxima[a,b] if maxima[a,b]>0 else 0.
            curves[rule]=np.sort(stack,axis=0)[1]
            if rule=='primary':
                curves.update(zip(DATES,stack))
                adjusted=[]
                for j,g in enumerate(groups):
                    other=np.median(stack[:,groups!=g],axis=1)
                    adjusted.append(np.maximum(0,np.sort(stack[:,j]-other,axis=0)[1]))
                curves['without_shared_profile']=np.stack(adjusted)
        verify(len(curves)==13 and [x['id'] for x in doc['records'][name]]==ids,name)
        for i,row in enumerate(doc['records'][name]):
            for rule,values in curves.items():
                x=values[i]
                tied=np.flatnonzero(x==x.max())
                expected=None if x.max()<=0 else float(tied[(len(tied)-1)//2]+1)/4.
                verify(expected==row['predicted_m'][rule],(name,method,rule,i))
                seen+=1
    verify(seen==3120,'three sites and thirteen models')
    print(method,seen,'entries checked against the original dated forecast.')
    return doc


def shuffles(groups,areas):
    # preserve RNG order even in size-one strata.
    cells=defaultdict(list)
    for g in sorted(set(groups)):
        members=np.where(groups==g)[0]
        verify(len(set(areas[members]))==1,g)
        cells[(areas[members[0]],len(members))].append(members)
    rng=np.random.default_rng(121226)
    order=sorted(cells)
    result=np.empty((19999,len(groups)),int)
    for dest in result:
        for key in order:
            cell=cells[key]
            which=rng.permutation(len(cell))
            for i,source in enumerate(which):
                dest[cell[i]]=rng.permutation(cell[source])
    verify(np.all(np.sort(result,axis=1)==np.arange(len(groups))) and np.all(areas[result]==areas),'permutations')
    return result

def compare(name,doc,groups,y,index):
    result=read(SIGNED/name/'score.json')
    verify(result['forecast']==digest(SIGNED/name/'forecast.json'),name+' result')
    weight=np.array([1./(len(set(groups))*np.count_nonzero(groups==g)) for g in groups])
    def near(x,v):
        verify(abs(float(x)-float(v))<1.e-10,(x,v))
    benchmark=np.array([np.median(y[groups!=g]) for g in groups])
    base=abs(benchmark-y).mean()
    near(base,result['baseline']['mae_m'])
    def values(site,model):
        data=[r['predicted_m'][model] for r in doc['records'][site]]
        return np.array([25. if x is None else x for x in data]),np.array([x is not None for x in data])
    imposed=np.array([v['injected_m'] for v in doc['records']['center']])
    code,valid=values('center','injected')
    catches=int(np.sum((abs(code-imposed)<=3.)&valid))
    verify(catches==result['software_check']['hits']['3'],'software')
    losses=[]
    for site in OFFSETS:
        x,valid=values(site,'open')
        loss=abs(y-x)
        count=int(np.sum(valid&(loss<=3.)))
        average=float(loss.mean())
        balanced=float(np.dot(loss,weight))
        losses.append(balanced)
        rho=float(spearmanr(x,y)[0])
        published=result[site]
        near(average,published['mae_m'])
        near(balanced,published['group_balanced_mae_m'])
        near(rho,published['spearman'])
        verify(count==published['hits']['3'],site)
        if site=='center':
            alternative=(abs(y[index]-x)*weight).sum(1)
            rank=(1+np.sum(alternative<=balanced+1.e-12))/20000.
            near(rank,result['restricted']['fraction'])
            order=rho>0 and rank<.05
            calibrated=count*2>=len(y) and average<=.8*base+1.e-12
    control=(losses[1]+losses[2])/2
    near(control,result['shifted_mean_balanced_mae_m'])
    ready=catches>=64 and len(set(groups))>=10
    won=bool(order and losses[0]<control-1.e-12)
    for k,test in [('association',won),('useful_metres',won and calibrated)]:
        expected=('replicated' if k=='association' else 'passed') if test else 'failed'
        verify(result['decision'][k]==(expected if ready else 'inconclusive'),k)
    print(name,dict(group_balanced_mae_m=losses,baseline_mae_m=base,restricted=rank,
                    software=catches,decision=result['decision']['association']))


def main():
    seals=read(SIGNED/'seals.json')
    sites=sorted(read(DATA/'targets.json')['targets'],key=lambda t:t['id'])
    ids=[r['id'] for r in sites]
    groups=np.array([r['building_group'] for r in sites])
    verify(len(seals)==2 and seals[0]['forecast']!=seals[1]['forecast'],'two distinct commitments')
    verify(len(set(ids))==80 and len(set(groups))==53,'cohort')
    forecasts=[rebuild(k,s,ids,groups) for k,s in zip(METHODS,seals)]
    truth=read(DATA/'key.json')
    verify(truth['target_file_sha256']==digest(DATA/'targets.json'),'survey')
    answers=[truth['answers'][i] for i in ids]
    verify([a['structure_group'] for a in answers]==groups.tolist(),'groups')
    y=np.array([float(a['depth_m']) for a in answers])
    area=np.array([a['survey_area'].strip() for a in answers])
    index=shuffles(groups,area)
    for label,doc in zip(METHODS,forecasts):
        compare(label,doc,groups,y,index)


if __name__=='__main__':
    main()

