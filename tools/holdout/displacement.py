"""East-west registration checks after the forecasts in issues 1, 2 and 25.
Sources and scope in displacement_plan.json. Use the four original study
folders in order, holding YYYYMMDD.npz, YYYYMMDD_profiles.npz, forecast
and score. Re-run with --picks on the released tables to check scoring.
"""
from pathlib import Path
from itertools import product
import json, argparse, hashlib, os
import numpy as np

HERE=Path(__file__).resolve().parent
PLAN=HERE/'displacement_plan.json'
CHECK='a2bd681bc4b639e84da41d18d569e026c60ef3fd2ebc9eed1dd56381042ed9a6'
TAGS=['first','second','main','supplement']
DATES=['20240916','20241004','20250602']
EAST=sorted(range(-5,6),key=lambda i:(abs(i),i))
GRID=.25*np.arange(1,201)
SITES=['center','north','south']
SIZES=[30,80,55,28]

def sha(p):
    with p.open('rb') as fh:
        return hashlib.file_digest(fh,'sha256').hexdigest()

def load(p):
    return json.loads(p.read_text())

def save(p,q):
    tmp=p.with_suffix('.pending.json')
    tmp.write_text(json.dumps(q,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
    os.replace(tmp,p)

def curves(q,dates,d,ix):
    # keeping the references fixed makes all eleven windows available from one fit.
    import core
    import sites
    from predict import fit,profile,focus,normalize
    assert list(sites.DATES)==dates and np.array_equal(sites.Z,GRID)
    samples=[]
    for date in dates:
        f=d/(date+'.npz')
        dest=q/(TAGS[ix]+'_'+date+'.npz')
        src=sha(f)
        m=d/(date+'_profiles.npz')
        tag=sha(m)
        key=hashlib.sha256((CHECK+sha(Path(__file__))+src+tag+sites.predict.code_hash()).encode()).hexdigest()
        if dest.exists():
            with np.load(dest,allow_pickle=False) as old:
                assert str(old['run'])==key
                a=old['curves']
                ids=old['ids']
        else:
            with np.load(f,allow_pickle=False) as data:
                y=data['raw']
                s=data['scale']
                sp=data['spacing']
                dt=float(data['dt'])
                ids=data['ids']
            if ix==0:
                y=y[None,:]
                s=s[None,:]
            n,k=y.shape[:2]
            assert k==SIZES[ix] and n==(1 if ix==0 else 3)
            assert y.shape[2:]==(35,1701,5)
            a=np.empty((n,k,11,200))
            for i in range(n):
                for j in range(k):
                    x=focus.correct(dict(raw=y[i,j],spacing=sp))
                    tile=fit(x,s[i,j,:15],dt,positions=())[0]['open'].astype(float)
                    for order,shift in enumerate(EAST):
                        a[i,j,order]=profile(tile[5+shift:10+shift].mean(0))
                    if (j+1)%10==0 or j==k-1:print('fit',TAGS[ix],date,i,j+1,flush=True)
            del y
            a=normalize(a)
            assert np.isfinite(a).all()
            tmp=dest.with_suffix('.pending.npz')
            np.savez_compressed(tmp,run=key,ids=ids,curves=a)
            os.replace(tmp,dest)
        with np.load(m,allow_pickle=False) as ref:
            for j in range(a.shape[0]):
                old=ref[('' if ix==0 else SITES[j]+'_')+'open']
                assert np.array_equal(a[j,:,0],normalize(old)), 'Saved center profile mismatch'
        if samples:assert keys==ids.tolist()
        keys=ids.tolist()
        samples.append(a)
    return keys,np.stack(samples)

def peaks(x):
    # Missing estimates use the sentinel zero outside the positive depth grid.
    top=x.max(axis=-1)
    tying=x==top[...,None]
    goal=(tying.sum(-1)+1)//2
    winner=(tying.cumsum(axis=-1,dtype=np.int16)==goal[...,None]).argmax(-1)+1
    return np.where(top>0,winner,0)

def extract(q,folders):
    results={}
    configs=list(product(range(11),repeat=3))
    a,b,c=np.asarray(configs).T
    shared=[configs.index((j,j,j)) for j in range(11)]
    for i,d in enumerate(folders):
        f=load(d/'forecast.json')['records']
        if i==0:f={'center':f}
        lookup=load(d/'score.json')
        truth={r['id']:r for r in lookup['records' if i==0 else 'rows']}
        keys,arrays=curves(q,DATES,d,i)
        assert len(truth)==SIZES[i] and sorted(keys)==sorted(truth)
        out=[]
        for j,k in enumerate(keys):
            r=truth[k]
            row=dict(id=k,group=r.get('group',r.get('building_group')),area=r.get('area',TAGS[i]),measured_m=float(r['measured_m']))
            for u in range(arrays.shape[1]):
                site=SITES[u]
                dates=arrays[:,u,j]
                together=np.median(dates,axis=0)
                all_curves=np.median(np.stack((dates[0,a],dates[1,b],dates[2,c])),axis=0)
                all_peaks=peaks(all_curves)
                assert np.array_equal(peaks(together),all_peaks[shared])
                assert np.array_equal(together,all_curves[shared])
                assert f[site][j]['id']==k and all_peaks[0]==4*(f[site][j]['predicted_m']['open'] or 0.)
                row[site]=dict(steps=all_peaks,strongest=int(together.max(1).argmax()),
                            median_step=int(peaks(np.median(together,axis=0))))
            out.append(row)
        results[TAGS[i]]=out
        save(q/(TAGS[i]+'_picks.json'),out)
    return dict(plan=CHECK,east_m=EAST,units='Step of .25 m. Zero denotes no prediction. Three dates in order, last index runs fastest.',dates=DATES,sets=results)

def loss(truth,prediction):
    return np.where(prediction==0,25.,np.abs(truth-prediction))

def prepare(data,site):
    n=len(data)
    g=np.array([r['group'] for r in data])
    t=np.array([r['measured_m'] for r in data])
    assert len(set(g))>1 and t.shape==(n,)
    samples=np.array([r[site]['steps'] for r in data],int)
    assert samples.shape==(n,1331) and samples.min()>=0 and samples.max()<=200
    common=samples[:,::133]
    assert common.shape[1]==11
    given=np.array([r[site]['strongest'] for r in data])
    selected=common[np.arange(n),given]
    typical=np.array([r[site]['median_step'] for r in data])
    median=np.array([np.median(t[g!=x]) for x in g])
    return g,t,median,.25*samples,.25*common,.25*selected,.25*typical

def metrics(g,err):
    w=np.array([1/(len(set(g))*(g==x).sum()) for x in g])
    return dict(n=len(g),hits=int((err<=3.+1e-10).sum()),mae=err.mean(),balanced=w@err)

def minimum(table):
    return int(np.flatnonzero(table<=np.min(table)+1e-10)[0])

def possible(g,errors):
    z=np.arange(len(g))
    share=minimum(errors.mean(0))
    wins=(errors<=3.+1e-10)
    per_group=np.empty(len(g),int)
    best_hits=0
    for k in sorted(set(g)):
        m=g==k
        per_group[m]=minimum(errors[m].mean(0))
        best_hits+=wins[m].sum(0).max()
    both=errors[z,per_group]
    return dict(fixed=dict(**metrics(g,errors[:,share]),choice=share,most_hits=wins.sum(0).max()),
                group=dict(**metrics(g,both),most_hits=best_hits),
                mouth=dict(**metrics(g,errors.min(1)),most_hits=wins.any(1).sum()))

def analyze(p):
    assert sha(PLAN)==p['plan']==CHECK and p['dates']==DATES and p['east_m']==EAST
    data=p['sets']
    assert list(data)==TAGS and list(map(len,data.values()))==SIZES
    g,t,_,_,first,_,_=prepare(data['first'],'center')
    chosen=minimum(loss(t[:,None],first).mean(0))
    out=dict(plan=CHECK,learned_offset_m=EAST[chosen],offset_m=EAST,summary={},qa={})
    tested=0
    missing=0
    for tag,rows in data.items():
        result={}
        for site in SITES[:1 if tag=='first' else 3]:
            groups,truth,med,full,shared,strongest,typical=prepare(rows,site)
            tested+=len(rows)
            missing+=int((full==0).sum())
            scores={k:metrics(groups,loss(truth,x)) for k,x in
                    dict(original=shared[:,0],learned=shared[:,chosen],strongest=strongest,
                         median_curve=typical,other_median=med).items()}
            scores['displacements']=[dict(east_m=m,**metrics(groups,loss(truth,shared[:,i]))) for i,m in enumerate(EAST)]
            for name,candidates in [('shared',shared),('independent',full)]:
                err=loss(truth[:,None],candidates)
                o=possible(groups,err)
                j=o['fixed']['choice']
                o['fixed']['shift']=EAST[j] if name=='shared' else [EAST[j//121],EAST[j//11%11],EAST[j%11]]
                o['n_missing']=int((candidates==0).sum())
                o['possible_depth_range_m']=np.percentile(np.ptp(candidates,axis=1),[0,50,100])
                o['median_diversity']=np.median([len(np.unique(v[v>0])) for v in candidates])
                o['within_three_per_shaft_median']=np.median((err<=3+1e-10).sum(1))
                o['max_hit_count_per_shaft']=(err<=3+1e-10).sum(1).max()
                o['hit_centroid']=np.mean(err<=3+1e-10)
                o['median_grid_minmax_m']=np.median(np.stack([candidates.min(1),candidates.max(1)]),axis=1)
                scores[name]=o
            result[site]=scores
        out['summary'][tag]=result
    out['qa']=dict(sites=tested,configurations=tested*1331,abstentions=missing)
    assert tested==30+3*(80+55+28)
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--folders',type=Path,nargs=4)
    group.add_argument('--picks',type=Path)
    args=parser.parse_args()
    d=args.work
    d.mkdir(parents=True,exist_ok=True)
    if args.folders:
        p=extract(d,args.folders)
        save(d/'displacement_picks.json',p)
    else:
        p=load(args.picks)
    r=analyze(p)
    save(d/'displacement_summary.json',r)
    print('QA',r['qa'],'learned',r['learned_offset_m'])
    for tag,rec in r['summary'].items():
        for site,k in rec.items():
            print(tag,site,[(x['hits'],round(x['mae'],3)) for x in
                [k['original'],k['learned'],k['strongest'],k['median_curve'],k['other_median']]+
                [k[v][m] for v in ('shared','independent') for m in ('fixed','group','mouth')]])

