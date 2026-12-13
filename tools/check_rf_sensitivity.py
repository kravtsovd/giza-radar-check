"""Check the registered range sensitivity experiment, its masks and its original-score replay.
https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665420815 and the exploratory link to the paired-window test
"""
import argparse,json
from pathlib import Path
import numpy as np
from check_rf import test,load,digest,HERE,SHIFTS
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665420815'
LABELS=np.arange(1.25,50,.5)
SITES=np.arange(128,149)
DISPLAY=24
NAMES=['combined','two_positive','on_boundary']

def rank(views):
    # compare best to best. Searching on one line only would make the location comparison unfair.
    test(len(views)==33,'ranking sample')
    tested=views[0]
    return dict(location=tested[0],beat=sum(v[1]<tested[1] for v in views[1:]),margin=tested[1],call=bool(tested[2]),positive=bool(tested[3]))

def stats(score):
    test(score.shape==(98,33),'grid')
    z=score[:,0]
    best_each=score.max(axis=0)
    return dict(rank=int((z>z[DISPLAY]).sum())+1,maximum=float(z.max()),maximum_label=float(LABELS[z.argmax()]),
                compared_own=int((best_each[0]>best_each[1:]).sum()),best_per_control=best_each.tolist(),
                beats_all=LABELS[z>score[:,1:].max(axis=1)].tolist())

def counts(rows):
    selected=[q for q in rows if q[2]]
    clean=[q for q in selected if q[3]]
    def which(r):
        return dict(count=len(r),boundary=sum(v[9] for v in r),amplitude_limit=sum(v[7]==1.2 for v in r),
            median_dB=round(float(np.median([v[10] for v in r])),8) if r else None)
    return dict(calls=which(selected),positive=which(clean))

def checktag(tag,folder,source):
    test(tag['plan']==PLAN and tag['code']==digest(source/'rf_sensitivity.py'),'source plan')
    test(all(digest(folder/(key+'.json'))==v for key,v in tag['previous'].items()),'previous data')

def validate(folder,ex,source,prior):
    original=load(folder/'field.json')
    diag=load(ex/'diagnostics.json')
    checktag(diag['stamp'],folder,source)
    measures=np.zeros((98,33,21))
    masks=np.zeros((98,33,21,3),bool)
    for batch,start in enumerate(range(0,33,3)):
        f=load(ex/f'sweep{batch:02d}.json')
        test(f['stamp']==diag['stamp'] and f['labels']==LABELS.tolist() and f['direct']<1.e-9,'part')
        test(f['shifts']==SHIFTS[start:start+3] and len(f['results'])==98,'location')
        for i,res in enumerate(f['results']):
            test(len(res)==3,'batch size')
            for j,(v,w,c,d,e) in enumerate(res):
                q=start+j
                test(len(w)==21 and all(0<=m<2**21 for m in (c,d,e)),'bounds')
                measures[i,q]=w
                bits=np.array([[bool(m>>t&1) for m in (c,d,e)] for t in range(21)])
                masks[i,q]=bits
                k=np.argmax(w)
                test(128+k==v[0] and abs(w[k]-v[1])<1.e-12 and v[2:4]==bits[k,:2].astype(int).tolist(),'peak')
                test(int(bits[:,0].sum())==v[4] and int((bits[:,0]&bits[:,1]).sum())==v[5] and int((bits[:,0]&bits[:,2]).sum())==v[6],'totals')
                test(all(not flag or val>0 for flag,val in zip(bits[:,0],w)),'flag')
    ordered=[]
    for strip,table in enumerate(original['strips']):
        test(SHIFTS[strip]==table['shift'],'strip')
        for j,b in enumerate(table['records']):
            h=b['models']['motion']
            flags=[b['call'],min(h[5:7])>0,max(abs(u) for u in b['offset_rc'])==.5]
            test(masks[DISPLAY,strip,j].tolist()==flags,'original flags')
            test(abs(measures[DISPLAY,strip,j]-b['score'])<=1.e-12,'original margin')
            ordered.append([b['index'],b['score'],*flags[:2],*h[5:8],h[0],b['alternative'],flags[2],b['power_dB']])
    rows={str(site):stats(measures[:,:,site-128]) for site in (139,145)}
    rows['best']=stats(measures.max(axis=2))
    rows['best']['site']=int(SITES[np.unravel_index(measures[:,0].argmax(),measures[:,0].shape)[1]])
    rows['best']['highest_count']=int((measures[DISPLAY]>measures[DISPLAY,0].max()).sum())
    test(rows['best']['highest_count']==0,'main site')
    variants=[]
    for v in diag['variants']:
        test(v['gap']==4 and [a['offset'] for a in v['sites']]==SHIFTS,'variant order')
        grp=[q['sites'] for q in v['sites']]
        test(all(len(q)==21 and all(a[0]==128+i for i,a in enumerate(q)) for q in grp),'positions')
        best=rank([max(q,key=lambda z:z[1]) for q in grp])
        ref=rank([q[11] for q in grp])
        drive=[rank(q['sites']) for q in v['drives']]
        totals=[sum(q['added'][i][2] for q in v['sites']) for i in range(9)]
        test(v['added_order']==[[k,p] for k in ('point','fixed','motion') for p in (10,20,30)],'injection order')
        variants.append(dict(taper=v['taper'],grid=v['grid'],best=best,fixed=ref,drives=drive,counts=totals,
                             response=counts([a for q in grp for a in q])))
    grid=diag['vicinity']['grid']
    test(len(grid)==49 and grid[24]==[0,0],'grid')
    nearby=[]
    for row in diag['vicinity']['results']:
        test(len(row['sites'])==49 and row['direct']<1.e-9,'vicinity')
        if row['label']==13.25:test(abs(row['sites'][24][1]-measures[DISPLAY,0,17])<1.e-12,'center')
        nearby.append(dict(label=row['label'],**counts(row['sites']),positions=[grid[v[0]] for v in row['sites'] if v[2] and v[3]]))
    shared=load(ex/'shared.json')
    test(digest(source/'rf_shared.py')==shared['code'] and digest(prior/'common_real.json')==shared['common']
         and digest(prior/'paired_real.json')==shared['pairs'],'anchor')
    parts=shared['valid_starts_13d25']
    table=np.zeros((21,402),bool)
    for i,js in enumerate(parts):table[i,js]=True
    test(int(table.any(axis=0).sum())==shared['shared'],'starts')
    test(np.all((table.sum(axis=0)==0)|(table.sum(axis=0)>=10)),'weak window')
    test(np.array_equal(table.sum(axis=1),np.array(shared['counts']['valid'])[:,DISPLAY]),'overlap')
    return dict(total=measures.size,original=counts(ordered),shared=table.sum(axis=1).tolist(),reference=diag['baseline_clock'],
              variants=variants,vicinity=nearby,labels=rows,margin_crosscheck_error_max=round(max(abs(v[1]-w) for v,w in zip(ordered,measures[DISPLAY].ravel())),13))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    p.add_argument('--lab',type=Path)
    a=p.parse_args()
    if a.lab:
        d=a.lab
        doc=validate(d/'rf_work',d/'rf_more',d/'release/tools/osiris',d/'fine_work')
    else:
        d=HERE.parent/'data/evidence/osiris'
        doc=validate(d/'rf',d/'rf_more',HERE/'osiris',d)
    dest=HERE.parent/'data/rf_sensitivity.json'
    if a.write:
        with dest.open('x') as f:json.dump(doc,f,indent=1,allow_nan=False);f.write('\n')
    test(doc==load(dest),'stored summary')
    print(doc['total'],doc['original'],doc['labels']['best']['beats_all'],digest(dest))

