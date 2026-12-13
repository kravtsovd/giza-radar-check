"""Verify the open-shift runs using the published traces, independent real normal equations and explicit endpoints.

Design https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7664815872
Source and measurement grid: tools/osiris/open_shift.py, tools/osiris/injection_plan.json
The test is about the estimator. The records contain no measured subsurface ground truth.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
N=1701
P=1300
Z=np.arange(1.25,50,.5)
CASES=['c1139','c2139','noise139','raw139','raw111']
BANDS={'G':2.,'F':88.57}
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7664815872'

def check(value,part):
    if not value:raise ValueError(part)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())

def sums(x):
    a=np.cumsum(x,axis=-1)
    return np.concatenate([a[...,P-1:P],a[...,P:]-a[...,:-P]],axis=-1)
def unpack(s,n):
    v=np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8))
    check(0<=len(v)-n<8 and not np.any(v[n:]),'zero padding')
    return v[:n].astype(bool)

def search(state,rate):
    # solve real sine/cosine normal equations and check every reported grid label.
    y=np.asarray(state['changes_px'],float)
    check(y.size==N and np.isfinite(y).all(),'trace')
    bad=unpack(state['bad_bits'],N)
    clean=sums(bad.astype(int))==0
    check(bad.sum()==state['clipped_centers'] and clean.sum()==state['clean_starts'],'boundaries')
    phase=2*np.pi*rate*np.outer(Z,np.arange(-850,851))
    c,s=np.cos(phase),np.sin(phase)
    a,b,d=sums(c*c),sums(c*s),sums(s*s)
    e,f=sums(c*y),sums(s*y)
    energy=sums(y*y)
    det=a*d-b*b
    check(np.min(det)>0,'rank')
    explained=(d*e*e+a*f*f-2*b*e*f)/det
    err=np.maximum(0.,energy-explained)
    scatter=energy-sums(y)**2/P
    score=1-((2*P-1)/(2*P-5))*np.divide(err,scatter,out=np.full_like(err,2.),where=scatter>1.e-18)
    picked=np.where(score.max(0)>0,Z[score.argmax(0)],-1.)
    check(np.array_equal(picked,state['mode_trace']),'mode')
    mask=np.abs(picked-13.25)<=.25
    check(np.array_equal(mask,unpack(state['all']['bits'],402)) and int(mask.sum())==state['all']['recovered'],'acceptance')
    check(np.array_equal(mask&clean,unpack(state['clean_bits'],402)) and int((mask&clean).sum())==state['clean_hits'],'unclipped')
    check(state['clean_pass']==bool((mask&clean).sum()>=322) and state['all']['passes']==bool(mask.sum()>=322),'threshold')
    return mask,mask&clean

def transport(t):
    a=np.asarray(t['raw'])
    check(a.shape==(35,5,3,5) and np.isfinite(a).all(),'transport shape')
    rows={}
    for m,name in enumerate(('centered','native','self')):
        v=a[:,:,m,0]
        q=a[:,:,m,1]
        rows[name]=record={}
        for col in (0,1):
            h=(1.,.1)[col]
            down=v[:,2]-v[:,col]
            up=v[:,4-col]-v[:,2]
            error=np.maximum(abs(up-h),abs(down-h))
            clipped=q[:,[2,col,4-col]].any(axis=1)
            slope=(down+up)/(2*h)
            ok=(abs(slope-1)<=.2+1.e-10)&(error<=.2*h+1.e-10)&~clipped
            s=t['cases'][name][str(h)]
            check(len(v)==35 and s['count']==int(ok.sum()) and s['pass28']==bool(ok.sum()>=28),'known translation')
            check(clipped.sum()==s['clipped'] and (~clipped).sum()==s['valid'],'unclipped translations')
            check(abs(float(np.median(abs(v[:,2])))-s['absolute_median_px'])<1.e-10,'absolute offsets')
            record[str(h)]=[int(ok.sum()),int(clipped.sum()),int((~clipped&~ok).sum())]
    return rows

def rebuild(where,code,group='open',plan=PLAN):
    rows={}
    errors=[]
    checked=0
    changes=[0,0,0]
    for name in CASES:
        trial=load(where/'injection'/(name+'.json'))
        for gap,spacing in BANDS.items():
            doc=load(where/group/(name+'_'+gap+'.json'))
            qa=trial['banks'][gap]['qa']
            check(doc['source']==qa['inputs']['baseline_sha256'] and doc['gap_Hz']==spacing and doc['bank']==gap, 'input')
            check(doc['registration']==plan and doc['code']==digest(code),'protocol')
            check(doc['case']+str(doc['index'])==name,'case')
            x=np.asarray(doc['point'])
            check(x.shape==(3,2,5) and np.max(abs(x[:,0,0]))<=.0001,'stationary point bias')
            errors.extend([doc['translation']['direct'],doc['recovery']['direct']])
            rows[name+'_'+gap]=r=dict(transport=transport(doc['translation']),boundary={},response={})
            for trialtype,payload in doc['recovery']['rows'].items():
                for mode,data in payload.items():
                    label=trialtype+'_'+mode
                    r['boundary'][label]=data['boundary_count']
                    results=[]
                    for k in ('injected','series'):
                        t=data[k]
                        results.append(search(t,qa['inputs']['delta']/qa['scale']))
                        checked+=1
                    n=int((results[0][0]!=results[1][0]).sum())
                    m=int((results[0][1]!=results[1][1]).sum())
                    different=np.abs(np.array(data['injected']['changes_px'])-data['series']['changes_px'])
                    check((different>1.e-9).sum()==data['changed_estimates'],'quantized changes')
                    check(abs(different.max()-data['max_shift_difference'])<1.e-10,'max change')
                    check(n==data['different_hits'] and m==data['different_clean_hits'],'static masks')
                    if label.startswith('patch_'):
                        i=('centered','native').index(mode)
                        old=np.array(doc['recovery']['baseline'])[:,i]
                        check(old.shape==(N,5) and int(old[:,1].sum())==data['boundary_count'],'offset count')
                        for st in ('injected','series'):
                            check(not (old[:,1].astype(bool)&~unpack(data[st]['bad_bits'],N)).any(),'unmarked baseline')
                    changes[0]+=n
                    changes[1]+=m
                    changes[2]+=int((different>1.e-9).sum())
                    v=data['injected']
                    r['response'][label]=[v['clipped_centers'],v['clean_starts'],v['all']['recovered'],v['clean_hits']]
    worst=np.max(errors,axis=0)
    check(worst[0]<.0001 and max(worst[1:])<1.e-8,'direct check')
    return dict(traces=checked,windows=checked*402,changes=changes,direct=worst.tolist(),rows=rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--lab',type=Path,help='Path containing separate local run directories')
    args=parser.parse_args()
    if args.lab:
        class Local:
            def __truediv__(self,n):return args.lab/(n+'_work')
        result=rebuild(Local(),args.lab/'release/tools/osiris/open_shift.py')
    else:result=rebuild(HERE.parent/'data/evidence/osiris',HERE/'osiris/open_shift.py')
    dest=HERE.parent/'data'/'open_totals.json'
    if args.write:
        with dest.open('x') as out:json.dump(result,out,allow_nan=False,indent=1);out.write('\n')
    check(result==load(dest),'saved summary')
    print(result['traces'],result['windows'],result['changes'],result['direct'],digest(dest))

