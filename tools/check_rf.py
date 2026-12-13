"""Independently reconstruct the range scores from the complex gains and projections.

Only the supplied statistics are needed. Regenerate with tools/osiris/rf_run.py to test the Fourier and projection steps.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665322444
"""
from pathlib import Path
from hashlib import sha256
import json,math,argparse

HERE=Path(__file__).resolve().parent
PLAN='3e97dd704970e061fcc47d334bbed3a4d466d5ae9eecb13ccf047d54fc6e6a01'
LINK='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665322444'
NAMES=['point','fixed','central','reverse','lower','upper','motion']
SHIFTS=[0,*[m*s for m in range(1000,16001,1000) for s in (-1,1)]]

def load(p):return json.loads(p.read_bytes())
def digest(p):return sha256(p.read_bytes()).hexdigest()

def test(ok,what):
    if not ok:raise ValueError(what)

def close(x,y):
    test(math.isclose(x,y,rel_tol=1e-10,abs_tol=1.e-12),(x,y))

def recalc(n,r):
    # the residual contains the fitted component's energy on each held-out side. Do not optimize either gain again.
    energy=r['energy']
    test(len(n)==len(energy)==3 and min(energy)>0,'shape')
    test(list(r['models'])==NAMES,'model set')
    test(all(-10<=round(x*20)<=10 and abs(x*20-round(x*20))<1e-9 for x in r['offset_rc']),'location grid')
    table={}
    for name in NAMES:
        beta,deg,x,y,a,b,c,d,u,v,w,z=r['models'][name]
        test(beta in ([0.] if name=='point' else [.05,.1,.2,.4,.8,1.2]) and deg in range(0,360,5),'phase grid')
        base=x*x+y*y
        pred=[base*n[0],2*(u*x+v*y)-base*n[1],2*(w*x+z*y)-base*n[2]]
        s=[a/e for a,e in zip(pred,energy)]
        s.append((pred[1]+pred[2])/(energy[1]+energy[2]))
        for old,new in zip((a,b,c,d),s):close(old,new)
        test(max(s)<=1.+1.e-10,'energy')
        table[name]=s
    motion=table['motion']
    other=max(NAMES[:-1],key=lambda name:table[name][3])
    score=motion[3]-table[other][3]
    edge=[motion[i]-max(table[k][i] for k in NAMES[:3]) for i in (1,2)]
    test(r['alternative']==other,'winning control')
    close(r['score'],score)
    for x,y in zip(r['edge_margins'],edge):close(x,y)
    test(r['call']==(min(score,*edge)>0),'call')
    return dict(index=r.get('index'),call=r['call'],score=r['score'],power_dB=r['power_dB'],motion=r['models']['motion'][4:8],
                offset_rc=r['offset_rc'],beta=r['models']['motion'][0],best_alternative=other)

def ranks(group,reported):
    test(len(group)==33,'count')
    target=group[0]
    k=sum(t['score']<target['score'] for t in group[1:])
    test(reported==dict(rank=k,score=target['score'],passes=target['call'] and k>=31),'group rule')
    return dict(target,rank=k,passes=reported['passes'],control_calls=sum(t['call'] for t in group[1:]),
                strongest_control=max(t['score'] for t in group[1:]))

def main(folder,src):
    records={k:load(folder/(k+'.json')) for k in ('drive2','drive3','field','added')}
    reference=records['field']['source_stamp']
    test(digest(src/'osiris/rf_plan.json')==reference['plan']==PLAN and reference['registry']==LINK,'plan')
    for key,val in reference['files'].items():
        path=src/'osiris'/key
        test(digest(path if path.exists() else src/'shaker'/key)==val,'source '+key)
    output={}
    for k,d in records.items():
        test(d['source_stamp']==reference,'different code')
        n=d['samples']
        if k.startswith('drive'):
            test(d['fit_check']<1.e-10 and d['rates']==[1.,2.,3.] and d['trial']==int(k[-1]),k)
            result=[recalc(n,row) for row in d['records']]
            output[k]=ranks(result,d['summary'])
            continue
        test([row['shift'] for row in d['strips']]==SHIFTS,'offsets')
        test(n==records['field']['samples'] and d['rates']==records['field']['rates'],'matched grids')
        if k=='field':
            fixed=[]
            best=[]
            checked=[]
            for sub in d['strips']:
                row=[recalc(n,x) for x in sub['records']]
                test([x['index'] for x in row]==list(range(128,149)) and sub['fit_check']<1.e-10,'site order')
                fixed.append(row[11])
                best.append(max(row,key=lambda x:x['score']))
                checked.extend(row)
                test(best[-1]['index']==sub['selected'],'best')
            output.update(fixed=ranks(fixed,d['fixed']),best=ranks(best,d['best']),
                field_counts=[len(checked),sum(t['call'] for t in checked),sum(t['call'] and min(t['motion'][1:3])>0 for t in checked)])
        else:
            groups={name:{str(m):[] for m in (10,20,30)} for name in ('point','fixed','motion')}
            for sub in d['strips']:
                seen=set()
                for rec in sub['records']:
                    r=recalc(n,rec)
                    group=rec['added'],str(rec['level'])
                    seen.add(group)
                    test(r['index']==139,'wrong position')
                    if r['call']:groups[group[0]][group[1]].append(sub['shift'])
                test(len(seen)==len(sub['records'])==9,'additions')
            size={k:{q:len(a) for q,a in z.items()} for k,z in groups.items()}
            test(size==d['summary'],'counts')
            gate=size['motion']['30']>=30 and size['point']['30']<=1 and size['fixed']['30']<=1
            test(gate==d['passes'],'gate')
            output.update(known=groups,counts=size,specificity_pass=gate)
    original=output['specificity_pass'] and all(output['drive'+s]['passes'] for s in ('2','3'))
    for k in ('fixed','best'):output[k]['physical_gate']=original and output[k]['passes']
    output['records']=sum([len(x['records']) if 'strips' not in x else sum(len(z['records']) for z in x['strips']) for x in records.values()])
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lab',type=Path)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    if args.lab:result=main(args.lab/'rf_work',args.lab/'release/tools')
    else:result=main(HERE.parent/'data/evidence/osiris/rf',HERE)
    dest=HERE.parent/'data/rf_totals.json'
    if args.write:
        with dest.open('x') as f:json.dump(result,f,indent=1,allow_nan=False);f.write('\n')
    test(result==load(dest),'recorded read')
    print(result['records'],result['field_counts'],result['counts'],result['specificity_pass'],digest(dest))
