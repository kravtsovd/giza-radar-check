"""Score a local set of frozen reference and edited products.

Run measure.py before this script. No licensed media or raw imagery is
exported. File names encode choices, never overwrite a competing recipe.
"""
import focus as f
import side_review
from x50 import Path, Z, np, json
import argparse

CHANGES=('cut_near','cut_far','phase_near','phase_far')
KEYS=('open','b0.3_p5','b0.3_p10')
ZONES=((19.25,35.25),(51.25,67.25))

def write(file,result):
    temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    temp.replace(file)

def map_diff(a,b,z=Z):
    delta=np.abs(a.astype(float)-b)
    by_zone=np.stack([delta[:,(z>=l)&(z<=u)].mean(1) for l,u in ZONES],axis=-1)
    return dict(mean=by_zone.mean(0).tolist(),median=np.median(by_zone,axis=0).tolist(),
                positions=by_zone.tolist(),maximum=float(delta.max()),overall=float(delta.mean()),
                score_changed_fraction=float((delta>0).mean()),absolute_per_depth=delta.mean(0).tolist())

def contrasts(work,source,baseline,kinds=('','_fixed')):
    out={'zones_m':ZONES,'order':'near and far edits (rows) by shallow and deeper windows (columns)',
         'reference':baseline,'score_change':{}}
    with np.load(work/(baseline+'.npz'),allow_pickle=False) as zero:
        for suffix in kinds:
            label='fixed' if suffix else 'recomputed'
            result={}
            for edit in ('cut','phase'):
                rows=[]
                for side in ('near','far'):
                    inp=work/(source.format(case=edit+'_'+side)+suffix+'.npz')
                    with np.load(inp,allow_pickle=False) as x:
                        rows.append({key:map_diff(zero[key],x[key]) for key in KEYS})
                result[edit]={}
                for key in KEYS:
                    v=np.array([row[key]['mean'] for row in rows])
                    # when no cell passes, a 0/0 contrast is undefined. Keep zero counts and leave each undefined ratio empty.
                    if not np.isfinite(v).all() or (v<0).any():raise ValueError('Invalid change magnitude')
                    denom=np.flip(v,axis=1).diagonal()
                    r=[float(a/b) if b>0 else None for a,b in zip(v.diagonal(),denom)]
                    product=float(np.prod(r)) if None not in r else None
                    bypos=np.array([row[key]['positions'] for row in rows])
                    win=bypos[0,:,0]>bypos[0,:,1]
                    win2=bypos[1,:,1]>bypos[1,:,0]
                    result[edit][key]=dict(matrix=v.tolist(),ratios=r,product=product,
                        n_positions_both=int((win&win2).sum()),n_positions_each=[int(win.sum()),int(win2.sum())],
                        within_bands_rule=bool(product is not None and min(r)>1 and product>2),
                        across_edits_directions=[bool(v[0,0]>v[1,0]),bool(v[1,1]>v[0,1])],details=[row[key] for row in rows])
                    print(label,edit,key,v.round(7).tolist(),round(product,3) if product is not None else None,int((win&win2).sum()),flush=True)
            out['score_change'][label]=result
    out['primary_pass']=all(out['score_change']['recomputed'][t]['open']['within_bands_rule'] for t in ('cut','phase'))
    return out

def ensure(work,case,suffix='',redo=False,**kw):
    name='map_'+case+suffix
    target=work/name
    if not redo and target.with_suffix('.json').is_file() and target.with_suffix('.npz').is_file():
        return json.loads(target.with_suffix('.json').read_text())
    return side_review.infer(work/f'track_{case}.npz',target,**kw)

def edit_summary(work,redo):
    ensure(work,'raw_A',redo=redo)
    with np.load(work/'track_raw_A.npz',allow_pickle=False) as x:
        ref=f.reference(x['raw'])
    products={}
    for case in CHANGES:
        data=ensure(work,case+'_A',redo=redo)
        products[case]=data['product']
    for case in CHANGES:
        ensure(work,case+'_A','_fixed',redo=redo,fixed=ref,full=False)
    cmp=contrasts(work,'map_{case}_A','map_raw_A')
    cmp['checks']=products
    write(work/'sensitivity.json',cmp)

def read_one(work,name):
    return json.loads((work/f'map_{name}.json').read_text())['maps']

def benchmark(work,redo):
    checks={}
    for variant,control in [('A',[(4,55),(72,84),(29,91)]),('B',[(8,12),(1,31),(0,50)])]:
        checks[variant]={}
        for case in ['raw','c1','c2','noise','endpoints']:
            output=ensure(work,case+'_'+variant,redo=redo)['maps']
            checks[variant][case]={}
            for k,expected in zip(KEYS,control):
                got=output[k]
                data={'depth':got['A']['depth']['n_equal_or_above'],'where':got['window']['n_equal_or_above'],
                      'joint':got['pass_joint'],'mass':got['mass'],'coverage':got['coverage']}
                if case=='raw':
                    data.update(public_values=expected,matches=all(abs(t-u)<=2 for t,u in zip(expected,(data['depth'],data['where']))))
                checks[variant][case][k]=data
    joint=lambda case:all(checks[v][case][k]['joint'] for v in 'AB' for k in ('open','b0.3_p10'))
    write(work/'benchmark.json',dict(scores=checks,reproduced=all(t['matches'] for v in 'AB' for t in checks[v]['raw'].values()),
        robust_recovery=joint('raw') and not (joint('c1') or joint('c2'))))

def extra(work,redo):
    for case in ['raw_A','raw_B']:
        for name,kw in [('shuffle',dict(order='shuffle')),('two_m',dict(boundary=2.)),
            ('two_point_four',dict(boundary=2.4)),('clock',dict(metadata=True)),('layer_clock',dict(boundary=2.,metadata=True)),
            ('mean',dict(mode='mean')),('no_flanks',dict(mode='none')),('range',dict(component='range')),
            ('azimuth',dict(component='azimuth'))]:
            ensure(work,case,'_'+name,redo=redo,**kw)
    for case in ['minus_A','plus_A']:
        ensure(work,case,redo=redo)

def long_bank(work,redo):
    for prefix in ('raw','c1','c2','noise','plus','minus'):
        for suffix in ('Dec3','Dec4'):
            case=prefix+'_'+suffix
            ensure(work,case,redo=redo,width=1990)
            if prefix=='raw':
                ensure(work,case,'_shuffle',redo=redo,width=1990,order='shuffle')
                ensure(work,case,'_layer_clock',redo=redo,width=1990,boundary=2.,metadata=True)

def positive(work):
    # Inject a mathematical signal into real registered shifts. This bypasses the SLC and does not simulate a cavity.
    with np.load(work/'track_raw_A.npz',allow_pickle=False) as x:
        y=f.correct(x)
        s,dt=x['s'],float(x['delta'])
    t=(np.arange(y.shape[1])-(y.shape[1]-1)/2)*dt
    result=[]
    for value in (7.25,20.75,30.75,65.25):
        mask=np.arange(131,144)
        wave=np.exp(2j*np.pi*(value/s[mask,None])*t[None,:])
        rms=np.sqrt(np.mean(abs(y[mask])**2,axis=1))
        for level in (0,0.25,1.,4.):
            mixed=y[mask]+wave*(rms*level)[:,None]
            m,_=f.focus(mixed,s[mask],dt,ratios=(.3,),positions=(10,))
            a=m['b0.3_p10']
            peak=Z[np.argmax(a,axis=1)]
            ok=(a.max(1)>0)&(abs(peak-value)<=2.)
            result.append(dict(input_m=value,signal_over_observed_rms=level,recovered_count_13=int(ok.sum()),
                               peaks_m=[float(p) if seen else None for p,seen in zip(peak,a.max(1)>0)],
                               max_m=float(Z[a.mean(0).argmax()]),mean_at_injected=float(a[:,Z==value].mean())))
            if level==4:assert ok.sum()>=11
    write(work/'positive.json',dict(test='programmed phase in real registered vectors only',results=result))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--redo',action='store_true')
    p.add_argument('jobs',nargs='+',choices=['edits','check','extra','positive','long'])
    a=p.parse_args()
    for job in a.jobs:
        if job=='positive':positive(a.work)
        else:dict(edits=edit_summary,check=benchmark,extra=extra,long=long_bank)[job](a.work,a.redo)

if __name__=='__main__':main()
