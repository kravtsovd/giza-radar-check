"""Score the two-layer figures and the 29-position claim. See sweep_design.json.

A rank at the proposed depth, a peak in the last 29 positions, raw
coherence of overlapping subbands, and a matched image are separate tests.
"""
import argparse
from x50 import np, Path, json, Z
from sweep import PLAN, name
import focus as f
from score_line import KEYS, CHANGES, write, contrasts

Z50=np.round(np.arange(.1,50.001,.05),2)
assert len(Z50)==PLAN['observed_sweep']['samples']
SITE=slice(120,149)

def result_name(case,b,bins=850):
    return 'view_'+name(case,b,bins)

def stripe_mass(m,z):
    mask=(z>=1)&(z<=50)
    signal=m[:,mask].astype(float).sum(1)
    return np.convolve(signal,np.ones(29),'valid')

def peak(m,z,start=120):
    p,d=np.unravel_index(m.argmax(),m.shape)
    if not m[p,d]:return [None,None,0.]
    return [int(p+start),float(z[d]),float(m[p,d])]

def compare_figure(observed,m,coherence,z):
    b,p,d,score,lit,coh,overlap=observed
    got=peak(m,z)
    diff=[None if got[i] is None else abs(got[i]-value) for i,value in enumerate([p,d,score])]
    diff[2]/=score
    diff.extend([abs(100*float((m>0).mean())-lit),abs(coherence-coh)])
    tol=[2,2,.2,3,.01]
    ok=[x is not None and x<=y for x,y in zip(diff,tol)]
    return dict(observed=observed,absolute_difference_P_depth_relativeScore_litPct_coh=diff,
                within_limits=ok,all_within_limits=all(ok),geometric_overlap_pct=(1.-b/850)*100)

def describe(a,z=Z50):
    m=a[SITE]
    compete=stripe_mass(a,z)
    pos=compete[-1]
    dis=compete[:92]
    assert len(compete)==121
    return dict(cluster_peak=peak(m,z),lit_pct=100*float((m>0).mean()),
                line_lit_pct=100*float((a>0).mean()),whole_line_peak=peak(a,z,0),
                mass=float(pos),mass_all=compete.tolist(),others_at_least=int((compete[:-1]>=pos).sum()),
                outside_at_least=int((dis>=pos).sum()),best_disjoint=[int(dis.argmax()),float(dis.max())],
                P124_38_to_42=peak(a[124:125,(z>=38)&(z<=42)],z[(z>=38)&(z<=42)],124))

def plots(d,case,gap,bins=850,redo=False):
    label=name(case,gap,bins)
    dest=d/result_name(case,gap,bins)
    if not redo and dest.with_suffix('.json').exists() and dest.with_suffix('.npz').exists():
        return json.loads(dest.with_suffix('.json').read_text())
    with np.load(d/('sweep_'+label+'.npz'),allow_pickle=False) as x:
        qa=json.loads(str(x['tracking']))
        status=dict(tracking=qa,product=json.loads(str(x['qa'])),case=case)
        y,s,dt=f.correct(x),x['s'],float(x['true_dt'])
    common=dict(boundary=2.,ratios=(.3,),positions=(5,10),lambda_m=.0807481657,check=True)
    maps,checks=f.focus(y,s,dt,z=Z50,**common)
    rough,test=f.focus(y,s,dt,z=Z,**common)
    status.update(max_direct_OLS_error=max(checks+test),maps={},rough={},local_gates={})
    for key in ('open','b0.3','b0.3_p5','b0.3_p10'):
        status['maps'][key]=describe(maps[key])
        status['rough'][key]=f.metrics(rough[key])
    for p in (5,10):
        limited=f.support(maps['b0.3'][SITE],p)
        status['local_gates'][str(p)]=dict(peak=peak(limited,Z50),lit_pct=100*float((limited>0).mean()))
    if bins==850 and case=='raw':
        for row in PLAN['observed_sweep']['values']:
            if gap==row[0]:
                status['figure']=compare_figure(row,maps['b0.3_p5'][SITE],qa['cluster_mean_coherence'],Z50)
                status['figure_limited']=compare_figure(row,f.support(maps['b0.3'][SITE],5),qa['cluster_mean_coherence'],Z50)
    np.savez_compressed(dest.with_suffix('.npz'),z=Z50,**maps,**{'coarse_'+k:v for k,v in rough.items()})
    write(dest.with_suffix('.json'),status)
    print('score',label,[(k,v['cluster_peak'],round(v['lit_pct'],2),v['others_at_least'])
                         for k,v in status['maps'].items() if k in KEYS],flush=True)
    if 'figure' in status:print('limits',status['figure']['within_limits'],flush=True)
    return status

def selectivity(d,gap):
    bins=850
    rawref=None
    for case in ('raw',*CHANGES):
        label=name(case,gap,bins)
        with np.load(d/('sweep_'+label+'.npz'),allow_pickle=False) as x:
            if case=='raw':rawref=f.reference(x['raw'])
            for fixed in ([False] if case=='raw' else [False,True]):
                suffix='_fixed' if fixed else ''
                dest=d/('one_'+label+suffix+'.npz')
                if dest.exists():continue
                y=f.correct(x,fixed=rawref if fixed else None)
                maps,_=f.focus(y,x['s'],float(x['true_dt']),ratios=(.3,),lambda_m=.0807481657)
                np.savez_compressed(dest,**maps)
    result=contrasts(d,'one_'+name('{case}',gap,bins),'one_'+name('raw',gap,bins))
    write(d/('edits_'+name('all',gap,bins)+'.json'),result)

def localization(d,gap):
    sets={case:plots(d,case,gap) for case in ('raw','c1','c2','noise')}
    stat={}
    for key in KEYS:
        m=sets['raw']['maps'][key]
        data={}
        for case in ['c1','c2','noise']:
            y=np.array(sets[case]['maps'][key]['mass_all'])
            data[case]=dict(top=float(y.max()),best_start=int(y.argmax()),n_equal_or_above=int((y>=m['mass']).sum()))
        stat[key]=dict(mass=m['mass'],others=m['others_at_least'],disjoint=m['outside_at_least'],
            controls=data,passes=m['others_at_least']==0 and all(not v['n_equal_or_above'] for v in data.values()),
            A_joint=sets['raw']['rough'][key]['pass_joint'])
    check=[stat['b0.3_p5'],stat['b0.3_p10']]
    write(d/('local_'+name('all',gap,850)+'.json'),dict(stat=stat,localizes=all(v['passes'] for v in check),
                                                         matches_levels=all(v['A_joint'] for v in check)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['raw'])
    p.add_argument('--gaps',nargs='+',type=float,default=[88.57,1,2])
    p.add_argument('--bins',type=int,default=850)
    p.add_argument('--edits',action='store_true')
    p.add_argument('--location',action='store_true')
    p.add_argument('--redo',action='store_true')
    a=p.parse_args()
    for gap in a.gaps:
        for case in a.cases:
            plots(a.work,case,gap,a.bins,redo=a.redo)
        if a.edits:selectivity(a.work,gap)
        if a.location:localization(a.work,gap)

if __name__=='__main__':main()
