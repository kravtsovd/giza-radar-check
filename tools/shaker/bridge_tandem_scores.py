"""Two-satellite phase velocity comparison with fixed clock and location choices.
https://github.com/kravtsovd/giza-radar-check/issues/20#issuecomment-7666603524
"""
from bridge_tandem import (Path,np,dump,sha,read,argparse,PAIRS,SINGLES,timing,RULE,inputs,histories)
from bridge_cross_sites import STATIONS,SITES,ORDER
from bridge_tandem_response import samples,corr
import sys


def band(y,t):
    # project each series onto the same physical frequencies, not onto a separately best lag.
    f=np.fft.rfftfreq(len(t),.1)
    f=f[(f>=1.32)&(f<=2.06)]
    assert len(f)>0
    theta=2*np.pi*np.outer(t-t[0],f)
    basis=np.c_[np.cos(theta),np.sin(theta)]
    basis-=basis.mean(axis=0,keepdims=True)
    q=np.linalg.qr(basis,mode='reduced')[0]
    return np.einsum('...i,ij->...j',np.einsum('...i,ij->...j',y,q),q.T)


def compare(t,r):
    out={}
    for mode in ('utc','view'):
        z=corr(r['reference'],r[mode])
        assert np.isfinite(z).all() and z.shape==(len(SITES),2,65)
        out[mode]=z
    out['contrast']=out['utc']-out['view']
    med={k:np.median(a,axis=(0,1)) for k,a in out.items()}
    blocks=abs(SITES[:,None]-STATIONS).argmin(axis=1)
    sections={k:np.array([np.median(a[blocks==j,:,0]) for j in range(5)]) for k,a in out.items()}
    side={k:np.median(a[:,:,0],axis=0) for k,a in out.items()}
    points={k:a[ORDER,:,0] for k,a in out.items()}
    results={}
    for mode,sign in [('utc',1.),('view',-1.)]:
        contrast=sign*med['contrast']
        victories=[int(np.sum(z<contrast[0])) for z in np.split(contrast[1:],2)]
        support=int(np.sum(sign*sections['contrast']>0))
        passes=bool(med[mode][0]>.20 and contrast[0]>.10 and support>=4 and min(victories)>=31)
        results[mode]=dict(corr=float(med[mode][0]),margin=float(contrast[0]),wins=victories,sections=support,passes=passes)
    typical={k:[np.median(z) for z in np.split(v[1:],2)] for k,v in med.items()}
    return dict(n=len(t['reference']),decision=results,median=med,controls=typical,section=sections,edge=side,stations=points,
                by_position={k:v[:,:,0] for k,v in out.items()})


def get(d,key,schedule):
    rec,bank=histories(d,key)
    result={}
    for which,signal in bank.items():
        t=np.array(schedule[which])
        assert len(t)==signal.shape[-1]
        v=samples(signal,t,rec['wavenumber'])
        r=dict(phase=v,intensity=abs(signal)**2)
        if len(t)>12:
            r['passband']=band(v,(t[:-1]+t[1:])/2)
        result[which]=r
    return result


def run(d):
    check=read(d/'bridge_tandem_response.json')
    inputs(d)
    clocks=timing(d)
    outcome={}
    for k in PAIRS:
        c=clocks[k]
        r={**get(d,k+'U07',c),**get(d,k+'U08',c)}
        data={}
        for key in r['reference']:
            diffs={h:x[key] for h,x in r.items()}
            v=compare(c,diffs)
            row=v['decision']
            print(k,key,*(round(row[m]['corr'],5) for m in ('utc','view')),round(row['utc']['margin'],6),
                row['utc']['wins'],row['view']['wins'],row['utc']['sections'],row['view']['sections'],flush=True)
            data[key]=v
        outcome[k]=data
        del r
    passes={m:bool(check['passes'] and all(outcome[k]['phase']['decision'][m]['passes'] for k in PAIRS[1:]))
            for m in ['utc','view']}
    dump(d/'bridge_tandem_scores.json',dict(plan=sha(RULE.read_bytes()),
                 measurement=sha((d/'bridge_tandem_histories.json').read_bytes()),calibration=check['passes'],
                 scopes=outcome,passes=passes,names=['translated','brightness']))
    print('passes',passes,'receipt',sha((d/'bridge_tandem_scores.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    q=p.parse_args()
    run(q.folder)

