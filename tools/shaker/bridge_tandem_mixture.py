"""Dilute a single centered point in a two-platform measured background.
https://github.com/kravtsovd/giza-radar-check/issues/20#issuecomment-7668320149
Use 0.30 s wide masks stepped 0.10 s, with the original two timing laws.
"""
from bridge_tandem import (Path,np,dump,sha,read,argparse,PAIRS,timing,RULE,inputs,histories,
                           entry,geometry,STEP,WIDTH)
from bridge_tandem_response import point_response,corr,samples,HERTZ
from bridge_cross_sites import STATIONS,SITES

PLAN=Path(__file__).with_name('bridge_tandem_mixture_plan.json')
CONFIG=read(PLAN)
assert sha(PLAN.read_bytes())=='a8686041be8a9af7ac7e8b5c5b35f03cf2b30d3d69f42aa86f2c5ad9c4781889'
assert STEP==.1 and WIDTH==.30 and HERTZ==1.771
PHASE=np.exp(np.arange(8)*1j*np.pi/4)
NAMES=['reference','utc','view']


def prepare(d,code,clock,calibration):
    scales={}
    out={}
    response={}
    checks=[]
    for suffix in ['U07','U08']:
        key=code+suffix
        scene=entry(d,key)[1]
        g=geometry(key,scene)
        dt=0. if suffix=='U07' else clock['epoch_s']
        info,bank=histories(d,key)
        k=info['wavenumber']
        main=bank['reference' if suffix=='U07' else 'utc'][:,:,0]
        level=np.median(abs(main),axis=-1)
        med=abs(np.mean(main,axis=-1))/level
        scales[suffix]=dict(min=float(med.min()),median=float(np.median(med)),max=float(med.max()),
                            sha256=info['sha256'])
        assert np.isfinite(med).all() and level.min()>0
        for name,sig in bank.items():
            t=np.array(clock[name])
            record=[point_response(g,u,[0.,0.],dt) for u in t]
            move,fixed,mid,_,count=map(np.array,zip(*record))
            assert np.allclose(fixed,1.,atol=1.e-13,rtol=0)
            assert list(count.real)==calibration['settings'][name]['samples']
            assert np.max(abs(mid-t-calibration['settings'][name]['center_shift_s']))<1.e-12
            response[name]=samples(move,t,k)
            controls=samples(sig[:,:,1:],t,k)
            out[name]=(sig[:,:,0],controls,level,t,k,move)
    for name in NAMES[1:]:
        expected=calibration['scores']['motion'][name]
        checks.append(abs(expected-corr(response['reference'],response[name])))
    assert max(checks)<1.e-10
    return out,scales,float(max(checks))


def metrics(bank,mag,kind):
    # the point response includes *all* bins of the real mask before the nonlinear angle.
    y={}
    ctrl={}
    for name,(sig,controls,level,t,k,move) in bank.items():
        wave=move if kind=='moving' else np.ones(len(t))
        add=PHASE[:,None,None,None]*mag*level[None,:,:,None]*wave
        y[name]=samples(sig[None]+add,t,k)
        ctrl[name]=controls
    a,b=[corr(y['reference'][:,None],y[p][None,:]) for p in ('utc','view')]
    ca,cb=[corr(ctrl['reference'],ctrl[p]) for p in ('utc','view')]
    margins=np.median(ca-cb,axis=(0,1))
    assert len(margins)==64 and a.shape==(8,8,len(SITES),2)
    u,v,z=[np.median(x,axis=(-2,-1)) for x in (a,b,a-b)]
    blocks=abs(SITES[:,None]-STATIONS).argmin(axis=1)
    support=sum(np.median((a-b)[:,:,blocks==i,:],axis=(-2,-1))>0 for i in range(5))
    wins=[np.sum(z[...,None]>r,axis=-1) for r in np.split(margins,2)]
    ok=(u>.20)&(z>.10)&(support>=4)&(wins[0]>=31)&(wins[1]>=31)
    assert np.isfinite(u).all() and np.isfinite(v).all()
    return dict(utc=u,view=v,margin=z,support=support,translated=wins[0],
                brightness=wins[1],passed=ok,successes=int(ok.sum()),
                median=[float(np.median(x)) for x in (u,v,z)])

def verify(got,reference):
    a,b=reference['utc'],reference['view']
    for k,v in zip(['utc','view','margin','translated','brightness','support'],
                   [a['corr'],b['corr'],a['margin'],*a['wins'],a['sections']]):
        np.testing.assert_allclose(got[k],v,atol=1.e-10,rtol=0)
    assert np.all(got['passed']==a['passes'])


def run(d):
    inputs(d)
    c=timing(d)
    cal=read(d/'bridge_tandem_response.json')
    original=read(d/'bridge_tandem_scores.json')
    assert original['measurement']==sha((d/'bridge_tandem_histories.json').read_bytes())
    assert cal['passes'] and original['plan']==sha(RULE.read_bytes())
    by={}
    for code in PAIRS[1:]:
        q,scales,epsilon=prepare(d,code,c[code],cal['geometry'][code])
        rows={}
        for mag in CONFIG['factor']:
            row={kind:metrics(q,mag,kind) for kind in ['moving','still']}
            if not mag:
                for r in row.values():verify(r,original['scopes'][code]['phase']['decision'])
            print(code,mag,[(k,v['successes'],round(v['median'][0],5)) for k,v in row.items()],flush=True)
            rows[str(mag)]=row
        by[code]=dict(scales=scales,max_corr_error=epsilon,results=rows)
        del q
    joint={}
    for m in CONFIG['factor']:
        k=str(m)
        n={a:int(np.logical_and.reduce([v['results'][k][a]['passed'] for v in by.values()]).sum())
           for a in ['moving','still']}
        n['pass_rule']=bool(n['moving']>=.90*64 and n['still']<=.05*64)
        joint[k]=n
    keys=[m for m in CONFIG['factor'] if joint[str(m)]['pass_rule']]
    print(joint)
    out=d/'bridge_tandem_mixture.json'
    dump(out,dict(plan=sha(PLAN.read_bytes()),original=sha((d/'bridge_tandem_scores.json').read_bytes()),
                  calibration=sha((d/'bridge_tandem_response.json').read_bytes()),joint=joint,
                  first_passing=keys[0] if keys else None,pairs=by,
                  labels='Matrices index reflection phase at the first and second spacecraft. Median fields list same time, same angle and paired difference. Scales describe the absolute mean divided by median amplitude.',duration_s=WIDTH,step_s=STEP))
    print(sha(out.read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    run(p.parse_args().folder)
