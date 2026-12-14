"""Measure sensitivity to point amplitude in Giza clutter.
https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7694455763
Use the same public images as centroid_transfer.py, locations and predictions in its dated output files.
"""
import centroid_transfer as c
from centroid_transfer import np,Path,argparse,read,dump,TAU,sha,DATES,m,REPLAY,s,sleep
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7694455763'
GAINS=(1.,10.,30.,100.,300.,1000.,3000.,10000.)
def lag(a,b):
    # a gain changes the lag by a constant, cross and square term, before the argument is taken.
    prod=a[:,:,1:]*b[:,:,:-1].conj()
    z=prod.sum(1)
    return z[:,:-2]+z[:,1:-1]+z[:,2:]

def evaluate(K,z,site,gain,table,rule,old):
    i=int(np.argmin(abs(rule['f']-old['prediction'])))
    n=rule['radius']
    d=rule['shifts'][i]
    # Direct product and the independent quadratic form must reproduce the same phase and spectral shares.
    raw=c.curve(z,rule)
    q=np.angle(K[0]+gain*(K[1]+gain*K[2]))/TAU
    err=float(np.max(abs((raw-q+.5)%1.-.5)))
    assert err<1.e-7
    with np.errstate(all='ignore'):
        spec=abs(rule['wave']@(q-q.mean(0)))**2
    assert np.isfinite(spec).all()
    v=spec/spec.sum(0)
    ix=np.arange(len(v))
    a=v[ix,n-rule['shifts']]
    b=v[ix,n+rule['shifts']]
    score=np.minimum(a,b)
    k=int(score.argmax())
    outcome=dict(predicted=dict(peak_hz=rule['f'][k],max_score=score[k]))
    r=c.evaluate(outcome,old['prediction'],rule,site,old['lines'])
    if gain<=10:
        assert k==int(np.argmin(abs(rule['f']-table['predicted']['peak_hz'])))
        for name in ('beat','hit','passes','passes_010'):
            assert r[name]==table[name]
        assert abs(table['predicted']['max_score']-score[k])<1.e-9
    return dict(gain=gain,site=site,peak_hz=rule['f'][k],max_score=score[k],fixed=score[i],
                error_cycles=err,**r)

def powers(B,rule,pred):
    n=rule['radius']
    i=np.argmin(abs(rule['f']-pred))
    d=rule['shifts'][i]
    # Three lag products cover four successive filtered samples, summed across all range lines.
    return [float(np.sum(abs(B[:,:,j:j+4])**2)) for j in (n-d,n,n+d)]

def scan(date,root,data):
    old=read(data/('centroid_'+date+'.json'))
    source=read(REPLAY/(date+'-source.json'))
    ice=date=='20250602'
    sub=root/'ICEYE' if ice else root
    assert m.sha(sub/source['product'])==source['input_sha256']==old['source']
    assert m.sha(sub/source['metadata'])==source['metadata_sha256']==old['metadata']
    sc=m.ice.Iceye(sub) if ice else m.core.Scene(sub/source['product'])
    try:
        rule=c.prepare(c.clock(sc,ice))
        assert np.allclose(rule['f'],old['clock']['frequencies'],rtol=0.,atol=1.e-10)
        lines=c.slab(sc,ice,np.array(old['positions']),rule)
    finally:sc.f.close()
    base={j:c.filtered(lines[j],rule,True)[0]for j in [0,31]}
    pred=old['prediction']
    answers=[]
    for given in old['sensitivity']:
        kind=given['kind']
        rms=given['radial_rms_mm']
        deg=given['start_phase_deg']
        P=c.model(rule,pred,kind,rms,deg)
        solo=c.scores(P[:,None,:],rule)['predicted']
        assert abs(solo['max_score']-given['isolated']['predicted']['max_score'])<1e-9
        for site,b in base.items():
            p=np.zeros_like(b)
            p[:,1,:]=P*lines[site,1,rule['indices']==0][0]
            K=[lag(b,b),lag(p,b)+lag(b,p),lag(p,p)]
            factor=np.array(powers(p,rule,pred))/powers(b,rule,pred)
            for gain in GAINS:
                t=next((y for y in given['doses'] if y['site']==site and y['amplitude_gain']==gain),None)
                ans=evaluate(K,b+gain*p,site,gain,t,rule,old)
                answers.append(dict(kind=kind,rms=rms,deg=deg,power_ratio=gain**2*factor,**ans))
            sleep(.015)
    return dict(date=date,old_hash=sha((data/('centroid_'+date+'.json')).read_bytes()),
                prediction=pred,step=rule['meta']['step_hz'],rows=answers)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['root','data','out']:p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    result=dict(plan=PLAN,power_ratio_order=['negative offset','centre','positive offset'],
                method='Filtered isolated addition over measured power in the local 3 by 4 support. Neither the complex gain nor the radar intensity specifies the physical drive below a surface.',scenes={})
    for date in DATES:
        s1=result['scenes'][date]=scan(date,a.root,a.data)
        rows=s1['rows']
        print(date,max(r['error_cycles']for r in rows),len(rows))
        for kind in ('phase','amplitude','static'):
            for rms in (c.RMS if kind!='static' else [0.]):
                q=[r for r in rows if r['kind']==kind and r['rms']==rms]
                print(kind,rms,[(sum(r['hit']for r in q if r['gain']==g),sum(r['passes']for r in q if r['gain']==g))for g in GAINS])
        dump(a.out,result)
if __name__=='__main__':main()
