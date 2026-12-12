"""Separate stochastic recovery from the sinusoidal sensitivity check. See noise-plan.json and the cited public protocols."""
from response import *
from gram import load_products,numerator
from challenge import tally
import argparse,math,time

PFILE=HERE/'noise-plan.json'
PLAN=read(PFILE)
assert sha(PFILE)=='78690e671eafe776fb69ea0550da7c6abd4d29db7bf89b82244789ab4bc62112'
def check_source(work):
    r=read(HERE/'validate.json')
    assert r['accepted'] and r['detector']==sha(HERE/'response.py')
    assert r['tile']==sha(work/'tile.json')
    return dict(plan=sha(PFILE),inputs=sha(HERE/'input.json'),validated=sha(HERE/'validate.json'),program=sha(Path(__file__)),
        detector=sha(HERE/'response.py'),products=sha(HERE/'gram.py'),batch=sha(HERE/'challenge.py'),bank=sha(work/'products.json'))

class Oscillators:
    def __init__(self,t,det):
        # changing the time origin changes a seeded realization even after rescaling its RMS.
        df=1/(len(t)*det.dt)
        self.f=np.arange(.05,12.,df/8)
        self.tones=np.exp(2j*np.pi*np.outer(t,self.f))
        self.grid=np.arange(1,int(12./(df/4))+1)*(df/4)
        self.power=np.exp(-2j*np.pi*np.outer(self.grid,t))
    def gen(self,f0,q,start,n=20):
        rng=np.random.default_rng(start) if isinstance(start,int) else start
        a=rng.standard_normal((n,2,len(self.f)))
        w=(a[:,0]+1j*a[:,1])/(f0*f0-self.f**2+1j*f0*self.f/q)
        d=self.tones.dot(np.ascontiguousarray(w.T)).real
        d-=d.mean(axis=0)
        d/=np.sqrt(np.mean(d**2,axis=0))
        assert np.max(np.abs(np.mean(d**2,axis=0)-1))<1e-10
        return d
    def fraction(self,d,window):
        power=abs(self.power.dot(d))**2
        return power[between(self.grid,window)].sum(axis=0)/power.sum(axis=0)

def phase(d,a):
    return np.exp(1j*a*d/(np.sqrt(2)*UM))-1
def create(products,d,a,kind):
    assert kind in ['rigid','whole','ramp']
    w=phase(d,a)
    return {k:numerator(products[k],phase(d,a*(j+1)/4)if kind=='ramp'else w,kind=='whole')for j,k in enumerate(NAMES)}
def metrics(parts,det):
    v=pooled(parts)
    hi,lo=[det.excess(scale(parts[k]))for k in ['N4','N2']]
    return det.metrics(v,hi,lo)
def off_checks(work,t,products,det,osc):
    # first establish parity on the masked positive-side 3.3c control, including the author's random stream.
    rows=[]
    ok=True
    for q,offset,p,m,share in PLAN['off_P_M_fraction']:
        seed=330000+q+offset
        width=q*3.3/2.3 if offset else q
        waveforms=osc.gen(3.3,width,seed)
        pool=create(products,waveforms,150.,'rigid')
        y=pooled(pool)
        row={}
        if q==20 and not offset:
            test={}
            for name in NAMES:
                ts,s,r=series(work,name)
                assert np.array_equal(ts,t)
                test[name]=direct(s,r,phase(waveforms,150.))
                del s,r
            err=np.max(abs(pooled(test)-y))
            assert err<1e-8
            literal=det.offband(pooled(test))['positive']
            row['direct_maximum_history_error']=err
        nm=det.offband(y)['positive']
        def totals(s):
            return [int((s[z]>cut).sum())for z,cut in [('P',2.237),('M',2.873),('P',2.164),('M',2.850)]]
        cnt=totals(nm)
        if q==20 and not offset:
            row['direct_counts']=totals(literal)
            assert cnt==row['direct_counts']
        pm,mm=[np.median(nm[k]) for k in ('P','M')]
        f=osc.fraction(waveforms,(det.f[det.twin][0],det.f[det.twin][-1])).mean()
        valid=bool(cnt==[20]*4 and abs(pm-p)<.025 and abs(mm-m)<.025 and abs(share-f)<.003)
        ok &= valid
        row.update(q_nominal=q,q_actual=width,seed=seed,offset=offset,median_P=pm,median_M=mm,share=f,
                   tabulated=[p,m,share],errors=[pm-p,mm-m,f-share],counts=cnt,accepted=valid)
        rows.append(row)
        print(q,offset,cnt,round(pm,4),round(mm,4),round(f,5),valid,flush=True)
    return dict(accepted=ok,rows=rows,order='P Gaussian, M Gaussian, P pooled, M pooled')
def wilson(h,n):
    z=1.959963984540054
    p=h/n
    offset=z*math.sqrt(p*(1-p)/n+z**2/(4*n**2))
    return [max(0.,(p+z*z/(2*n)-offset)/(1+z*z/n)),min(1.,(p+z*z/(2*n)+offset)/(1+z*z/n))]
def run_res(waveform,products,det,osc,um,kind,save_draws=True):
    fraction=osc.fraction(waveform,(2.06,2.60))
    x=metrics(create(products,waveform,um,kind),det)
    x.update(share=fraction,max_um=um*np.max(abs(waveform),axis=0)/np.sqrt(2))
    out=dict(counts=tally(x),per_draw={key:x[key] for key in ['P','M','P3','M3','delta','limit','H1','K1','H2','K2','max_um','share']}if save_draws else {})
    return out
def pack(results):
    cat=lambda key:np.concatenate([s['per_draw'][key]for s in results])
    n=len(cat('P'))
    counts={}
    for k in results[0]['counts']:
        a=np.concatenate([s['counts'][k]for s in results])
        assert len(a)*20==n
        successes=int(a.sum())
        ci=wilson(successes,n)
        counts[k]=dict(hits=successes,of=n,per_batch=a,at_least_19=int((a>=19).sum()),wilson95=ci,
                      excludes_point_95=bool(.95<ci[0] or .95>ci[1]))
    return dict(counts=counts,percentiles_5_50_95={key:np.percentile(cat(key),[5,50,95])for key in results[0]['per_draw']})
def exercise(args,t,products,det,osc):
    check=check_source(args.work)
    validated=read(args.control)
    assert validated['anchors']==check and validated['checks']['accepted']
    check['offband']=sha(args.control)
    rows=[]
    for q in PLAN['Qs']:
        for f in [2.30,2.06,2.09,2.60]:
            for offset in [50,0]:
                seed=int(round(f*1000))*100+q+offset
                z=osc.gen(f,q,seed)
                conditions=[(150.,'rigid')]
                if f==2.30:conditions+=[(v,'rigid') for v in PLAN['other_um']]+[(150.,'whole'),(150.,'ramp')]
                for um,kind in conditions:
                    d=run_res(z,products,det,osc,um,kind)
                    rows.append(dict(q=q,f0=f,um=um,kind=kind,offset=offset,seed=seed,**pack([d]),per_draw=d['per_draw']))
                print(q,f,offset,'ok',time.strftime('%H:%M:%S'),flush=True)
    extra=[]
    for q in PLAN['Qs']:
        seed=PLAN['seed_add']+q
        rng=np.random.default_rng(seed)
        parts=[]
        for j in range(0,PLAN['batch_count'],5):
            stream=osc.gen(2.3,q,rng,100)
            part=run_res(stream,products,det,osc,150.,'rigid')
            parts.append(part)
        agg=pack(parts)
        packed=np.column_stack([np.concatenate([p['per_draw'][k] for p in parts])for k in ['P','M','delta','limit','H1','K1','H2','K2','share']])
        hit=(packed[:,0]>2.164)|(packed[:,1]>2.850)
        detail=[dict(i=int(i),P=packed[i,0],M=packed[i,1],share=packed[i,-1]) for i in np.flatnonzero(~hit)]
        extra.append(dict(q=q,seed=seed,**agg,first_rule_misses=detail))
        print('Q',q,'criterion 1',int(hit.sum()),'all',agg['counts']['complete']['hits'],flush=True)
    return dict(anchors=check,scope='Reconstructed 4 October 2024 west-face tile, response to imposed motion only. Intervals are for independent draws from the stated simulations, not the population of acquisitions. A separate outcome remains mandatory on real measurements.',trials=rows,replication=extra)

def main(args):
    check=check_source(args.work)
    t,products=load_products(args.work)
    det=Detector(t)
    osc=Oscillators(t,det)
    if args.control:
        out=exercise(args,t,products,det,osc)
    else:
        out=dict(anchors=check,checks=off_checks(args.work,t,products,det,osc))
    save(args.out,simple(out))
    print(sha(args.out))
    if not args.control and not out['checks']['accepted']:raise ValueError('Check control and stop')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--control',type=Path)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())

