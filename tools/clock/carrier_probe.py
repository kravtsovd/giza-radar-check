"""Challenge the transfer rule at the observed mean levels. See carrier-plan.json, carrier.py."""
from carrier import (np,inputs,score,predict,PLAN_FILE,CONFIG,filehash,Path,ArgumentParser,ROOT,DAYS,CENTERS,
                     PLAN,read,metric,bins,unpack,json,F0)
from scipy.linalg.blas import zgemm
from blockfit import estimate

PEAK=np.array([.1,.3,1.,2.])
PHASE=.37+np.arange(8)*np.pi/4
TYPES=('coherent','whole','amplitude','sideband')
SITES=len(CENTERS)
STEPS=len(PEAK)*len(PHASE)
FRACTION=4
assert len(TYPES)==FRACTION
def product(left,right,conj=False):
    return zgemm(1.,np.asfortranarray(left,dtype=np.complex128),np.asfortranarray(right,dtype=np.complex128),
                 trans_a=2 if conj else 1)

def block(clock,y,k,verify=False):
    # analysis Reuse exact sums of products. The nonlinear phase is evaluated at every pulse, including the two unequal edge blocks.
    theta=2*np.pi*F0*clock
    X=np.c_[np.ones(len(clock)),np.cos(theta),np.sin(theta)]
    G=np.einsum('mi,mj->ij',X,X)
    V=product(y,X)
    base=np.sum(abs(y)**2,axis=0)
    mu=V[:,0]/len(clock)
    arg=theta[:,None]+np.tile(PHASE,len(PEAK))
    peak=k*np.repeat(PEAK,len(PHASE))
    val=peak*np.sin(arg)
    change=np.exp(1j*val)-1
    amp=val.astype(complex)
    side=peak*np.exp(1j*arg)
    raw=[V];energy=[base]
    for kind,B in zip(TYPES,[change,change,amp,side]):
        if kind=='whole':
            u=np.stack([product(B,X[:,j:j+1]*y) for j in range(3)],axis=-1)
            v=V[None,:,:]+u
            e=np.broadcast_to(base,v.shape[:2])
        else:
            v=V[None,:,:]+product(B,X)[:,None,:]*mu[None,:,None]
            c=product(y,B,conj=True).T
            e=base[None,:]+np.sum(abs(B)**2,axis=0)[:,None]*abs(mu)**2+2*(c*mu).real
        if verify:
            for r in [0,10,16,31]:
                trial=y+(y if kind=='whole' else mu)*B[:,r:r+1]
                check=np.einsum('im,ij->mj',trial,X)
                assert np.max(abs(check-v[r]))<1e-7 and np.allclose(np.sum(abs(trial)**2,axis=0),e[r],rtol=1e-10,atol=1e-10)
        raw.append(v.reshape(-1,3))
        energy.append(e.ravel())
    return G,np.concatenate(raw),np.concatenate(energy)

def collect(t,y,k):
    ix=bins(t,.25)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]/2))
    g=[];v=[];e=[]
    for p,(i,j) in enumerate(zip(ix,ix[1:])):
        G,V,E=block(t[i:j],np.asarray(y[i:j,CENTERS],dtype=np.complex128),k,p in [0,cut,len(ix)-2])
        g.append(G);v.append(V);e.append(E)
    G=np.array(g);V=np.array(v);E=np.array(e)
    assert V.shape==(len(ix)-1,SITES*(1+len(TYPES)*STEPS),3)
    coeff=np.einsum('bij,bmj->bmi',np.linalg.inv(G),V)
    series=[]
    for part in [slice(None),slice(0,cut),slice(cut,None)]:
        d=dict(G=G[part],raw=V[part],energy=E[part],g=coeff[part],n=np.diff(ix)[part])
        d['beta']=estimate(d)
        series.append(d)
    return series+[k]

def indices(kind):
    i=SITES+TYPES.index(kind)*STEPS*SITES
    return np.arange(i,i+STEPS*SITES).reshape(len(PEAK),len(PHASE),SITES)

def compare(pair,target):
    strength=np.linalg.norm(pair,axis=-1)/np.linalg.norm(target,axis=-1)
    direction=metric(pair,target)
    ok=(strength>=.5)&(strength<=2)&(direction>=.80)
    return ok,direction,strength

def counts(kind,phase,amp,original):
    idx=indices(kind)
    shape=(len(PEAK),len(PHASE),SITES)
    basis=np.stack([np.sin(PHASE),np.cos(PHASE)],axis=1)
    expected=PEAK[:,None,None,None]*basis[None,:,None,:]
    pair=original[idx]
    ok,cos,mag=compare(pair,expected)
    changed,cc,cm=compare(pair-original[:SITES],expected)
    a=amp[0][idx][:,:,:,0:2,0].min(axis=-1)
    b=phase[0][idx][:,:,:,0:2,0].min(axis=-1)
    fields=dict(time=phase[1]['fixed']['time'][idx],bands=phase[1]['fixed']['radio'][idx],
        both=phase[1]['fixed']['both'][idx],free=phase[1]['free']['both'][idx],
        direction_strength=ok,change=changed,amp_transfer=amp[1]['fixed']['both'][idx],phase_above_amp=b>a)
    fields['succeeded']=ok&fields['both']
    fields['difference_pass']=changed&fields['both']
    fields['phase_alone']=fields['succeeded']&~fields['amp_transfer']
    result=[]
    for i,peak in enumerate(PEAK):
        r={f:int(m[i].sum()) for f,m in fields.items()}
        r.update(peak_mm=peak,n=len(PHASE)*SITES,king_success=int(fields['succeeded'][i,:,0].sum()),
                 king_time=int(fields['time'][i,:,0].sum()),king_rf=int(fields['bands'][i,:,0].sum()),
                 abs_cosine_p50=float(np.median(cos[i])),abs_magnitude_p50=float(np.median(mag[i])),
                 paired_cosine_p50=float(np.median(cc[i])),paired_magnitude_p50=float(np.median(cm[i])))
        result.append(r)
    by_phase={name:[[int(v) for v in row] for row in values.reshape(len(PEAK),-1)] for name,values in fields.items()}
    return dict(counts=result,by_phase=by_phase,shape=shape,columns='For each peak, eight phases in order. Each phase has eight sites in order.')

def run(work,day):
    t,parts,ref=inputs(work,day)
    blocks=[]
    for y,k in parts:
        blocks.append(collect(t,y,k))
    beta=blocks[0][0]['beta'].imag/parts[0][1]
    phase=predict(blocks)
    amp=predict(blocks,amp=True)
    prev=read(ROOT/'carrier.json')['dates'][day]['transfer']
    errors={name:float(np.max(abs(actual[0][:SITES]-np.array(prev[name]['at_centers'])))) for name,actual in
            [('phase',phase),('amplitude',amp)]}
    assert max(errors.values())<1e-9
    unmodified=int(phase[1]['fixed']['both'][:SITES].sum())
    return dict(source=ref,prior_max_error=errors,background_pass=unmodified,
                results={kind:counts(kind,phase,amp,beta) for kind in TYPES})

def main():
    a=ArgumentParser()
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    arg=a.parse_args()
    records={day:run(arg.work,day) for day in DAYS}
    base=sum(d['background_pass'] for d in records.values())
    decisions={}
    for kind in TYPES:
        rows=[]
        for i,peak in enumerate(PEAK):
            lists=[d['results'][kind]['counts'][i] for d in records.values()]
            r={k:sum(u[k] for u in lists) for k in lists[0] if isinstance(lists[0][k],int)}
            king=[u['king_success'] for u in lists]
            r.update(peak_mm=peak,king_per_day=king,passes_numeric_rule=r['succeeded']>=.90*r['n'] and min(king)>=6 and base<=.10*16)
            rows.append(r)
        decisions[kind]=rows
    out=dict(source=CONFIG['sources'][0],plan=filehash(PLAN_FILE),levels=PEAK,phases=PHASE,sites=PLAN['sites'],
        code={name:filehash(ROOT/name) for name in ['carrier_probe.py','carrier.py','blockfit.py','motion_io.py']},
        definition='succeeded requires fixed time and RF transfer plus unpaired direction and strength recovery. difference_pass subtracts the observed wide-band phase pair before a recovery check. A modulation of amplitude is tested separately. The amplitude and sideband controls introduce no physical displacement. Their levels denote algebraic equivalents only.',
        scope='These are controlled perturbations of real, previously used samples. No raw data are replaced. No independent trials, physical limits, new sources of motion or probability are implied.',
        background_positive=base,summary=decisions,records=records)
    arg.out.write_text(json.dumps(out,default=unpack,allow_nan=False,indent=1)+'\n')
    print(filehash(arg.out))
if __name__=='__main__':main()

