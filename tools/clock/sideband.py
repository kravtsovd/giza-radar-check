"""Transfer the amplitude veto to the four remaining frequencies. See sideband-plan.json."""
from carrier import (np,inputs,predict,filehash,Path,ArgumentParser,ROOT,DAYS,CENTERS,PLAN,read,metric,bins,unpack,json)
from carrier_probe import PEAK,PHASE,STEPS,SITES,TYPES,product,compare
from blockfit import estimate

DESIGN=ROOT/'sideband-plan.json'
RULES=read(DESIGN)
CONTROLS=(*TYPES,'opposing')
def fit_case(t,y,k,f):
    # analysis The extra control contributes two equal, opposite sidebands. Keep both estimates so the amplitude veto can be audited independently.
    ix=bins(t,.25)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]/2))
    basis=np.stack([np.sin(PHASE),np.cos(PHASE)],axis=-1)
    targets=(k*PEAK[:,None,None]*basis).reshape(-1,2)
    system=[];raw=[];energy=[]
    for j,(a,b) in enumerate(zip(ix,ix[1:])):
        z=np.asarray(y[a:b,CENTERS],dtype=complex)
        arg=2*np.pi*f*t[a:b]
        X=np.c_[np.ones(len(arg)),np.cos(arg),np.sin(arg)]
        G=np.einsum('ni,nj->ij',X,X)
        obs=product(z,X)
        c=obs[:,0]/len(arg)
        power=(abs(z)**2).sum(0)
        angle=np.einsum('nj,sj->ns',X[:,1:],targets)
        E=np.exp(1j*angle)
        side=1j*angle+np.einsum('nj,sj->ns',X[:,1:],targets[:,::-1]*[1,-1])
        values=[E-1,E,angle,side,1j*angle]
        V=[obs];P=[power]
        for kind,A in zip(CONTROLS,values):
            if kind=='whole':
                v=np.stack([product(A,X[:,i:i+1]*z) for i in range(3)],axis=2)
                p=np.broadcast_to(power,(STEPS,SITES))
            else:
                # Regressions and powers of a perturbed sum can be formed without storing the entire sample cube.
                coeff=product(A,X)
                mix=product(z,A,conj=True).T
                v=obs[None]+coeff[:,None,:]*c[None,:,None]
                p=power[None]+np.sum(abs(A)**2,axis=0)[:,None]*abs(c)**2+2*(mix*c).real
            if j in (0,cut,len(ix)-2):
                for l in (0,8,19,29):
                    series=z*A[:,l:l+1] if kind=='whole' else z+c*A[:,l:l+1]
                    direct=np.einsum('nm,ni->mi',series,X)
                    assert np.max(abs(direct-v[l]))<1.e-7 and np.allclose(np.sum(abs(series)**2,axis=0),p[l],atol=1.e-10,rtol=1.e-10)
            V.append(v.reshape(-1,3))
            P.append(p.ravel())
        system.append(G);raw.append(np.concatenate(V));energy.append(np.concatenate(P))
    G,V,E=map(np.asarray,[system,raw,energy])
    sol=np.einsum('bij,bmj->bmi',np.linalg.inv(G),V)
    out=[]
    for part in [slice(None),slice(0,cut),slice(cut,None)]:
        data=dict(G=G[part],raw=V[part],energy=E[part],g=sol[part],n=np.diff(ix)[part])
        data['beta']=estimate(data)
        out.append(data)
    return out+[k]

def tally(t,parts,day,f,prev):
    sets=[fit_case(t,y,k,f) for y,k in parts]
    phase=predict(sets)
    amp=predict(sets,amp=True)
    pb=phase[1]['fixed']['both']
    ab=amp[1]['fixed']['both']
    out=dict(background=list(np.flatnonzero(pb[:SITES])),after_veto=list(np.flatnonzero((pb&~ab)[:SITES])),tests={})
    original=sets[0][0]['beta'].imag/parts[0][1]
    expected=PEAK[:,None,None,None]*np.stack([np.sin(PHASE),np.cos(PHASE)],axis=1)[None,:,None,:]
    for j,k in enumerate(CONTROLS):
        start=SITES*(1+j*STEPS)
        I=np.arange(start,start+STEPS*SITES).reshape(len(PEAK),len(PHASE),SITES)
        ok,_,_=compare(original[I],expected)
        passed=pb[I]&ok
        retained=passed&~ab[I]
        changed,_,_=compare(original[I]-original[:SITES],expected)
        out['tests'][k]=[]
        for a,level in enumerate(PEAK):
            hits=np.flatnonzero(passed[a])
            kept=np.flatnonzero(retained[a])
            r=dict(level=level,transfer=int(pb[I][a].sum()),hits=len(hits),after_veto=len(kept),
                  king_hits=int(passed[a,:,0].sum()),king_kept=int(retained[a,:,0].sum()),hit_ids=hits,kept_ids=kept,
                  correct_change=int(changed[a].sum()))
            if f==12500 and k in TYPES:
                v=prev['records'][day]['results'][k]['by_phase']
                assert np.array_equal(np.ravel(retained[a]),v['phase_alone'][a])
                assert np.array_equal(np.ravel(passed[a]),v['succeeded'][a])
                assert np.array_equal(np.ravel(changed[a]),v['change'][a])
            out['tests'][k].append(r)
    return out

def main():
    a=ArgumentParser()
    a.add_argument('--work',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    arg=a.parse_args()
    for fn,digest in RULES['prior'].items():assert filehash(ROOT/fn)==digest
    prev=read(ROOT/'carrier-probe.json')
    records={}
    mismatch={}
    for day in DAYS:
        t,parts,ref=inputs(arg.work,day)
        runs={}
        for f in RULES['freq']:
            runs[f]=tally(t,parts,day,f,prev)
            print('Finished',day,f,flush=True)
        records[day]=dict(source=ref,runs=runs)
        # A uniform phase average over one cycle is exact to numerical precision at these small modulation indices.
        points=2*np.pi*np.arange(4096)/4096
        angle=parts[0][1]*PEAK[:,None]*np.sin(points)
        mismatch[day]=np.mean(abs(np.exp(1j*angle)-(1+1j*angle))**2,axis=1)
    summary={}
    for f in RULES['freq']:
        tests={k:[] for k in CONTROLS}
        for k in CONTROLS:
            for i in range(len(PEAK)):
                tests[k].append({a:sum(records[d]['runs'][f]['tests'][k][i][a] for d in DAYS) for a in
                               ('hits','after_veto','transfer','king_hits','king_kept','correct_change')})
        r=tests['coherent'][2];s=tests['sideband'][2]
        rule=bool(r['hits'] and s['hits'] and 10*r['after_veto']>=9*r['hits'] and 5*s['after_veto']<=s['hits'])
        summary[f]=dict(before_after=tests,passes=rule,role='replay' if f==12500 else 'test')
    out=dict(source=RULES['source'][0],plan=filehash(DESIGN),code=filehash(Path(__file__)),
             summary=summary,all_four=all(r['passes'] for r in summary.values() if r['role']=='test'),
             phase_vs_pair_mse_fraction_of_mean_power=mismatch,levels=PEAK,phases=PHASE,sites=PLAN['sites'],
             detail='Hits require fixed transfer plus absolute strength and direction. After veto removes hits with successful fixed amplitude transfer. Indices are phase number times eight plus site number. Only the 1 mm level enters the decision. Comparisons are dependent and describe deliberate tests on existing returns.',
             dates=records)
    arg.out.write_text(json.dumps(out,default=unpack,allow_nan=False,indent=1)+'\n')
    print(filehash(arg.out))
if __name__=='__main__':main()

