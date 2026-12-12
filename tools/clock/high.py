"""High-frequency joint sideband probe. Read motion-plan.json and the method field in the output."""
from motion_io import run,bins,inject,win,perturbation,PLAN,CENTERS,INJECT_PHASE,np,metric
from scipy.linalg.blas import zgemm
from time import monotonic

CENTRAL=np.array(PLAN['high_candidate_hz'])
OFF=np.r_[0,PLAN['off_hz']]
F=(CENTRAL[:,None]+OFF).ravel()
NOTES="""In each successive 250 ms block (final one may be short), fit z=A+B cos+C sin to complex samples at the actual midtimes. Separate least squares for each frequency. Form q=(sum n conj(A) B, sum n conj(A) C)/sum n abs(A)^2 over blocks with n pulses. The real pair is amplitude modulation. The imaginary pair is phase modulation, in the small perturbation limit. Report both norms, phase pair and split direction cosine. Split is at the block edge nearest the middle. Compare the phase norm to the 16 changes of frequency and 32 neighbors. A perfectly static additive point model is a diagnostic, not the full imaging physics."""


def regress(t,z):
    # estimate A jointly with sidebands. A constant can project into the probes under nonuniform sampling.
    w=2*np.pi*t[:,None]*F
    c=np.cos(w)
    s=np.sin(w)
    m=np.stack([c.mean(0),s.mean(0)])
    c-=m[0]
    s-=m[1]
    aa=np.sum(c*c,axis=0)
    ar=np.sum(c*s,axis=0)
    rr=np.sum(s*s,axis=0)
    det=aa*rr-ar*ar
    assert min(det)>0
    u=np.asfortranarray(np.r_[c.T,s.T],np.complex128)
    h=zgemm(1.,u,z.astype(np.complex128,order='F'))
    a,b=np.split(h,2)
    ca=(rr[:,None]*a-ar[:,None]*b)/det[:,None]
    cb=(aa[:,None]*b-ar[:,None]*a)/det[:,None]
    const=z.mean(axis=0,dtype=np.complex128)-m[0,:,None]*ca-m[1,:,None]*cb
    return const,ca,cb,min(det)/(len(t)/2)**2


def effects(t,z):
    ix=bins(t,.25)
    n=np.diff(ix)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]/2))
    assert cut>=3 and len(n)-cut>=3 and abs(t[ix[cut]]-t[-1]/2)<.126
    shape=(2,len(F),z.shape[1])
    ab=np.zeros(shape+(2,),complex)
    norm=np.zeros(shape)
    dets=[]
    error=0.
    tic=monotonic()
    for j,(p,q) in enumerate(zip(ix,ix[1:])):
        a,b,c,det=regress(t[p:q],z[p:q])
        dets.append(det)
        if j in {0,cut-1,len(n)-1}:
            for i in (0,2*len(OFF),len(F)-1):
                th=2*np.pi*t[p:q]*F[i]
                direct=np.linalg.lstsq(np.c_[np.ones(q-p),np.cos(th),np.sin(th)],z[p:q,::27],rcond=None)[0]
                cols=np.stack([a[i,::27],b[i,::27],c[i,::27]])
                err=np.linalg.norm(cols-direct)/np.linalg.norm(direct)
                error=max(error,err)
                assert err<5.e-9,err
        h=int(j>=cut)
        norm[h]+=(q-p)*abs(a)**2
        ab[h,:,:,0]+=(q-p)*np.conj(a)*b
        ab[h,:,:,1]+=(q-p)*np.conj(a)*c
        if (j+1)%32==0:print(j+1,len(n),round(monotonic()-tic,2),flush=True)
    assert np.min(norm)>0
    u=ab.sum(axis=0)/norm.sum(axis=0)[:,:,None]
    d=metric(ab[0].imag,ab[1].imag)
    return u.reshape(len(CENTRAL),len(OFF),-1,2),d.reshape(len(CENTRAL),len(OFF),-1),dict(
        first_half_blocks=cut,second_half_blocks=len(n)-cut,split_time_s=t[ix[cut]],
        min_samples=n.min(),max_samples=n.max(),last_samples=n[-1],min_normalized_det=min(dets),direct_error=error)


def measure(t,y,k,source):
    z,levels,tests=inject(t,y,k,high=True)
    q,d,method=effects(t,z)
    amplitude=np.linalg.norm(q.real,axis=-1)
    phase=np.linalg.norm(q.imag,axis=-1)
    desired=np.array([np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)])
    def describe(f,a):
        return dict(phase_rad=phase[f,0,a],amplitude=amplitude[f,0,a],pair=q[f,0,a].imag,split_cos=d[f,0,a],
          nominal_mm=phase[f,0,a]/k,detune_wins=int(np.sum(phase[f,0,a]>phase[f,1:,a])))
    groups={}
    n_gates=[]
    action=[]
    for i,(a,name) in enumerate(zip(CENTERS,PLAN['sites'])):
        rows={}
        for f,hz in enumerate(CENTRAL):
            stat=describe(f,a)
            stat['neighbor_wins']=win(phase[f,0,a:a+33])
            stat['neighbors']=phase[f,0,a+1:a+33]
            stat['detuned']=phase[f,1:,a]
            gates=dict(phase_larger=stat['phase_rad']>stat['amplitude'],detuned=stat['detune_wins']==16,
                neighbors=stat['neighbor_wins']>=31,split=stat['split_cos']>=.8)
            stat.update(gates=gates,all_gates=all(gates.values()),bright=describe(f,272+i),vacuum=describe(f,288+i))
            n_gates.append(list(gates.values()))
            rows[str(hz)]=stat
        f=int(np.flatnonzero(CENTRAL==12500)[0])
        series=[]
        for cfg in tests:
            j=cfg['dynamic']+i
            quiet=cfg['static']+i
            ph=metric(q[f,0,j].imag,desired)
            val=perturbation(phase[f,0,j]/k,phase[f,0,quiet]/k,cfg,ph>=.8)
            stat=describe(f,j)
            pass_full=bool(stat['phase_rad']>stat['amplitude'] and stat['detune_wins']==16 and stat['split_cos']>=.8 and
                np.sum(stat['phase_rad']>phase[f,0,a+1:a+33])>=31)
            val.update(phase_cos=ph,phase_vs_amplitude=phase[f,0,j]/amplitude[f,0,j],split_cos=d[f,0,j],passes_full_rule=pass_full)
            series.append(val)
            action.append(val)
        groups[name]=dict(tests=rows,injected_median_level=levels[i],injections=series)
    counts=np.array(n_gates)
    totals=dict(checks=len(counts),passing_per_gate=dict(zip(gates,counts.sum(0).tolist())),
                pass_at_least_three=int((counts.sum(1)>=3).sum()),all_four=int(counts.all(1).sum()),
                sensitivity=sum(bool(row['recovered']) for row in action),trials=len(action),
                full_injections=sum(bool(row['passes_full_rule']) for row in action))
    external={str(hz):[dict(site=a,reference=describe(f,264+a),bright=describe(f,280+a)) for a in range(8)] for f,hz in enumerate(CENTRAL)}
    return dict(input=source,blocks=method,detune_hz=OFF[1:],groups=groups,equipment=external,totals=totals)


if __name__=='__main__':run(__file__,measure,NOTES)

