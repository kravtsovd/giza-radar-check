"""Fixed coherence, sinusoid and negative controls on actual pulse samples. See motion-plan.json."""
from motion_io import run,bins,inject,win,perturbation,PLAN,CENTERS,PRIOR,LIMIT,np
from scipy.linalg.blas import dgemm

GRID=np.arange(40,401)*.01
FREQ=np.r_[GRID,PRIOR]
F2=int(np.flatnonzero(GRID==2.)[0])
NOTES="""One complex mean per successive 50 ms, including the last partial bin. Time is the mean sample time. Unwrap radians once per series. Remove intercept and slope and regress on the two quadratures, each also detrended. Contrast is partial R squared. Concentration is the modulus of the mean unit phasor after removing the same trend. Rank counts strictly weaker neighbors. Band values maximize partial R squared in the specified band."""


def fit(t,z):
    h=np.unwrap(np.angle(z),axis=0)
    x=np.c_[t*0+1,t-t.mean()]
    def residual(y):
        b=np.linalg.lstsq(x,y,rcond=None)[0]
        return y-np.einsum('ik,kj->ij',x,b),b
    u,b=residual(h)
    theta=2*np.pi*t[:,None]*FREQ
    a=residual(np.cos(theta))[0]
    r=residual(np.sin(theta))[0]
    aa=(a*a).sum(axis=0)[:,None]
    ar=(a*r).sum(axis=0)[:,None]
    rr=(r*r).sum(axis=0)[:,None]
    det=aa*rr-ar**2
    assert np.min(det)>0
    au=dgemm(1.,a,u,trans_a=True)
    ru=dgemm(1.,r,u,trans_a=True)
    ca=(rr*au-ar*ru)/det
    cr=(aa*ru-ar*au)/det
    r2=(ca*au+cr*ru)/(u*u).sum(axis=0)
    assert r2.min()>=-1.e-10 and r2.max()<1.+1e-10
    return dict(concentration=abs(np.exp(1j*u).mean(axis=0)),rms_rad=np.sqrt(np.mean(u*u,axis=0)),
                jumps_half_pi=(abs(np.diff(h,axis=0))>np.pi/2).mean(axis=0),slope_hz=b[1]/(2*np.pi),
                r2=r2,amp_rad=np.hypot(ca,cr),peak_i=np.argmax(r2[:-1],axis=0))


def measure(t,y,k,source):
    y0,levels,tests=inject(t,y,k)
    start=bins(t,.05)
    n=np.diff(start)
    tb=np.add.reduceat(t,start[:-1])/n
    z=np.add.reduceat(y0,start[:-1],axis=0,dtype=np.complex128)/n[:,None]
    del y0
    r=fit(tb,z)
    winpeak=GRID[r['peak_i']]
    power=r['r2']
    amp=r['amp_rad']/k
    c=r['concentration']
    def describe(j):
        best=r['peak_i'][j]
        return dict(concentration=c[j],slope_hz=r['slope_hz'][j],phase_rms_rad=r['rms_rad'][j],large_jump_rate=r['jumps_half_pi'][j],
                 peak_hz=winpeak[j],peak_contrast=power[best,j],exact_contrast=power[-1,j],two_hz=power[F2,j],
                 apparent_exact_mm=amp[-1,j],ratio_to_peak=power[-1,j]/power[best,j])
    groups={}
    action=[]
    for i,(a,name) in enumerate(zip(CENTERS,PLAN['sites'])):
        p=slice(a,a+33)
        top=win(c[p])
        exact=win(power[-1,p])
        near=abs(winpeak[a]-PRIOR)<=.1
        field=(.45,.75) if name=='Forecourt' else (2.,2.6)
        f=np.where((GRID>=field[0]-1e-9)&(GRID<=field[1]+1e-9))[0]
        m=power[f,p].max(axis=0)
        levels_ok=c[a]>=LIMIT
        gates=dict(phase=levels_ok,peak=near,concentration=top>=31,contrast=exact>=31)
        shifts=[]
        for q in tests:
            j=q['dynamic']+i
            l=q['static']+i
            ok=abs(winpeak[j]-PRIOR)<=.1
            row=perturbation(amp[-1,j],amp[-1,l],q,ok)
            row.update(peak_hz=winpeak[j],contrast=power[-1,j],concentration=c[j],
                passes_full_rule=ok and c[j]>=LIMIT and (c[j]>c[a+1:a+33]).sum()>=31 and (power[-1,j]>power[-1,a+1:a+33]).sum()>=31)
            shifts.append(row)
            action.append(row)
        groups[name]=dict(center=describe(a),wins_concentration=top,wins_contrast=exact,wins_2hz=win(power[F2,p]),gates=gates,
            all_gates=all(gates.values()),band_hz=field,band_peak=GRID[f[np.argmax(power[f,a])]],band_max=m[0],band_wins=win(m),
            all_band_members=int(np.sum((winpeak[p]>=field[0]-1e-9)&(winpeak[p]<=field[1]+1e-9))),controls=dict(concentration=c[p][1:],
            prior_contrast=power[-1,p][1:],peak_hz=winpeak[p][1:]),bright=describe(272+i),vacuum=describe(288+i),
            injected_median_level=levels[i],injections=shifts)
    equipment=[dict(site=i,reference=describe(264+i),bright=describe(280+i)) for i in range(8)]
    totals=dict(full=sum(g['all_gates'] for g in groups.values()),primary=groups['King']['all_gates'],
          pass_threshold_per_set=[int(np.sum(c[a:b]>=LIMIT)) for a,b in [(0,264),(264,272),(272,288),(288,296)]],
          best_per_set=[round(float(max(c[a:b])),5) for a,b in [(0,264),(264,272),(272,288),(288,296)]],
          sensitivity=sum(bool(v['recovered']) for v in action),trials=len(action),
          full_injections=sum(bool(v['passes_full_rule']) for v in action))
    return dict(input=source,bin_count=len(n),min_bin=min(n),max_bin=max(n),last_samples=n[-1],nominal_hz=PRIOR,
                threshold=LIMIT,order=['target+control','surface','bright','vacuum'],groups=groups,equipment=equipment,totals=totals)


if __name__=='__main__':run(__file__,measure,NOTES)

