"""Antenna-to-pixel sensitivity at eight historical Khafre picks. See apex-plan.json."""
from argparse import ArgumentParser
from tempfile import TemporaryDirectory
from apex_data import HERE,PLAN,ROWS,project,build,Path,finger,json,np,C
from apex_reference import evaluate
GRID=np.arange(.5,3.5+.025/2,.025)
LEV=np.array(PLAN['primary_mm']+[.15,.06])
FREQ=(2.,2.06,2.30,2.60)
PHASE=np.pi/4*np.arange(8)

def transfer(s,disp):
    # analysis A second implementation sums the shifted Hann transform analytically. It retains carrier phase and the two neighboring envelope bins.
    t=s['delay'][:,None]
    tau=disp*.002/C
    n=(s['hi']-s['lo'])[:,None];mid=((s['hi']+s['lo'])//2)[:,None]
    rate=s['df'][:,None]
    x=t*s['nfft']*rate
    bin0=np.floor(x);w=x-bin0
    center=s['lo'][:,None]-mid+(n-1)*.5
    def finite(z):
        return n*np.sinc(n*z)/np.sinc(z)
    def hann(z):
        shift=1/(n-1)
        # Center the cosine at the half-index first. Its two shifted spectra share the same linear phase.
        return np.exp((2j*np.pi)*center*z)*(finite(z)+.5*(finite(z+shift)+finite(z-shift)))/(n-1)
    z=rate*(t+tau)-bin0/s['nfft']
    response=(1-w)*hann(z)+w*hann(z-1/s['nfft'])
    return np.exp(2j*np.pi*tau*s['carrier'].reshape(-1,1))*response

def regress(t,looks,carrier,frequency):
    phase=np.unwrap(np.angle(looks),axis=0)
    x=t-t.mean()
    test=np.r_[GRID,frequency]
    a=np.einsum('f,t->ft',test,2*np.pi*x)
    null=np.c_[np.ones(len(t)),x]
    H=np.broadcast_to(null,(len(a),len(t),2))
    full=np.concatenate([H,np.cos(a)[:,:,None],np.sin(a)[:,:,None]],axis=-1)
    part=np.einsum('ij,jm->im',np.linalg.pinv(null),phase)
    residual=phase-np.einsum('ij,jm->im',null,part)
    norm=(residual**2).sum(0)
    fit=np.einsum('fin,nm->fim',np.linalg.pinv(full),phase)
    diff=phase[None]-np.einsum('fni,fim->fnm',full,fit)
    score=np.maximum(0,1-(diff**2).sum(1)/np.maximum(norm,1e-16))
    score[:,norm<=1e-16]=0
    peak=1000*C/(4*np.pi*carrier)*np.linalg.norm(fit[-1,2:],axis=0)
    return peak,score[-1],GRID[np.argmax(score[:-1],axis=0)]

def assess(s,f,Y,mm,angles):
    t=s['time'];waves=s['carrier']
    w=np.hamming(t.shape[1]);w/=w.sum()
    times=np.einsum('ij,j->i',t,w)
    ray=1/np.ptp(times)
    forecast=np.exp(4j*np.pi/C*waves.ravel()[:,None]*.001*angles[:,1:])
    def readings(z):
        arr=z.reshape(*t.shape,-1)
        look=np.einsum('ijk,j->ik',arr,w)
        norm=np.einsum('ijk,j->ik',abs(arr),w)
        coherence=np.median(abs(look)/np.maximum(norm,1e-20),axis=0)
        return (*regress(times,look,np.median(waves),f),coherence)
    amp,score,best,coh=readings(Y)
    expected=readings(forecast)[0]
    st=amp[0]
    found=amp[1:]
    common=(score[1:]>=.7)&(abs(best[1:]-f)<=ray)
    primary=common&(coh[1:]>=.65)&(abs(found-mm)<=mm*.25)&(st<=mm*.25)
    absolute=common&(abs(found-expected)<=.5)&(st<=.5)
    return dict(amplitude_mm=found,R2=score[1:],best_hz=best[1:],within_width=(abs(best[1:]-f)<=ray),
        coherence=coh[1:],expected_mm=expected,stationary_mm=st,passes=primary,historical=absolute,ray=ray,
        fail_amp=(abs(found-mm)>mm*.25),fail_stationary=st>mm*.25,fail_coherence=coh[1:]<.65,fail_fit=score[1:]<.70)

def wave(s,f,mm,phase):
    t=s['time']
    return np.column_stack([np.zeros(t.size),mm*np.cos(2*np.pi*f*(t.ravel()[:,None]-t.mean())+phase)])

def verify(s,r,main,angles):
    f=PLAN['primary_hz']
    exact=s['real'][:,None]+s['reference']*transfer(s,angles)
    err=float(np.max(abs(s['mixed']-exact))/s['reference'])
    assert err<2e-7
    t=s['time'];fc=s['carrier']
    target=evaluate(s['real'].reshape(t.shape),t,fc,GRID,f)[0]
    assert abs(target['pulse_coherence']-r['real_coherence'])<1e-6
    comparisons=[]
    for j in range(s['mixed'].shape[1]):
        ref=evaluate(s['mixed'][:,j].reshape(t.shape),t,fc,GRID,f)[0]
        z=ref['preset_tone']
        if j:
            for key,value in [('amplitude_mm',z['peak_mm']),('coherence',ref['pulse_coherence']),('best_hz',ref['frequency_hz']),('R2',z['score'])]:
                comparisons.append(abs(main[key][j-1]-value))
        else:comparisons.append(abs(z['peak_mm']-main['stationary_mm']))
    assert max(comparisons)<1e-7
    assert abs(main['amplitude_mm'][0]-r['plant_peak'])<1e-6
    assert abs(main['R2'][0]-r['plant_score'])<1e-6
    assert abs(main['stationary_mm']-r['stationary_peak'])<1e-6
    assert bool(main['historical'][0])==r['hist_pass'] and abs(main['ray']-r['rayleigh'])<1e-8
    return dict(analytical_max_error=err,reference_max_error=float(max(comparisons)),real_coherence=target['pulse_coherence'])

def one(folder,r,kernel):
    s=project(folder,r,kernel)
    mm=np.asarray(PLAN['primary_mm'])
    angles=wave(s,2,mm,0)
    main=assess(s,2,s['mixed'],mm,angles)
    check=verify(s,r,main,angles)
    tests={}
    for f in FREQ:
        x=np.repeat(LEV,len(PHASE));p=np.tile(PHASE,len(LEV))
        d=wave(s,f,x,p)
        y=s['real'][:,None]+s['reference']*transfer(s,d)
        result=assess(s,f,y,x,d)
        if f==2:
            for key in ['amplitude_mm','R2','coherence','expected_mm','passes','historical']:
                assert np.allclose(result[key][::len(PHASE)][:5],main[key],atol=1.e-6,rtol=1.e-6)
        tests[str(f)]={k:(val.reshape(len(LEV),-1) if np.ndim(val)>0 else val) for k,val in result.items()}
    print(r['id'],main['passes'].astype(int).tolist(),main['historical'].astype(int).tolist(),flush=True)
    return dict(id=r['id'],target=r['target'],raw=s['identity'],pulses=s['real'].size,verified_gain=s['gain_check'],
        point_to_median_ratio=s['reference']/np.median(abs(s['real'])),fft_check_count=len(s['checks']),
        fft_max_error=max(s['checks']),checks=check,main=main,additional=tests)

def summary(blocks):
    m=[b['main'] for b in blocks]
    def count(key,i):return sum(int(z[key][i]) for z in m)
    def span(key,i):return [op(z[key][i] for z in m) for op in (min,max)]
    rows=[]
    for i,a in enumerate(PLAN['primary_mm']):
        rows.append(dict(input_mm=a,passes=count('passes',i),historical=count('historical',i),sparse=sum(int(b['passes'][i]) for b in m[:4]),
            dense=sum(int(b['passes'][i]) for b in m[4:]),peak_mm=span('amplitude_mm',i),expected=span('expected_mm',i),
            R2=span('R2',i),coherence=span('coherence',i),best_hz=span('best_hz',i),
            failed=dict(amplitude=count('fail_amp',i),coherence=count('fail_coherence',i),stationary=count('fail_stationary',i),
                        tone=count('fail_fit',i),frequency=len(m)-count('within_width',i))))
    cut=lambda key:min((v['input_mm'] for v in rows if v[key]==8),default=None)
    extra={}
    for f in FREQ:
        tab=np.stack([b['additional'][str(f)]['passes'] for b in blocks])
        extra[str(f)]=dict(phase_by_level=tab.sum(axis=0),all_eight=tab.all(axis=0).sum(axis=1),
            all_four_sparse=tab[:4].all(axis=0).sum(axis=1),all_four_dense=tab[4:].all(axis=0).sum(axis=1))
    return dict(main=rows,min_input_all8=cut('passes'),min_input_all8_absolute=cut('historical'),
        stationary_2hz_mm=[op(z['stationary_mm'] for z in m) for op in (min,max)],additional=extra,
        max_fft_error=max(z['fft_max_error'] for z in blocks),nfft=sum(z['fft_check_count'] for z in blocks),
        max_analytic_error=max(z['checks']['analytical_max_error'] for z in blocks))

def save(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x))

def main():
    p=ArgumentParser()
    p.add_argument('--capella-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    with TemporaryDirectory() as tmp:
        kernel=build(tmp)
        blocks=[one(a.capella_dir,row,kernel) for row in ROWS]
    print(summary(blocks)['min_input_all8'])
    report=dict(source=PLAN['source'],plan=finger(HERE/'apex-plan.json'),inputs=PLAN['picks'],primary=PLAN['primary_mm'],
        frequencies=FREQ,levels=LEV,initial_phase=PHASE,
        code={fn:finger(HERE/fn) for fn in ('apex.py','apex_data.py','apex_reference.py','apex_fx.cpp')},
        note='The 2 Hz zero-phase series was added to raw FX bins pulse by pulse. Additional phases and frequencies use the exact Hann transform. Relative rule primary. Historical label denotes the absolute tolerance from the 2 mm trial extended to each amplitude. No measured motion or buried depth.',
        summary=summary(blocks),blocks=blocks)
    a.out.write_text(json.dumps(report,allow_nan=False,default=save,separators=(',',':'))+'\n')
    print(finger(a.out))
if __name__=='__main__':main()


