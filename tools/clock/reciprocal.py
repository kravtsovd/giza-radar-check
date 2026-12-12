"""Test a nominated quadrature pattern across time and radio frequencies. See transfer-phase-plan.json."""
from motion_io import data,read,Path,ArgumentParser,CENTERS,PLAN,ROOT,np,json,unpack,filehash,DAYS,metric,INJECT_PHASE
from blockfit import fit,cross,transfer,F0,C,trajectory
import hashlib

METHOD="""Estimate normalized real and imaginary sidebands in the training subset. Multiply the imaginary pair by test/training RF frequency. Regress the held samples in every 0.25 s block on one fixed template 1+i(q_c cos+q_s sin). Only its complex level is free. The stationary comparator has one free complex level per block. Gain is the fractional residual energy decrease on held pulses. The amplitude competitor uses the training real pair instead. The time direction order is early to late, late to early. The band order is lower to upper, upper to lower. Crossed predictions train early then late in each direction. Unit conversions for mixed scatterers are algebraic equivalents only."""
NOTES="""All fitting uses actual pulse times. No separate correction estimated from the test image enters these fits. Across bands the same clock is assumed. Changes in scatterer phase center, range response or local multipath can decorrelate a ground signal. The two bands cover the same scene. The tests are diagnostics, not independent replications."""


def single(row,i):
    return {k:v[i] for k,v in row.items()}


def rank(row,a):
    wins={}
    for k in ['phase_rad','phase_component','carrier_fraction','carrier_rms','max_block_power','eff_blocks','min_cos','direction']:
        wins[k]=int((row[k][a]>row[k][a+1:a+33]).sum())
    for k in ['time_gain','amp_gain']:
        v=np.min(row[k],axis=1)
        wins[k]=int((v[a]>v[a+1:a+33]).sum())
    return wins


def expanded(full,lo,hi,both,i):
    return dict(wide=single(full,i),lower=single(lo,i),upper=single(hi,i),rf=single(both,i),
                location_pass=full['passes'][i] and both['band_pass'][i])


def verify(full,day):
    orig=read(ROOT/'high-results.json')['records'][day]['groups']
    errors=[]
    for name,a in zip(PLAN['sites'],CENTERS):
        orig0=orig[name]['tests']['12500']
        errors.extend(abs(full['phase_rad'][a:a+33]-np.r_[orig0['phase_rad'],orig0['neighbors']]))
        errors.append(abs(orig0['split_cos']-full['direction'][a]))
        errors.extend(abs(full['pair'][a]-orig0['pair']))
    assert np.max(errors)<1e-8
    return np.max(errors)


def compare_nuisance(t,y,k,day):
    rows=[]
    orig=read(ROOT/'high-results.json')['records'][day]['groups']['King']['tests']
    for freq in (list(PLAN['high_candidate_hz'])+[F0+df for df in PLAN['off_hz']]):
        z,_=fit(t,y[:,0:1],k,f=freq)
        result=single(transfer(z,k),0)
        if freq in PLAN['high_candidate_hz']:ref=orig[str(int(freq))]['phase_rad']
        else:ref=orig['12500']['detuned'][PLAN['off_hz'].index(int(freq-F0))]
        assert abs(result['phase_rad']-ref)<1.e-8
        rows.append(dict(hz=freq,**result))
    return rows


def cases(wide,lo,hi,both,configs):
    rows=[]
    expected=[np.sin(INJECT_PHASE),np.cos(INJECT_PHASE)]
    for cfg in configs:
        j=cfg['ix']+np.arange(len(CENTERS))
        s=cfg['static']+np.arange(len(CENTERS))
        y=wide['equivalent_mm'][j]
        z=wide['equivalent_mm'][s]
        cosine=metric(wide['pair'][j],np.array(expected))
        registered=(abs(y/cfg['mm']-1)<=.25)&(z<cfg['mm']*.25)&(cosine>=.8)
        passed=wide['passes'][j]&both['band_pass'][j]
        all_go=wide['passes'][j]&lo['passes'][j]&hi['passes'][j]&both['all_four'][j]
        false=wide['passes'][s]&both['band_pass'][s]
        rows.append(dict(db=cfg['db'],peak_mm=cfg['mm'],phase0=cfg['phase'],wide_response_mm=y,stationary_mm=z,
            phase_cosine=cosine,measured=registered,time=wide['passes'][j],rf=both['band_pass'][j],both=passed,all=all_go,static_both=false,
            total=int(passed.sum()),total_static=int(false.sum()),king=expanded(wide,lo,hi,both,j[0])))
    return rows


def get(args,day):
    t,y,kw,ref=data(args.work,day)
    loc=args.work/'bands'/day
    manifest=read(loc/'record.json')
    assert manifest['template']==filehash(ROOT/'transfer-phase-plan.json') and manifest['code']==filehash(ROOT/'two_band.py')
    assert manifest['sample_sha256']==filehash(loc/'bands.npy') and manifest['time']==ref['time'] and manifest['base']==ref['series']
    assert manifest['raw_in_separate_bands'] and filehash(loc/'run.json')==manifest['run_sha256']
    assert manifest['date']==day
    z=np.load(loc/'bands.npy',mmap_mode='r',allow_pickle=False)
    kl,kh=np.asarray(manifest['nominal_hz'])*4*np.pi/(1000*C)
    w,config=fit(t,y[:,:264],kw,True)
    print(day,'wide',flush=True)
    l,c1=fit(t,z[:,:,0],kl,True)
    h,c2=fit(t,z[:,:,1],kh,True)
    assert config==c1==c2
    print(day,'split',flush=True)
    whole=transfer(w,kw)
    low=transfer(l,kl)
    high=transfer(h,kh)
    other=cross(l,h,kl,kh)
    err=verify(whole,day)
    members={}
    for name,i in zip(PLAN['sites'],CENTERS):
        r=slice(i+1,i+33)
        members[name]=dict(**expanded(whole,low,high,other,i),rank=rank(whole,i),
            neighbors_both=whole['passes'][r]&other['band_pass'][r],neighbors_time=whole['time_gain'][r],
            neighbors_band=other['band_gains'][r],neighbors_cos=other['cosine'][r],neighbors_phase=whole['phase_rad'][r],
            neighbors_absolute=whole['phase_component'][r],neighbors_level=whole['carrier_rms'][r])
    probes=cases(whole,low,high,other,config)
    indices=np.arange(264)
    counts={}
    for title,mask in [('centers',CENTERS),('positions',indices)]:
        counts[title]=dict(time=int(whole['passes'][mask].sum()),radio=int(other['band_pass'][mask].sum()),
            both=int((whole['passes'][mask]&other['band_pass'][mask]).sum()),denominator=len(mask))
    counts['control_sensitivity']={k:int(sum(sum(r[k]) for r in probes)) for k in ['measured','time','rf','both','all','static_both']}
    counts['control_sensitivity']['n']=8*len(probes)
    counts['static_unique']=8*len(probes)//2
    print(day,counts,flush=True)
    return dict(source=ref,bands=manifest,prior_error=err,groups=members,King_time=trajectory(w),
           wide_King_other_tones=compare_nuisance(t,y,kw,day),injections=probes,counts=counts)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--days',nargs='+',default=DAYS)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    doc=dict(method=METHOD,limitations=NOTES,
             controls='Frequencies are in hertz. Test peaks are in mm. The same stationary control is paired with 0.1 and 1 mm. The static_both count therefore repeats each stationary control twice. The perturbation is added after range compression. No laboratory displacement is asserted.',
             checksum={p:filehash(ROOT/p) for p in ['transfer-phase-plan.json','blockfit.py','reciprocal.py','motion_io.py']},
             dates={day:get(args,day) for day in args.days})
    args.out.write_text(json.dumps(doc,indent=2,allow_nan=False,default=unpack)+'\n')
    print(filehash(args.out))


