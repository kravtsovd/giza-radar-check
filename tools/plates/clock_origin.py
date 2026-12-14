"""Recover the relation between a Fourier row, Doppler rate and hypothetical travel time.
https://github.com/kravtsovd/giza-radar-check/issues/40
Requires numpy. The orbit comparison needs scipy. Accepts --root for the published package, --archives for the
three optional pinned author tarballs, --fetch to retrieve them from arXiv.
Only selected text members are read. No code from an archive is executed.
"""
from pathlib import Path
import argparse,hashlib,json,re,tarfile,urllib.request
import numpy as np
TWO=2*np.pi
OBS='data/evidence/depth-audit/observations.json'
OBS_SHA='a4d5453c814089b3b6d2e5b5d67a54d013d87273c70cb56539e69b46b7ba54f2'
RECORD='tools/plates/views/phase147/evidence.json'
CHECK='tools/khafre/protocol.json'
SITES='tools/replay/geography.py'
CLOCK={'historical_center_and_gap':{'source':'geo-retest/slc_core.py','source_sha256':'74c6b2cde17375437fffcbb67ef9386c4cd5413e64b72df850140aa7daeb89fd','lines':[68,71]},
       'historical_sampling':{'source':'depth-audit/replay.py','source_sha256':'dfacc62db99f49d40c8cf81c415ea37fd64a92866f14247795b24db8fdfb4c8e','lines':[137,160]},
       'check_from_public_telemetry':'tools/replay/inputs.json','alternative_axis':'tools/replay/measure.py'}
SPEED,FREQ=6000.,25000.
WAVELENGTH=SPEED/FREQ
FIRST=(-.236044,.236044)
def digest(data):
    return hashlib.sha256(data).hexdigest()

def check_tex(sources,folder,fetch):
    # Match archive hashes before reading the three members and only report the labels and factors.
    out={}
    for id in ['O20','V1','K1']:
        opt=sources[id]['tex']
        file=folder/(id+'.tar')
        if not file.exists() and fetch:
            assert opt['url'].startswith('https://arxiv.org/src/')
            with urllib.request.urlopen(opt['url'],timeout=90)as f:b=f.read(opt['bytes']+1)
            assert len(b)==opt['bytes'] and digest(b)==opt['sha256']
            file.write_bytes(b)
        assert digest(file.read_bytes())==opt['sha256']
        with tarfile.open(file,'r:*')as archive:
            member=archive.getmember(opt['member'])
            assert member.isfile()and 0<member.size<10**6
            raw=archive.extractfile(member).read()
        rows=raw.decode('latin1').splitlines()
        loc=[i for i,l in enumerate(rows,1) if re.search(r'\\label\{Eq_(?:31|35|34)\}',l)]
        labels=[re.search(r'\\label\{(Eq_\d+)\}',rows[i-1]).group(1)for i in loc]
        assert loc==opt['label_lines'] and labels==['Eq_31','Eq_35','Eq_34']
        phase=[''.join(rows[i-1].split())for i in opt['phase_rows']]
        coeffs=[v for l in phase for v in re.findall(r'\\pi(f_1|k_\{z_2\}|k_\{z_\{k-1\}\})tz_',l)]
        assert len(coeffs)==6
        out[id]=dict(source=opt['url'],archive_sha256=opt['sha256'],member=opt['member'],
                     raw_member_sha256=digest(raw),label_rows=loc,labels=labels,
                     phase_factor_count=len(coeffs),coefficients=sorted(set(coeffs)),
                     phase_rows=opt['phase_rows'],time_multipliers=sum(v.count('tz_')for v in phase))
    return out

def text_scale(rows):
    matches=[]
    for row in rows:
        v,f,r,a=[row[k]for k in ['v_m_s','f_ref_Hz','R_m','A_m']]
        dz=v*r/(2*f*a)
        assert abs(dz-row['delta_m'])<1e-7
        matches.append(dict(source=row['source'],v_m_s=v,assumed_Hz=f,range_m=r,aperture_m=a,
                            spacing_m=dz,constant_velocity_round_trip_s=2*dz/v,
                            synthetic_two_way_frequency_span_Hz=v/(2*dz)))
    return matches

def footprint(site,protocol):
    # Ground distances from the survey reference in geography.py. This is not a 648 m observation at a shaft.
    origin=np.array([29+58/60+45.05570/3600,31+8/60+3.11209/3600])
    phi=np.deg2rad(origin[0])
    q=1-.0066943799901413165*np.sin(phi)**2
    ne=np.pi/180*6378137*np.array([(1-.0066943799901413165)/q**1.5,np.cos(phi)/np.sqrt(q)])
    en=((np.array(site[:2])-origin)*ne)[::-1]
    king=np.array([(-2.73558+7.74954)/2,(-13.6398-8.39724)/2])
    sq=np.array(protocol['coordinates']['gpmp_nw_ne_se_sw'])-protocol['coordinates']['origin_gpmp']
    khafre=((np.array(protocol['coordinates']['origin_lat_lon'])-origin)*ne)[::-1]+np.mean(sq,axis=0)
    dist=float(np.linalg.norm(khafre-en))
    assert dist>400 and np.linalg.norm(en)<45
    return dict(khufu_center_distance_m=float(np.linalg.norm(en)),historic_map_point_en_m=en.tolist(),
                replay_king_distance_m=float(np.linalg.norm(en-king)),khafre_center_distance_m=dist,
                method='Local WGS84 tangent plane, approximate center of four registered corners, ignores vertical differences.')

def effect(beta,y):
    # Remove both columns from the data AND from each atom, so the competing fits are nested.
    scale=beta/(TWO*WAVELENGTH)
    period=1/np.mean(np.diff(scale))
    basis=np.linalg.qr(np.column_stack([np.ones(len(y)),beta]))[0]
    def detrend(x):
        return x-np.einsum('ij,j...->i...',basis,np.einsum('ij,i...->j...',basis,x))
    error=detrend(y)
    def gains(atoms):
        fit=detrend(atoms)
        return np.abs(np.einsum('i,ij->j',error.conj(),fit))**2/np.sum(np.abs(fit)**2,axis=0)/np.vdot(error,error).real
    depths=np.arange(52000,80001)/100.
    idx=np.where(depths==648)[0].item()
    score=np.concatenate([gains(np.exp(1j*TWO*np.outer(scale,chunk)))for chunk in np.array_split(depths,28)])
    check=float(gains(beta[:,None]**2)[0])
    z=648.
    atom=np.exp(1j*beta*z/WAVELENGTH)
    gain=float(gains(atom[:,None])[0])
    mirror=np.exp(-1j*beta*z/WAVELENGTH)
    near=np.exp(1j*beta*(z+period)/WAVELENGTH)
    def sim(a,b):return float(abs(np.vdot(a,b))/len(a))
    def nested(column):
        x=np.column_stack([basis,column])
        res=y-np.einsum('ij,j->i',x,np.linalg.lstsq(x,y,rcond=None)[0])
        return float(1-np.vdot(res,res).real/np.vdot(error,error).real)
    # Use a complex nuisance amplitude. A signed real sinusoid spans both quadratures.
    real=np.c_[atom.real,atom.imag]
    grid=np.linspace(-1,1,len(y))
    def err(A):
        v=np.linalg.lstsq(A,y,rcond=None)[0]
        return np.linalg.norm(y-np.einsum('ij,j->i',A,v))**2
    other=np.column_stack((np.ones_like(grid),grid))
    time_gain=1-err(np.column_stack((other,atom)))/err(other)
    assert np.all(np.isfinite(score)) and float(np.max(score))<=1+1e-12
    assert abs(gain-nested(atom))<1e-11 and abs(gain-score[idx])<1e-11
    return dict(gain_648=gain,gain_648_row_index_trend=float(time_gain),gain_quadratic=check,gain_648_real_two_quadratures=nested(real),
                interval=[520.,800.],step_m=.01,best_m=float(depths[score.argmax()]),
                best_gain=float(score.max()),median_gain=float(np.median(score)),
                sign_similarity=sim(atom,mirror),one_mean_period_similarity=sim(atom,near),
                rows=len(beta),raw_proxy_norm_m=float(np.linalg.norm(y)),
                half_double_scale_difference=float(np.max(abs(atom-np.exp(1j*beta*(2*z)/(2*WAVELENGTH))))),
                n_periods_to_648=float(648/period)),score,depths
def from_telemetry(root,case,meta,fetch):
    # The numerator is a signed along-track displacement. Elevation is a different direction in the normal plane.
    from scipy.interpolate import CubicHermiteSpline
    name=case['product']+'_extended.json'
    spec,=[v for v in json.loads((root/'tools/replay/inputs.json').read_bytes()) if v['relative_path']==name]
    assert spec['sha256']==case['meta_sha256'] and spec['url'].startswith('https://capella-open-data.s3.us-west-2.amazonaws.com/')
    p=meta/name
    if not p.exists()and fetch:
        with urllib.request.urlopen(spec['url'],timeout=45)as r:b=r.read(2**20)
        assert digest(b)==spec['sha256']
        p.write_bytes(b)
    raw=p.read_bytes()
    assert digest(raw)==spec['sha256']
    c=json.loads(raw)['collect']
    def seconds(t):
        return float((np.datetime64(t.rstrip('Z'))-np.datetime64(c['start_timestamp'].rstrip('Z')))/np.timedelta64(1,'s'))
    total=seconds(c['stop_timestamp'])
    states=c['state']['state_vectors']
    orbit=CubicHermiteSpline([seconds(v['time'])for v in states],[v['position']for v in states],[v['velocity']for v in states])
    lat,lon=np.radians(case['site_lat_lon_HAE'][:2])
    up=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    e2=.0066943799901413165
    prime=6378137/np.sqrt(1-e2*up[2]**2)
    target=(prime+case['site_lat_lon_HAE'][2])*up
    target[2]-=prime*e2*up[2]
    middle=orbit(total/2)
    def unit(v):
        return v/np.linalg.norm(v)
    los=unit(middle-target)
    v=orbit(total/2,1)
    az=unit(v-los*np.dot(los,v))
    elev=unit(up-los*np.dot(los,up))
    sin_theta=np.linalg.norm(np.cross(los,up))
    def observed(frac,normal):
        points=orbit(total*(.5+np.linspace(-frac,frac,50)))
        b=np.einsum('ij,j->i',points-middle,normal)
        return 4*np.pi*b/(sin_theta*np.linalg.norm(points-target,axis=1))
    beta=np.array(case['steering_numerator'])
    rec=observed(FIRST[1],az)
    other=observed(.5,az)
    err=float(np.max(np.abs(beta-rec)))
    assert err<1e-12
    proj=observed(FIRST[1],elev)
    old,alt=map(lambda x:float(np.ptp(x)),[rec,proj])
    return dict(telemetry=spec['url'],sha256=spec['sha256'],orbit_rows=len(states),P1_max_absolute_difference=err,
                using_full_collection_max_absolute_difference=float(np.max(abs(beta-other))),
                relative_velocity_elevation_component=float(np.dot(az,elev)),numerator_span_along=old,numerator_span_elevation=alt,
                along_to_elevation_span_ratio=old/alt,along_width_m=TWO*WAVELENGTH/old,
                elevation_width_m=TWO*WAVELENGTH/alt,
                interpretation='Nominal widths from first-to-last angular aperture, with the same assumed wavelength. These two physical hypotheses must be distinguished before assigning depth.')
def sweep(case,protocol):
    beta=np.array(case['steering_numerator'])
    y=np.array(case['displacement_real_m'])+1j*np.array(case['displacement_imag_m'])
    n=len(beta)
    assert len(y)==n==50 and np.all(np.diff(beta)>0)
    full=float((np.datetime64(case['UTC'][1][:-1])-np.datetime64(case['UTC'][0][:-1]))/np.timedelta64(1,'s'))
    t=full*(.5+np.linspace(*FIRST,n))
    step=float(np.mean(np.diff(t)))
    dt=float(np.ptp(t))
    rate=1/step
    phase=beta/(TWO*WAVELENGTH)
    fref=phase*SPEED/2
    df=float(np.mean(np.diff(fref)))
    dz=SPEED/(2*df*n)
    center_span_dz=SPEED/(2*np.ptp(fref))
    z=648.
    cycles_step=float(z*np.mean(np.diff(phase)))
    unfolded=cycles_step*rate
    folded=unfolded-round(unfolded/rate)*rate
    assert abs(1/(n*dz)*z-cycles_step)<1e-12
    cross_check=[]
    for zv in [0.,43.,648.,1200.]:
        for q in [1,2]:
            effective=phase*SPEED/q
            tau=q*zv/SPEED
            err=np.max(abs(np.exp(1j*TWO*effective*tau)-np.exp(1j*beta*zv/WAVELENGTH)))
            cross_check.append(float(err))
    score,c,d=effect(beta,y)
    # Time-dependent alternatives in the proposed explanations. No new measurement enters either re-labelling.
    cumulative=(beta-beta[0])[1:]
    delta=np.diff(beta)
    eta=t[1:]-t[0]
    def gainclock(b):
        span=float(np.ptp(b))
        return dict(n=len(b),span_rad_at_648_m=span*z/WAVELENGTH,center_span_bin_m=(TWO*WAVELENGTH/span if span>1e-11 else None),
                    max_deviation_from_constant=float(np.max(abs(b-np.mean(b)))))
    span=float(np.ptp(beta))
    clock=dict(cumulative=gainclock(cumulative),increment=gainclock(delta),
               incremental_elapsed_then_divided=gainclock(delta*eta/eta),
               cumulative_elapsed_then_divided=gainclock(cumulative*eta/eta),
               incremental_divided_by_step=gainclock(delta*eta/step),
               fixed_increment_with_same_elapsed=gainclock(np.full_like(delta,span/(n-1))*eta/eta),
               note='Each input here has 49 entries. t=0 is excluded. Multiplying by elapsed time and dividing by the same elapsed time preserves the chosen input exactly.')
    return dict(product=case['product'],footprint=footprint(case['site_lat_lon_HAE'],protocol),nominal_collect_s=full,
           first_last_proxy_centers_s=[float(t[0]),float(t[-1])],proxy_center_span_s=dt,
           row_step_s=step,proxy_row_rate_Hz=rate,paired_gap_s=.024932*full,
           assumed_speed_m_s=SPEED,assumed_wavelength_m=WAVELENGTH,assumed_frequency_Hz=FREQ,
           equivalent_two_way_bandwidth_Hz=float(np.ptp(fref)),mean_frequency_step_Hz=df,
           equivalent_one_way_bandwidth_Hz=float(2*np.ptp(fref)),periodic_Fourier_grid_m=dz,
           grid_if_first_to_last_m=float(center_span_dz),mean_repeat_m=n*dz,
           at_648=dict(cycles_per_step=cycles_step,bulk_rate_Hz=unfolded,folded_rate_Hz=folded,
                       individual_rates_hz_minmax=[float(q)for q in (np.diff(phase)*z/step).take([np.argmin(np.diff(phase)),np.argmax(np.diff(phase))])],
                       delay_2z_v_s=2*z/SPEED),
           max_error_over_eight_parameterizations=max(cross_check),
           depth_multipliers=clock,single_component=score),c,d

def study(root,archives,fetch,meta):
    def read(rel):return json.loads((root/rel).read_bytes())
    cases=read(OBS)
    assert digest((root/OBS).read_bytes())==OBS_SHA
    model=read(RECORD)
    protocol=read(CHECK)
    assert len(cases)==2 and cases[0]['site_lat_lon_HAE']==cases[1]['site_lat_lon_HAE']
    passes,curves,depths=zip(*[sweep(a,protocol)for a in cases])
    a,b=curves
    data=dict(scope='Two archived complex image offset proxies over the Khufu footprint. Neither trace samples a surveyed Khafre shaft or the proprietary author measurement.',
              conventions='beta=4*pi*Bperp/(range*sin(theta)). Phase in radians is beta*z/lambda. Equivalent f_eff=beta*v/(2*pi*q*lambda), delay=q*z/v. The equivalent band is calculated, never observed. The archived P1 proxy clock is a choice of centers, distinct from pulse frequency and independent temporal resolution.',
              observations=OBS,sha256=OBS_SHA,clock=CLOCK,clock_note='See the P1 bank in the historical replay, fractional half-window .236044 and paired separation .024932.',
              geometry=[SITES,CHECK],nuisance='Separate complex constant and linear term in beta per trace. Gain is fractional reduction of remaining squared error. Both proxies combine image axes as real and imaginary offsets. This is not an interferometric complex phase measurement.',
              additional_evidence=RECORD,article_arithmetic=text_scale(model['checks']['resolution_rows']),
              proxy=passes,similarity_of_depth_curves=float(np.corrcoef(a,b)[0,1]),
              other_pass_gains_at_maximum=[float(b[a.argmax()]),float(a[b.argmax()])])
    if meta is not None:data['orbit']=[from_telemetry(root,case,meta,fetch) for case in cases]
    if archives is not None:data['tex']=check_tex(model['sources'],archives,fetch)
    return data
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--archives',type=Path)
    ap.add_argument('--meta',type=Path)
    ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    r=study(args.root,args.archives,args.fetch,args.meta)
    s=json.dumps(r,indent=2,allow_nan=False)
    if args.out:args.out.write_text(s+'\n')
    else:print(s)
