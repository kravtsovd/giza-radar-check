"""Compare independent phase-line tones with the fixed height atom on the same public image products."""
# the two estimators span the same time but do not measure the same physical quantity.
from assess import GRID, trend, oscillations, report, wins, HERE, sha, read, np, dump, argparse, Path, sys, king
from extract import verify_lock
from scipy.signal.windows import tukey
import json

def concentration(x):
    return np.abs(np.exp(1j*x).mean(0))

def quality_summary(t,ph):
    e=trend(t,ph)
    c=concentration(e)
    return dict(mean_unit_phasor=c[0],concentration_rank=wins(c),peer_median=np.median(c[1:]),
                residual_rad_rms=np.sqrt(np.mean(e[:,0]**2)),
                fraction_jump_above_half_pi=np.mean(np.abs(np.diff(ph[:,0]))>np.pi*.5))

def projection(t,x,phase):
    a=trend(t,np.cos(phase))
    b=trend(t,np.sin(phase))
    a/=np.linalg.norm(a,axis=0)
    b=b-a*np.sum(a*b,axis=0)
    b/=np.linalg.norm(b,axis=0)
    y=trend(t,x)
    return (np.sum(a*y,axis=0)**2+np.sum(b*y,axis=0)**2)/np.sum(y*y,axis=0)

def observe(m,scene,ice,pts,width,lo,hi):
    # Center on a single rounded native sample. Using the entire azimuth trace assumes sufficiently point-like scattering.
    rc=np.rint(scene.rpc(pts)).astype(int)
    ext=np.array([0,width//2] if ice else [width//2,0])
    origin=rc.min(0)-ext
    shape=tuple(rc.max(0)+ext-origin+1)
    img=scene.read(origin,shape)
    az,rg=((rc-origin)[:,::-1] if ice else rc-origin).T
    if ice:img=img.T
    data=img[az[:,None]+np.arange(-(width//2),width//2+1),rg[:,None]]
    sp=np.fft.fftshift(np.fft.fft(np.fft.ifftshift(data*tukey(width,.33),axes=1),axis=1),axes=1)
    u=np.fft.fftshift(np.fft.fftfreq(width))
    if ice:
        t=scene.T*(.5+u/scene.fraction)
        unmasked=np.abs(u)<=.5*scene.fraction
    else:
        t=np.fft.fftshift(m.core.support(scene,(width,1))[0][:,0]).astype(float)
        unmasked=np.isfinite(t)
    first,last=u[unmasked].min(),u[unmasked].max()
    margin=.035*(last-first)
    valid=unmasked&(u>first+margin)&(u<last-margin)
    if lo is not None:valid &= (t>=lo)&(t<=hi)
    idx=np.where(valid)[0]
    idx=idx[t[idx].argsort()]
    clock=t[idx]
    phases=np.unwrap(np.angle(sp[:,idx].T),axis=0)
    contrast=abs(data[:,width//2])/np.median(abs(data),axis=1)
    assert np.all(np.diff(clock)>0)
    return clock,phases,dict(native_rc=rc[0],peak_to_median_at_label=contrast[0],contrast_rank=wins(contrast),
                           samples=len(clock),window=[clock[0],clock[-1]],nyquist=.5/np.diff(clock).max())

def baseline(folder):
    bytest={}
    ref=read(folder/'shaker_results.json')
    for row in ref['tests']:
        i=row['trial']
        with np.load(folder/f'shaker{i}.npz',allow_pickle=False) as z:
            t=z['direct_time']
            keep=(t>=z['adjacent_times'].min())&(t<=z['adjacent_times'].max())
            t=t[keep]
            ph=z['direct_mm'][keep,:33]*(2*np.pi*z['reference_kc']/1000)
        f=GRID[GRID<.5/np.diff(t).max()]
        r=report(t,oscillations(t,ph,f),f)
        before=row['same_time_line']
        assert r['peak_hz']==before['peak_hz'] and r['rank_2hz']==before['rank_2hz']
        assert abs(r['score_2hz']-before['score_2hz'])<1e-9
        bytest[i]=dict(**quality_summary(t,ph),peak_hz=r['peak_hz'],rank_at_2hz=r['rank_2hz'])
    return bytest

def describe_phase(m,scene,ice,pts,level,width,lo,hi,training):
    t,y,p=observe(m,scene,ice,pts,width,lo,hi)
    p.update(quality_summary(t,y))
    pred=m.core.steering(scene,t,pts)*level/.48
    f=abs(pred[-1,0]-pred[0,0])/(2*np.pi*np.ptp(t))
    value=projection(t,y,pred)
    c=projection(t,y,2*np.pi*f*t[:,None])
    train=projection(t,y,2*np.pi*training*t[:,None])
    pure=projection(t,np.cos(pred),pred)
    assert min(pure)>.99999999
    freq=GRID[GRID<p['nyquist']]
    s=oscillations(t,y,freq)
    assert np.isfinite(s).all()
    peaks=freq[np.argmax(s,axis=0)]
    p.update(geometric_hz=f,peak=peaks[0],rank_geometry=wins(value),r2_geometry=value[0],
             peer_max_r2=value[1:].max(),rank_constant=wins(c),r2_constant=c[0],
             rank_september_tone=wins(train),r2_september_tone=train[0],rank_2hz=wins(s[freq==2][0]),
             r2_2hz=s[freq==2][0,0],peak_r2=s[:,0].max(),injected_r2_min=min(pure),
             within_tolerance=abs(peaks[0]-f)<=.100000001,frequency_test_available=f<freq.max(),
             n_peers_in_band=int(np.sum(abs(peaks[1:]-f)<=.100000001)),
             match=bool(f<freq.max() and abs(peaks[0]-f)<=.100000001 and wins(value)>=31))
    return p

def process(folder,root,replay):
    for line in (HERE/'giza_line.sha256').read_text().splitlines():
        h,name=line.split()
        king.verify(HERE/name,h)
    verify_lock(replay)
    manifest=king.frozen_manifest()
    sys.path.insert(0,str(replay.resolve()))
    import measure as m
    bytest=baseline(folder)
    limit=min(bytest[j]['mean_unit_phasor'] for j in (2,3))
    rows={}
    trials=read(HERE.parent/'king'/'transfer_plan.json')
    offsets=np.vstack(([0,0],m.geo.ring((8,16,24,32),8)))
    for day,src in manifest['dates'].items():
        for v in src['slc_files']:
            king.verify(root/v['relative_path'],v['sha256'])
        path,=[root/v['relative_path'] for v in src['slc_files'] if v['relative_path'].endswith('.tif')]
        ice=day=='20250602'
        scene=m.ice.Iceye(path.parent) if ice else m.core.Scene(path)
        result={}
        try:
            p=replay/(day+'.npz')
            king.verify(p,src['npz_sha256'])
            with np.load(p,allow_pickle=False) as d:
                orig=d['lat_lon_hae']
                lo,hi=d['adjacent_times'][[0,-1]]
                if day=='20240916':
                    k=d['adjacent_along'][:,0]*43/.48
                    training=abs(k[-1]-k[0])/(2*np.pi*(hi-lo))
            groups={name:(orig[j*33:(j+1)*33],height) for j,(name,height) in enumerate([('King',43.),('Queen',21.),('Subterranean',-30.)])}
            groups['KingElevated']=(m.geo.geographic(offsets+np.array(m.geo.SITES['King'][:2]),m.geo.PAVEMENT+43),43.)
            for name,coord in {**trials['primary'],**trials['controls']}.items():
                if name in ('Khafre','Menkaure'):
                    from transfer import geographic
                    points=geographic(m.geo,name,offsets+coord[:2])
                else:points=m.geo.geographic(offsets+coord[:2],m.geo.PAVEMENT)
                groups[name]=(points,coord[-1])
            for label,(pts,h) in groups.items():
                result[label]={}
                variants=[(513,False),(513,True),(257,False),(1025,False)] if label in ('King','KingElevated') else [(513,False)]
                for width,full in variants:
                    tag='full' if full else str(width)
                    p=describe_phase(m,scene,ice,pts,h,width,None if full else lo,None if full else hi,training)
                    p['at_least_glasgow_reference']=p['mean_unit_phasor']>=limit
                    result[label][tag]=p
            rows[day]=result
            r=result['King']['513']
            print(day,'target',round(r['geometric_hz'],3),'peak',r['peak'],'rank',r['rank_geometry'],'coherence',round(r['mean_unit_phasor'],3),flush=True)
        finally:
            scene.f.close()
    summary=dict(plan_sha256=sha((HERE/'giza_line_plan.json').read_bytes()),code_sha256=sha(Path(__file__).read_bytes()),
       baseline=bytest,minimum_baseline_concentration=limit,training_frequency=training,results=rows,
       pass_transfer=all(rows[i]['King']['513']['match'] for i in ['20241004','20250602']))
    dump(folder/'giza_line.json',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    a=p.parse_args()
    process(a.folder,a.root,a.replay)

