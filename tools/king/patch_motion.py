"""One localized moving return in a measured complex scene. Controlled additions only.
Plan https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690385565
Products and orbit sources are in tools/replay/inputs.json.
"""
import edges as e
from edges import np,fft,m,s,SEL,REPLAY
from pathlib import Path
import sys,hashlib,argparse,json,time
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7690385565'
DATES=('20240916','20241004')
SITES=(0,31,27)
WIDTHS=('original',4)
START=(0,90,180,270)
MM=.001

def file_sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def prep(root,day):
    d=e.open_inputs(root,day)
    scene=d['scene']
    data=d['data']
    shape=d['spectrum'].shape
    u=fft.fftfreq(shape[0],d['spacing'][0])[:,None]
    v=fft.fftfreq(shape[1],d['spacing'][1])[None,:]
    k0=2*scene.collect['radar']['center_frequency']/m.core.C
    mask=d['times']>=0
    row=d['fine'][0][:,12,0]
    col=d['fine'][1][:,0,16]
    lo=np.floor(data['native_row_col'].min(axis=0)).astype(int)-[660,148]
    img=scene.read(lo,shape)
    assert np.array_equal(np.stack([row,col],axis=1)+lo,np.floor(data['native_row_col'][SEL])+1)
    ref=img[d['fine']].copy()
    np.testing.assert_array_equal(np.median(abs(ref)**2,axis=(1,2)),d['power'])
    den=e.energy(fft.ifft2(mask.astype('F'),workers=1)[np.arange(-12,12)[:,None],np.arange(-16,16)[None,:]])
    scl=np.sqrt(e.energy(ref[0])/den)
    original=np.mean(abs(ref[0])**2)
    en=data['east_north'][SEL]
    gap=np.linalg.norm(en[:33,None]-en[None,-32:],axis=-1).min(axis=1)
    assert gap.argmin()==31
    # interpolation uses dense orbit samples rather than a straight tone or a fit to measured shifts.
    t=np.linspace(0,scene.T,8193)
    angles=m.core.steering(scene,t,data['lat_lon_hae'][list(SITES)])*(43/.48)
    ph=m.core.steering(scene,data['look_times'],data['lat_lon_hae'][:33])*(43/.48)
    y=s.center(np.exp(1j*data['adjacent_along'][:,:33]*(43/.48)))
    meta=dict(day=day,input_sha256=d['source']['input_sha256'],metadata_sha256=d['source']['metadata_sha256'],
        measured_shift_sha256=d['source']['output_sha256'],shape=list(shape),spacing_m=d['spacing'].tolist(),
        row_col=np.c_[row[:33],col[:33]].tolist(),nearest_reference_m=gap.tolist(),
        k0=float(k0),rms_King=float(original**.5),static_spectrum_magnitude=float(scl),
        support_count=int(mask.sum()),point_peak=float(mask.mean()*scl))
    d.update(meta=meta,u=u,v=v,k0=k0,mask=mask,row=row,col=col,ref=ref,scl=scl,angle_times=t,angles=angles,ph=ph,y=y)
    return d

def screen(d,site):
    theta=d['angles'][:,SITES.index(site)]
    az=d['row'][site]
    rg=d['col'][site]
    ramp=-2j*np.pi*(d['u']*az*d['spacing'][0]+d['v']*rg*d['spacing'][1])
    ramp=np.exp(ramp)*d['mask']*d['scl']
    plane=fft.ifft2(ramp,workers=1)
    fine=plane[d['fine']]
    np.testing.assert_allclose(e.energy(fine[site]),e.energy(d['ref'][0]),rtol=5.e-7)
    p=np.interp(d['times'],d['angle_times'],theta)
    truth=m.core.steering(d['scene'],d['data']['look_times'],d['data']['lat_lon_hae'][site:site+1])[:,0]*(43/.48)
    diff=float(abs(np.interp(d['data']['look_times'],d['angle_times'],theta)-truth).max())
    assert diff<1.e-5
    where=np.unravel_index(abs(plane).argmax(),plane.shape)
    assert np.all(np.array(where)==[az,rg])
    assert abs(plane[az,rg]-d['meta']['point_peak'])<5.e-7
    return ramp,p,dict(site=site,phase_interpolation_max_rad=diff,
        static_fine_energy=float(e.energy(fine[site])),static_fine_nearest_reference_ratio=float(max(e.energy(z)for z in fine[-32:])/e.energy(fine[site])),
        angles_rad=[float(theta[0]),float(theta[-1])],cycles=float(np.ptp(theta)/(2*np.pi)))

def add(d,ramp,base,variant,psi):
    if variant=='static':return ramp.astype('F')
    phase=base+np.deg2rad(psi)
    if variant=='move':
        factor=np.exp(-2j*np.pi*MM*(d['u']*np.cos(phase)+(d['k0']+d['v'])*np.sin(phase)))
    else:
        assert variant=='brightness'
        factor=1+2*np.pi*MM*d['k0']*np.sin(phase)
        assert factor.min()>0.
    return (ramp*factor).astype('F')

def tracking(d,spectrum,width):
    cr,fi=d['coarse'],d['fine']
    prev=None
    history=[]
    for t in d['data']['look_times']:
        _,w=e.taper(d,t,width)
        img=d['inverse'](spectrum*w)
        state=fft.fft2(img[cr],axes=(1,2),workers=2),img[fi]
        if prev is not None:
            history.append(m.pair(prev,img,state[0],fi))
        prev=state
    return tuple(map(np.asarray,zip(*history)))

def tracking_cached(d,folder,spec,width,name):
    path=folder/(name+'.npz')
    sig=hashlib.sha256(spec.tobytes()+str(width).encode()+d['source']['input_sha256'].encode()).hexdigest()
    if not path.exists():
        st=time.monotonic()
        shift,quality,coarse,phase=tracking(d,spec,width)
        assert np.isfinite(shift).all()
        part=path.with_suffix('.partial.npz')
        np.savez_compressed(part,signature=np.array(sig),shift=shift,quality=quality,coarse=coarse)
        part.replace(path)
        print(name,round(time.monotonic()-st,2),float(abs(shift).max()),flush=True)
    with np.load(path,allow_pickle=False)as z:
        assert z['signature'].item()==sig
        v=z['shift']*d['spacing']
        assert v.shape==(192,65,2)
        med=np.median(v[:,-32:],axis=1)
        return dict(x=v[:,:,0]+1j*v[:,:,1],median=med[:,0]+1j*med[:,1],
           quality=np.median(z['quality'],axis=0),nonzero=np.any(z['coarse']!=0,axis=2).sum(axis=0))

def center(v):
    return v-v.mean(axis=0)
def estimate(x,a,L):
    y=s.whiten(center(x),L)
    u=s.whiten(a,L)
    dot=np.sum(y*u.conj(),axis=0)
    a2=s.norm2(u)
    y2=s.norm2(y)
    return dot/a2,abs(dot)**2/a2/y2

def pair(z):return [float(np.real(z)),float(np.imag(z))]
def ranks(x,j):return int((x<x[j]).sum())
def score(d,bg,meas,power,j,compare,psi,mode):
    # New covariance is estimated from the measured reference channels after their own updated median removal, irrespective of which median is applied at a test site.
    a=d['y']
    changed=meas['x']-meas['median'][:,None]
    newL=e.factors(changed)
    L=bg['L']
    result={}
    for prefix,med in [('fresh',meas['median']),('frozen',bg['median'])]:
        x=meas['x'][:,:33]-med[:,None]
        rms=np.sqrt(np.mean(abs(x)**2,axis=0))
        for name,factor in [('fresh',newL),('frozen',L),('ordinary',None)]:
            coef,q=estimate(x,a,factor)
            r,p,z=ranks(q,j),ranks(power[:33],j),ranks(rms,j)
            result[prefix+'_'+name]=dict(focus=float(q[j]),beaten=r,rms_rank=z,power_rank=p,gate=r>=31 and r>max(p,z),
                              beta_mm=pair(1e3*coef[j]))
    refs=meas['x'][:,-32:]-compare['x'][:,-32:]
    targ=meas['x'][:,j]-compare['x'][:,j]
    pos=np.exp(1j*(d['ph'][:,j]+np.deg2rad(psi)))*MM
    aim=np.diff(pos)
    response={}
    for name,factor in [('original',L),('ordinary',None)]:
        desired=estimate(aim,a[:,j],factor)[0]
        if name=='original':
            assert abs(desired)>1e-6
        proj={}
        for key,delta in [('frozen',targ),('fresh',targ-(meas['median']-compare['median']))]:
            if e.energy(delta)>0:
                b,q=estimate(delta,a[:,j],factor)
                proj[key]=dict(ratio=pair(b/desired),match=float(q))
            else:proj[key]=dict(ratio=[0.,0.],match=None)
        response[name]=dict(unsmoothed_beta_mm=pair(1e3*desired),**proj)
    return dict(variant=mode,drive_deg=psi if mode!='static' else None,
       median_correlation=float(meas['quality'][j]),coarse_points=int(meas['nonzero'][j]),coarse_total=int(np.sum(meas['nonzero'])),
       median_intensity=float(power[j]),comparison='unmodified scene'if mode=='static'else'added static point',
       reference_effect=dict(max_rms_mm=float(1.e3*np.sqrt(np.mean(abs(refs)**2,axis=0).max())),
           median_shift_rms_mm=float(1.e3*np.sqrt(np.mean(abs(meas['median']-compare['median'])**2))),
           target_rms_mm=float(1.e3*np.sqrt(np.mean(abs(targ)**2)))),
       delta=response,results=result)

def sensitivity(rows):
    table={}
    for key in rows[0]['results']:
        counts={}
        for mode in ('move','brightness','static'):
            sub=[r for r in rows if r['variant']==mode]
            assert len(sub)==(4 if mode=='static'else 16)
            sets=[r['results'][key] for r in sub]
            counts[mode]=dict(n=len(sets),top=sum(q['beaten']>=31 for q in sets),gate=sum(q['gate']for q in sets),
                    median_rank=float(np.median([q['beaten']for q in sets])))
        counts['passes']=counts['move']['top']>=12 and counts['brightness']['top']<=4 and counts['static']['top']<=1
        table[key]=counts
    return table

def site_run(d,folder,width,j,bg):
    ramp,p,metadata=screen(d,j)
    rows=[]
    groups={}
    for mode in ['static','move','brightness']:
        for phi in ([0] if mode=='static'else START):
            model=add(d,ramp,p,mode,phi)
            point=fft.ifft2(model,workers=1)[d['fine']]
            for alpha in START:
                key=f"{d['day']}_{width}_{j}_{mode}_{phi}_{alpha}"
                rot=np.complex64(np.exp(1j*np.deg2rad(alpha)))
                z=d['spectrum']+rot*model
                assert z.dtype==np.complex64
                power=np.median(abs(d['ref']+rot*point)**2,axis=(1,2))
                meas=tracking_cached(d,folder,z,width,key)
                if mode=='static':groups[alpha]=meas
                baseline=bg if mode=='static'else groups[alpha]
                entry=score(d,bg,meas,power,j,baseline,phi,mode)
                entry.update(scatter_deg=alpha,added_fine_energy=float(e.energy(point[j])),
                    spectrum_energy_ratio=float(e.energy(model)/e.energy(ramp)),spectrum_change_ratio=float(e.energy(model-ramp)/e.energy(ramp)))
                rows.append(entry)
    return {**metadata,'width':width,'summary':sensitivity(rows),'rows':rows}

def run(args):
    args.cache.mkdir(parents=True,exist_ok=True)
    data=dict(plan=PLAN,earlier=e.PLAN,sources={k:file_sha(REPLAY/k)for k in ('measure.py','score.py','slc_core.py')},days={},tests=[])
    for width in WIDTHS:
        for day in DATES:
            d=prep(args.root,day)
            data['days'][day]=d['meta']
            bg=tracking_cached(d,args.cache,d['spectrum'],width,day+'_'+str(width)+'_bg')
            bg['L']=e.factors(bg['x']-bg['median'][:,None])
            if width=='original':
                obs=d['data']['adjacent_shift'][:,SEL]*d['spacing']
                np.testing.assert_allclose(bg['x'],obs[:,:,0]+1j*obs[:,:,1],atol=1e-5,rtol=1e-4)
            for j in SITES:
                row=site_run(d,args.cache,width,j,bg)
                row.update(day=day)
                data['tests'].append(row)
                print('done',day,width,j,row['summary']['fresh_fresh'],flush=True)
                if len(data['tests'])==len(DATES)*len(WIDTHS)*len(SITES):
                    data['decision']={str(w):{str(t):all(q['summary']['fresh_fresh']['passes']for q in data['tests']if q['width']==w and q['site']==t)for t in SITES}for w in WIDTHS}
                    data['primary']=data['decision']['original']['0']
                part=args.out.with_suffix('.partial')
                part.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
                part.replace(args.out)
            d['scene'].f.close()
            del d
    print(file_sha(args.out),data['decision'])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    run(p.parse_args())

