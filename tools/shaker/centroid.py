"""Local lag-one Doppler-centroid estimates from public complex shaker chips.
Test definition: https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7693124041
Candidate observable: https://doi.org/10.1109/TAES.2026.3733933 Eqs. 22-23
Ground curves: https://doi.org/10.1109/ACCESS.2026.3652346 Figs. 10-13, 16-17.
"""
from velocity import np,si,read,layout,signal,Path,source_files,sha,pick,dump,ground,peak,HERE,argparse
from scipy.special import fresnel
import xml.etree.ElementTree as ET

def rate(path,z):
    root=ET.parse(path)
    def get(q):return root.find('.//{*}'+q.replace('/','/{*}'))
    def vec(q):return np.array([float(get(q+'/'+k).text) for k in 'XYZ'])
    r=vec('SCPCOA/ARPPos')-vec('GeoData/SCP/ECF')
    v=vec('SCPCOA/ARPVel')
    a=vec('SCPCOA/ARPAcc')
    dist=np.linalg.norm(r)
    assert abs(dist-float(get('SCPCOA/SlantRange').text))<.1
    unit=r/dist
    k=(float(get('ImageFormation/TxFrequencyProc/MinProc').text)+float(get('ImageFormation/TxFrequencyProc/MaxProc').text))/299792458.
    return -k*((v@v-(v@unit)**2)/dist+a@unit)

def filt(width):
    fp,fs=.45*width,.55*width
    dp=(10**(.01/20)-1)/(10**(.01/20)+1)
    for taps in range(31,504,16):
        try:
            h=signal.remez(taps,[0,fp,fs,.5],[1,0],weight=[1,dp*1.e4],fs=1.,maxiter=64)
        except ValueError:
            continue
        f,r=signal.freqz(h,worN=32768,fs=1.,include_nyquist=True)
        dev=np.max(abs(abs(r[f<=fp])-1))
        side=np.max(abs(r[f>=fs]))
        if dev<=dp and side<=1.e-4:
            return h,dict(taps=taps,absolute_ripple=dev,absolute_stop=side)
    raise ValueError(width)

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/4#issuecomment-7693124041'
ORDERS=np.arange(-2,3)
TAU=2*np.pi

def setup(g,ka,n):
    # adjacent image pixels give the lag. The look times are a separate clock.
    a,b=g['start'],g['end']
    ss=g['spacing']
    span=(b-a)/(1+(n-1)*.05)
    centres=np.linspace(a+span/2,b-span/2,n)
    h,flt=filt(span*ss)
    time=lambda x:np.interp(x/g['kr'],g['slope'],g['t'])
    times=time(centres)
    edges=time(np.asarray([a,b]))
    rate_hz_s=abs(ka)
    bw=np.ptp(edges)*rate_hz_s
    gap=np.maximum(np.minimum(centres-a-span/2,b-centres-span/2),0.)
    gap_hz=bw*gap/(b-a)
    S,C=fresnel(gap_hz/np.sqrt(rate_hz_s/2))
    rho=np.sqrt(2)*np.hypot(.5-S,.5-C)
    use=np.flatnonzero(rho<=10**(-10/20))
    assert len(use)>2 and np.all(np.diff(use)==1)
    if times[-1]<times[0]:use=use[::-1]
    times=times[use]
    assert np.all(np.diff(times)>0)
    meta=dict(bands=n,band_width_cycles_per_pixel=span*ss,edge_times_s=edges,
              chirp_hz_s=ka,total_approx_hz=bw,times_s=times,filters=flt,
              lag1_cycles_per_pixel=centres[use]*ss,edge_bound=rho,look_index=use)
    return h,centres[use]*ss,times,meta

def signal_at(x,rc,h,fc):
    # A four-column convolution scores both the 3 by 3 and centre-only windows without phase wrapping across pixels.
    pad=len(h)//2
    lag=np.arange(-pad-2,pad+2)
    r=rc[:,0,None,None]+np.arange(-1,2)[None,:,None]
    c=rc[:,1,None,None]+lag
    assert r.min()>=0 and r.max()<x.shape[0] and c.min()>=0 and c.max()<x.shape[1]
    patch=x[r,c].astype(np.complex128)
    assert np.isfinite(patch).all()
    phase=np.exp(-1j*TAU*np.outer(lag,fc))
    filt4=np.stack([np.pad(h,(i,3-i))for i in range(4)],axis=1)
    k=phase[:,:,None]*filt4[:,None,:]
    with np.errstate(all='ignore'):
        series=patch.reshape(-1,len(lag))@k.reshape(len(lag),-1)
    assert np.isfinite(series).all()
    z=series.reshape(len(rc),3,len(fc),4).transpose(2,0,1,3)
    # Direct, per-pixel check for centre and far sidebands.
    maxerr=0.
    for p in [0,2,4,len(rc)-1]:
        for j in (0,len(fc)//2,len(fc)-1):
            one=patch[p]*np.exp(-1j*TAU*fc[j]*lag)
            ref=np.stack([np.convolve(v,h,'valid') for v in one])
            err=np.max(abs(z[j,p]-ref))/np.max(abs(ref))
            assert err<1.e-9
            maxerr=max(maxerr,err)
    return z,maxerr

def history(z,single):
    late,early=z[:,:,:,1:],z[:,:,:,:-1]
    if single:
        a=late[:,:,1,1]
        b=early[:,:,1,1]
        prod=a*b.conj()
        norm=abs(a)*abs(b)
    else:
        prod=(late*early.conj()).sum(axis=(2,3))
        norm=np.linalg.norm(late,axis=(2,3))*np.linalg.norm(early,axis=(2,3))
    assert np.all(abs(prod)>0)
    return np.angle(prod)/TAU,abs(prod)/norm

def purity(v):
    y=(np.roll(v,-1,0)+v+np.roll(v,1,0))/3.
    a=np.maximum(0.,y-np.median(y,axis=0))
    assert np.all(a.sum(0)>0)
    s=a/a.sum(0)
    return 1.-(1/(s*s).sum(0)-1)/(len(s)-1)

def spectrum(t,p,truth):
    m=len(t)
    dt=np.mean(np.diff(t))
    tt=t-t.mean()
    f=np.fft.fftfreq(m,dt)
    F=np.exp(-1j*TAU*np.outer(f,tt))
    # Positive Nyquist when m is even and positive bin labels elsewhere.
    pos=np.arange(1,1+m//2)
    freq=abs(f[pos])
    ix=(freq>=.5)&(freq<=5.)
    assert ix.sum()>=2 and .5<=truth<=freq[-1]
    with np.errstate(all='ignore'):
        B=abs(F@p)
        V=abs(F@(p-p.mean(0)))
    assert np.isfinite(B).all() and np.isfinite(V).all()
    a=V[pos,:]
    full=freq[a.argmax(0)]
    top=freq[ix][a[ix].argmax(0)]
    k=np.abs(freq[ix]-truth).argmin()
    energy=a[ix]**2
    share=energy[k]/energy.sum(0)
    assert np.all(np.isfinite(share))
    return dict(bin_hz=freq[0],closest_hz=freq[ix][k],nyquist_hz=.5/dt,
                grid_max_step_error_s=max(abs(np.diff(t)-dt)),grid_max_time_error_s=max(abs(tt-dt*(np.arange(m)-(m-1)*.5))),
                offset_bins=(top-truth)/freq[0],peak_hz=top,wide_hz=full,share=share,
                purity_raw=purity(B),purity_zero_mean=purity(V))

def extended(folder,x,pts,j,row,extra=32):
    # Preserve the 32 comparison points even when a shifted echo's long filter exceeds the old cutout.
    s=201
    n=x.shape[1]
    sides=[(-1,pts[pts[:,1]<s,0]),(1,pts[pts[:,1]+s>n,0])]
    if not any(len(rs) for side,rs in sides):
        return x,pts,[]
    import requests
    from fetch import header
    guard=32
    all_records=[]
    im=np.pad(x,((0,0),(extra,extra)),constant_values=np.nan)
    t=row['test']
    with requests.Session() as session:
        get,etag,xml,z,offset=header(row['url'],row['bytes'],session)
        assert sha(xml)==row['xml_sha256'] and etag==j['etag'] and offset==j['data_offset']
        width=z['NumCols']
        for side,rs in sides:
            for r in np.unique(rs):
                left=-extra if side<0 else n-guard
                r0=j['origin'][0]+r-1
                c0=j['origin'][1]+left
                assert r0>=0 and r0+3<=z['first_segment_rows'] and c0>=0 and c0+extra+guard<=width
                a=offset+8*(r0*width+c0)
                b=a+8*(2*width+extra+guard)
                raw,tag=get(a,b)
                v=np.ndarray((3,extra+guard),dtype='>c8',buffer=raw,strides=(width*8,8))
                assert tag==etag
                old=im[r-1:r+2,extra+left:extra+left+extra+guard]
                mask=np.isfinite(old)
                assert mask.sum()>=3*guard and np.array_equal(old[mask],v[mask])
                old[:]=v
                all_records.append(dict(first_byte=a,exclusive_end=b,row_col=[r0,c0],
                                  overlap_matches=mask.sum(),sha256=sha(raw)))
    return im,pts+np.array([0,extra]),all_records

def result(spec,locations,mode):
    sh=spec['share'].reshape(33,5)
    err=spec['offset_bins'].reshape(33,5)
    win=np.argmax(sh,axis=1) if mode=='best' else np.full(33,2)
    s=sh[np.arange(33),win]
    hits=abs(err[np.arange(33),win])<=1.+1.e-12
    rank=np.sum(s[0]>s[1:])
    target=win[0]
    return dict(index=target,order=ORDERS[target],target_point=locations[target],
                target_peak_hz=spec['peak_hz'][target],target_full_hz=spec['wide_hz'][target],
                target_fraction=s[0],compared=32,beat=rank,hit=hits[0],nearby_hits=hits[1:].sum(),
                target_purity=spec['purity_raw'][target],target_purity_demeaned=spec['purity_zero_mean'][target],
                matched=bool(hits[0] and rank>=31),winning_order=ORDERS[win])

def analysis(folder,old,i,row):
    x,z,j=source_files(folder,row)
    pt=np.asarray(row['candidate_row_col'])-np.asarray(j['origin'])
    base=old['trials'][str(i)]
    truth=base['tests']['phase_positive']['peak_ground']['hz']
    g=layout(z,dict(radial_rms_mm=0))
    ka=rate(folder/f't{i}.xml',z)
    centres=pick(x.T,pt,(z['Grid/Row/SS'],g['spacing']))
    assert np.array_equal(centres+j['origin'],base['source']['position_rc'])
    shifts=np.rint(ORDERS*truth*g['gradient']/g['spacing']).astype(int)
    pts=np.repeat(centres,5,axis=0)
    pts[:,1]+=np.tile(shifts,len(centres))
    output=dict(source=base['source'],ground_peak_hz=truth,side_offsets=shifts,runs={},clock={})
    ext,extended_points,output['extra']=extended(folder,x.T,pts,j,row)
    for n in (100,128):
        h,fc,t,m=setup(g,ka,n)
        q,err=signal_at(ext,extended_points,h,fc)
        m['direct_max_relative_error']=err
        output['clock'][n]=m
        for single in (False,True):
            obs,quality=history(q,single)
            spec=spectrum(t,obs,truth)
            center=result(spec,pts+j['origin'],'center')
            best=result(spec,pts+j['origin'],'best')
            name=str(n)+('_one' if single else '_box')
            output['runs'][name]=dict(target_cycles=obs[:,:5],mean_quality=quality.mean(0),spectra=spec,
                                      center=center,choose_order=best)
            print(i,name,truth,round(spec['bin_hz'],3),*(str((round(float(v['target_peak_hz']),3),int(v['beat']),int(v['nearby_hits']),int(v['order']),v['matched'])) for v in (center,best)))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--velocity',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    _,settings,cases=si.config(args.folder)
    old=read(args.velocity)
    trials={i:analysis(args.folder,old,i,cases[i]) for i in settings}
    assert list(trials)==[2,3,4,5,8,9]
    counts={}
    for name in trials[2]['runs']:
        counts[name]={}
        for mode in ('center','choose_order'):
            rows={i:v['runs'][name][mode]for i,v in trials.items()}
            hits=[i for i,r in rows.items() if r['hit']]
            passes=[i for i,r in rows.items() if r['matched']]
            counts[name][mode]=dict(hits=hits,matches=passes,passes=len(passes)>=5 and {2,3}.issubset(passes))
    print(counts)
    dump(args.out,dict(plan=PLAN,ground=old['source'],velocity_sha256=sha(args.velocity.read_bytes()),
              input_sha256=sha(Path(__file__).read_bytes()),method='lag 1 in each baseband look, cycles per azimuth sample',
              counts=counts,passes=counts['100_box']['center']['passes'],trials=trials))

if __name__=='__main__':
    main()

