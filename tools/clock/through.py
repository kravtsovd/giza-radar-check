"""Independent RF sums and phase comparison to the processed images for the whole recorded aperture."""
from pull import start,MAP,getscene
from native import SHAPE,H,fft,hann,C,coh
from motion_io import data,read,Path,ArgumentParser,CENTERS,PLAN,ROOT,np,json,unpack,filehash,DAYS
import scipy.stats

NOTE="""RF audit recomputes 16 pulse indices by direct summation without compressed envelopes or FFT interpolation. Phase transfer tests one value at the nearest native image sample of each point, retaining its complex phase as the aperture changes. Prediction and reference split the available aperture every 0.004 radians using identical Hann weights. A fixed half width of 0.004 rad follows the older calibration. Each site summary allows one complex gain per pass only. Pooled numbers allow only one per pass across the specified locations. These are related products from the same acquisition. Imperfect relative calibration and nonuniform apodization can reduce the scores."""


def direct(y,info,pvp,bw,half,points):
    ix=np.rint(np.linspace(0,len(y)-1,16)).astype(int)
    iy=info['ix'][ix]
    spec=np.memmap(info['path'],mode='r',dtype='>i2',offset=info['off'],shape=(info['layout']['count'],info['width'],2))
    fc=info['carrier']
    amp=info['w'][ix]
    ref=np.array(info['sc'].g['scene_reference_point_ecef'])
    g=info['sc'].g
    n=np.array(g['ground_plane_normal'])
    ref_plane=np.array(g['slant_plane_normal'])
    a=np.asarray(info['grid_a'])
    r=np.asarray(info['grid_r'])
    targets=ref+a[:,None]*g['col_direction']+r[:,None]*g['row_direction']
    # ground projection acts on the basis, not the changing line of sight.
    targets-=((targets-ref)@n)[:,None]*ref_plane/(n@ref_plane)
    vals=[]
    for i,j in zip(ix,iy):
        start=pvp[j,29]
        df=pvp[j,30]
        freq=start+np.arange(info['width'])*df
        assert abs(fc-freq[len(freq)//2])<1.e-4
        d=0.
        e=0.
        for pos in (pvp[j,1:4],pvp[j,8:11]):
            srp_range=np.linalg.norm(pvp[j,14:17]-pos)
            ray=ref-pos
            ran=np.linalg.norm(ray)
            d=d+(ran-srp_range)+np.einsum('ij,j->i',targets-ref,ray/ran)
            e=e+np.linalg.norm(info['xyz']-pos,axis=1)-srp_range
        dist=np.r_[d,e][points]
        center=freq[abs(freq-fc/info['b'][i]).argmin()]
        w=hann(2*(freq-center)/bw)
        f=freq[w>0]; wt=w[w>0]
        t=spec[j,w>0]
        x=(t[:,0].astype(float)+1j*t[:,1])*(wt/wt.sum())
        e=dist[:,None]*f[None,:]-2*fc*np.r_[r,np.zeros(8)][points,None]
        vals.append(np.einsum('ij,j->i',np.exp((2j*np.pi/C)*e),x))
    got=y[np.ix_(ix,points)]
    exp=np.asarray(vals)*amp[:,None]
    err=np.linalg.norm(exp-got,axis=0)/np.linalg.norm(exp,axis=0)
    return dict(pulse_indices=iy,columns=points,relative_errors=err,overall=np.linalg.norm(exp-got)/np.linalg.norm(exp),
                complex_overlap=coh(exp,got),max_column_error=np.max(err),peak_error_over_rms=np.max(abs(exp-got))/np.sqrt(np.mean(abs(exp)**2)))


def compare(raw,img):
    q=np.conj(raw)*img
    phase=np.angle(np.sum(q))
    residual=np.angle(q*np.exp(-1j*phase))
    w=abs(q)
    return dict(complex_coherence=coh(raw,img),reverse=coh(raw[::-1],img),conjugate=coh(np.conj(raw),img),
                unit_overlap=abs(q.sum())/w.sum(),phase_rad=phase,weighted_phase_rms=np.sqrt(np.average(residual**2,weights=w)),
                rho=scipy.stats.spearmanr(abs(raw).ravel(),abs(img).ravel()).statistic,amplitude_coherence=coh(abs(raw),abs(img)))


def through(info,y,day,meta):
    sc=info['sc']
    g=sc.g
    fc=2*sc.collect['radar']['center_frequency']/C
    ka=fft.fftfreq(SHAPE[0],g['col_sample_spacing'])[:,None]
    kr=fft.fftfreq(SHAPE[1],g['row_sample_spacing'])[None,:]
    band=sc.im['processed_range_bandwidth']*.60/C
    theta=np.arctan2(MAP[day]['az_scale']*ka,fc+kr)
    rad=info['theta']
    ks=np.arange(int(np.ceil(min(rad)/H))+1,int(np.floor(max(rad)/H)))
    angles=ks*H
    pairs=[]
    columns=np.r_[CENTERS,np.arange(264,288)]
    for center in np.asarray(meta['rc'])[columns]:
        a=sc.read(center-np.array(SHAPE)//2,SHAPE)
        pairs.append(fft.fft2(fft.ifftshift(a),workers=1).ravel())
    pairs=np.array(pairs)
    image=[]
    raw=[]
    km=theta.ravel()
    rg=np.broadcast_to(hann(kr/band),theta.shape).ravel()
    for t in angles:
        ih=np.where((abs(km-t)<H)&(rg>0))[0]
        w=rg[ih]*hann((km[ih]-t)/H)
        image.append(np.einsum('ij,j->i',pairs[:,ih],w)/np.prod(SHAPE))
        use=np.where(abs(rad-t)<H)[0]
        v=hann((rad[use]-t)/H)
        raw.append(np.einsum('i,ij->j',v,y[np.ix_(use,columns)])/v.sum())
    u=np.asarray(raw)
    z=np.asarray(image)
    rows=[]
    k=np.array([9,11,13,15])
    chosen=np.where(abs(ks)==15)[0]
    assert len(chosen)==2
    for i,col in enumerate(columns):
        include=col in (265,267,269,271)
        row=dict(name=meta['labels'][col],index=col,held_reference=include,**compare(u[:,i],z[:,i]))
        ph=np.angle(np.conj(u[chosen,i])*z[chosen,i])
        row['off_angles_phase']=ph
        row['off_angles_phase_step']=np.angle(np.exp(1j*(ph[1]-ph[0])))
        rows.append(row)
    pooled={}
    for title,p in dict(held=k,centers=np.arange(8),reference=np.arange(8,16),bright=np.arange(16,32),all=np.arange(32)).items():
        pooled[title]=dict(**compare(u[:,p],z[:,p]),median_site_coherence=np.median([rows[j]['complex_coherence'] for j in p]),
                            min_site_coherence=min(rows[j]['complex_coherence'] for j in p))
    return dict(angles=angles,rows=rows,pooled=pooled,
        matched_pulses=[dict(angle=angles[j],value=compare(u[j,k],z[j,k])) for j in chosen])


def process(args):
    result=dict(method=NOTE,code=filehash(Path(__file__)),plan=filehash(ROOT/'motion-plan.json'),dates={})
    for day in DAYS:
        t,y,k,ref=data(args.work,day)
        p,info,pvp,half=start(args,day)
        assert np.allclose(t,info['t']-info['t'][0],rtol=0,atol=0)
        a=direct(y,info,pvp,p['bandwidth_hz'],half,np.r_[CENTERS,264,265,272,288,289,295])
        info['sc']=getscene(args.work,args.root,args.raw,day)['sc']
        b=through(info,y,day,p['geometry'])
        info['sc'].f.close()
        result['dates'][day]=dict(input=ref,direct=a,comparison=b)
        print(day,a['overall'],a['max_column_error'],b['pooled']['held'],flush=True)
    args.out.write_text(json.dumps(result,default=unpack,indent=2,allow_nan=False)+'\n')
    print(filehash(args.out))


if __name__=='__main__':
    ap=ArgumentParser()
    for arg in ['--root','--raw','--out','--work']:ap.add_argument(arg,type=Path,required=True)
    process(ap.parse_args())


