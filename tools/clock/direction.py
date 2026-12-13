"""Can one pulsed aperture measure a three-component vibration?

https://www.youtube.com/watch?v=SjJTRVgr9Mw&t=3600s
https://github.com/kravtsovd/giza-radar-check/issues/7#issuecomment-7667107017
https://sarpy.readthedocs.io/en/latest/io/phase_history/cphd1_elements/txrcv.html
All geometry and clocks come from the four range-checked CPHD files. No echoes.
"""
from xml.etree import ElementTree as xml
from motion_io import (Path,ArgumentParser,np,json,read,unpack,ROOT,filehash,PRIOR)
from timing import vectors

NAMES=list(read(ROOT/'timing.json')['inputs'])
SPEC=read(ROOT/'spoken_bands.json')
FREQ=[.615,2.,PRIOR,2.35,16.,10000.,12500.,40000.]
CAP=NAMES[:2]
assert CAP==['capella-cphd-sep','capella-cphd-oct']


def tree(work,name):
    r=xml.parse(work/name/'source.xml')
    for tag in r.iter():tag.tag=tag.tag.split('}')[-1]
    assert r.findtext('Global/DomainType')=='FX' and r.findtext('CollectionID/CollectType')=='MONOSTATIC'
    return r


def gap_packet(spacing,width,band,carrier):
    # the tails admit an analytic supremum over every window, even with a continuum of samples in each one.
    d=(spacing-width)/2.
    assert d>0 and carrier>=0 and band>0
    order=np.arange(1,300)
    bound=order*np.log(order/(2*np.pi*band*d))
    best=np.argmin(bound)
    return dict(envelope_band_hz=band,tone_hz=carrier,nearest_edge_s=d,order=order[best],
                amplitude_bound=min(1.,float(np.exp(bound[best]))))


def samples(work,name):
    item,ix,tx,rx,field=vectors(name,work)
    t=(tx+rx)/2
    assert min(np.diff(t))>0
    i=int(np.argmax(np.diff(t)))
    s=t[i+1]-t[i]
    T=np.ptp(tx)*len(tx)/(len(tx)-1)
    assert T>np.ptp(t)
    z=tree(work,name)
    txdir='TxRcv/TxWFParameters/'
    tau=float(z.findtext(txdir+'PulseLength'))
    rw=float(z.findtext('TxRcv/RcvParameters/WindowLength'))
    lfm=float(z.findtext(txdir+'LFMRate'))
    pol=''.join(z.findtext('Channel/Parameters/Polarization/'+k+'Pol') for k in ['Tx','Rcv'])
    assert rw>=tau>0
    vals=field('SIGNAL','I8')[ix[i]:ix[i+1]+1]
    x=len(t)
    degrees=[]
    for freq in SPEC['all_hz']:
        cols=1+2*int(np.floor(freq*T))
        assert cols>x
        degrees.append(dict(hz=freq,parameters=cols,null=cols-x,fraction_lost=1.-x/cols,
                         rectangular_min_per_pulse=int(np.ceil(cols/x)),mean_min_per_pulse=cols/x))
    parts=dict(link=item['url'],header=filehash(work/name/'source.xml'),pvp=filehash(work/name/'pvp.bin'),
        valid=x,Tx_span_s=np.ptp(tx),bounce_span_s=np.ptp(t),period_s=T,real_Fourier=degrees,
        gap=dict(midpoint_s=.5*(t[i]+t[i+1]),seconds=s,slots=[ix[i],ix[i+1]],flags=vals),
        electromagnetic_pol=pol,fx_columns=int(z.findtext('Data/Channel/NumSamples')),
        pulse_s=tau,receive_s=rw,lfm_hz_per_s=lfm,cycles_at_40kHz=tau*40000,
        packets={key:[gap_packet(s,width,b,c) for b,c in [(10000,0),(40000,0),(15000,25000)]]
                 for key,width in [('pulse',tau),('expanded',rw)]})
    return parts,t,ix,field


def ground(work):
    r=tree(work,CAP[1])
    ll=np.array([float(r.findtext('SceneCoordinates/IARP/LLH/'+s)) for s in ['Lat','Lon','HAE']])
    ref=np.array([float(r.findtext('SceneCoordinates/IARP/ECF/'+s)) for s in 'XYZ'])
    a,l=np.deg2rad(ll[:2])
    north=np.array([-np.sin(a)*np.cos(l),-np.sin(a)*np.sin(l),np.cos(a)])
    east=np.array([-np.sin(l),np.cos(l),0.])
    return ll,ref,np.stack([east,north,np.cross(east,north)])


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def view(t,ix,field,ref,basis):
    def rows(k):
        return field(k,'X=F8;Y=F8;Z=F8;')[ix]-ref
    x,y=rows('TxPos'),rows('RcvPos')
    def project(q):return np.einsum('ij,kj->ik',q,basis)
    g=project(.5*(unit(x)+unit(y)))
    p=project(.5*(x+y))
    i=np.argmin(abs(t))
    j=500
    v=(p[i+j]-p[i-j])/(t[i+j]-t[i-j])
    virtual=unit(p[i]+(t-t[i])[:,None]*v)
    fixed=np.broadcast_to(g[i],g.shape)
    perpendicular=unit(np.cross(g,[0,0,1]))
    residual=max(abs(np.sum(g*perpendicular,axis=1)))
    assert residual<1.e-13
    info=dict(center_enu=g[i],swing_deg=np.rad2deg(np.arccos(np.dot(unit(g[0]),unit(g[-1])))),
              short_rows=int(np.sum(abs(t)<=1.95)),arbitrary_null_dim=2*len(t),null_error=residual)
    return dict(full=g,straight=virtual,fixed=fixed),info


def harmonic(t,g,f):
    a=2*np.pi*f*t[:,None]
    return np.c_[g*np.cos(a),g*np.sin(a)]


def fit(m):
    # Compress by QR first. Forming a normal matrix directly can square an already high condition number.
    r=np.linalg.qr(m,mode='r')
    _,s,v=np.linalg.svd(r/np.sqrt(len(m)),full_matrices=False)
    rank=int(np.count_nonzero(s>1.e-11*s[0]))
    test=np.linalg.norm(np.einsum('ij,j->i',m,v[-1]))/np.sqrt(len(m))
    assert abs(test-s[-1])<1.e-12
    x=v[-1]*np.sign(v[-1,np.argmax(abs(v[-1]))])
    return dict(rows=len(m),s=s,rank=rank,weak_vector=x if rank==6 else None,
             kappa=s[0]/s[-1] if rank==6 else None,weak_100um_rms_nm=s[-1]*1.e5)


def calculate(work,out):
    ll,ref,basis=ground(work)
    raw={}
    records={}
    for name in NAMES:
        info,tm,ix,fields=samples(work,name)
        records[name]=info
        if name in CAP:
            t=tm-(tm[0]+tm[-1])/2
            geometry,directions=view(t,ix,fields,ref,basis)
            info.update(geometry=directions)
            raw[name]=(t,geometry)
    effect={}
    for freq in FREQ:
        table={}
        for name,(t,a) in raw.items():
            short=abs(t)<=1.95
            table[name]={case:fit(harmonic(t,g,freq)) for case,g in a.items()}
            table[name]['short']=fit(harmonic(t[short],a['full'][short],freq))
            assert [table[name][k]['rank'] for k in ['fixed','straight','full']]==[2,4,6]
        table['tied']={case:fit(np.vstack([harmonic(t,a[case],freq) for t,a in raw.values()]))
                       for case in ('full','straight','fixed')}
        effect[str(freq)]=table
        print(freq,[round(table[k]['full']['kappa'],3) for k in table],flush=True)
    result=dict(fourier='N times distinct modulo T. Any N consecutive Fourier powers form a Vandermonde matrix. The conjugate pairs and the constant are equivalent to real sines, cosines and the constant. Hence the real rank is N when the column count exceeds N. No claim about conditioning or arbitrary fast time samples.',
       packet='Normalized sinc(2 B (t-t0)/p)^p times cos(2 pi f (t-t0)). Unit peak. Fourier support within B of plus or minus f. In each assumed centered observation window the absolute value is at most min(1,(p/(2 pi B d))^p). Uses a direct response window only. The receive window is an enlarged sensitivity case. Neither is a proof about unmodeled echo paths.',
       line='Scalar at each midpoint. Gradient of half path, Rx and Tx directions averaged. Center the pulse clock separately for each date. Six columns, ENU cosine then sine. Singular values per sqrt(N). Rank tolerance 1e-11 relative. Tied requires one fixed vector of six real coefficients at both dates. A repeated frequency does not supply this. High lines assume motion frozen within a pulse. The comparison is about geometry, not measured amplitudes.',
       anchor_source=CAP[-1],reference_llh=ll,reference_ecef=ref,inputs=records,lines=effect)
    out.write_text(json.dumps(result,default=unpack,allow_nan=False,indent=1)+'\n')
    print(filehash(out))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    calculate(a.work,a.out)

