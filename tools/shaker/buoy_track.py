"""Timing controls against a moving point in three Capella images.
https://github.com/kravtsovd/giza-radar-check/issues/41
https://github.com/kravtsovd/giza-radar-check/issues/41#issuecomment-7695311630
Run buoy_sources.py first. Each comparison uses the same images, clock and grid of offsets.
"""
from buoy_sources import Path,np,ET,read,save,sha,INDEX,RATE,clock,PLAN,XYZ,argparse,time
from scipy import fft
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates
from numpy.polynomial import Polynomial
PLAN2='https://github.com/kravtsovd/giza-radar-check/issues/41#issuecomment-7695311630'
TAU=2*np.pi
LABELS=['observed']+[str(n*20)+'s'for n in range(-16,17)if n]+['static','reversed','vertical','unturned']
SCALES=['real','point','gain1','gain10','gain100','gain1000']
GRID=np.array([(a,b)for a in np.arange(-12.,12.01,.5)for b in np.arange(-24.,24.01,2.)])
N=8192
def case_geometry(folder,src,case):
    tail=(folder/'tail.bin').read_bytes()
    assert sha(tail)==src['tail_sha256']
    xml=tail[tail.index(b'<SICD '):tail.index(b'</SICD>')+7]
    assert sha(xml)==src['xml_sha256']
    root=ET.fromstring(xml)
    for elem in root.iter():elem.tag=elem.tag.split('}')[-1]
    val=lambda name:float(root.findtext(name))
    def axis(name):return np.array([val('Grid/'+name+'/UVectECF/'+h)for h in 'XYZ'])
    sr,sa=[val('Grid/'+n+'/SS')for n in ['Row','Col']]
    assert val('Grid/Row/Sgn')==val('Grid/Col/Sgn')==-1
    assert abs(val('Grid/Col/KCtr'))<1e-8
    kr=val('Grid/Row/KCtr')
    k1,k2=val('PFA/Kaz1'),val('PFA/Kaz2')
    radial=(val('PFA/Krg1'),val('PFA/Krg2'))
    a,b=val('ImageFormation/TStartProc'),val('ImageFormation/TEndProc')
    angle=Polynomial([float(v.text) for v in sorted(root.findall('PFA/PolarAngPoly/Coef'),key=lambda e:int(e.attrib['exponent1']))])
    u=np.linspace(a-3.,b+3.,8193)
    arg=angle(u)
    if arg[1]<arg[0]:arg,u=arg[::-1],u[::-1]
    assert np.all(np.diff(arg)>0)
    reverse=CubicSpline(arg,u,extrapolate=False)
    times=a+(np.arange(64)+.5)*(b-a)/64
    centers=kr*np.tan(angle(times))
    width=(k2-k1)/32
    idx=np.flatnonzero((centers-width/2>=k1)&(centers+width/2<=k2))
    times,centers=times[idx],centers[idx]
    assert max(abs(reverse(angle(times))-times))<1e-9 and len(idx)>=55
    lat,lon=np.deg2rad(np.mean([[q['lat'],q['lon']]for q in case['position_and_sea_state']['gps']],axis=0))
    east=np.array([-np.sin(lon),np.cos(lon),0])
    up=np.array([np.cos(lon)*np.cos(lat),np.sin(lon)*np.cos(lat),np.sin(lat)])
    north=np.cross(up,east)
    look=np.array([axis('Row'),axis('Col')])
    assert abs(look[0]@up+np.cos(np.deg2rad(val('SCPCOA/IncidenceAng'))))<.002
    def rotate(deg):
        h=np.deg2rad(deg)
        n=np.cos(h)*north+np.sin(h)*east
        w=np.sin(h)*north-np.cos(h)*east
        return look@np.stack([n,w,up],axis=1)
    g=src['wave']
    sample_time=g['dt0']+np.arange(g['last']-g['first']+1)/RATE
    val3=np.array([g['seq'][v]for v in XYZ[2:]]).T
    np.testing.assert_allclose(val3[480:480+case['sample_count']],np.array([case['seq'][n]for n in XYZ[2:]]).T)
    assert abs(sample_time[480]-case['start_offset_seconds'])<4e-6
    M=rotate(-11.01)
    points=val3@M.T
    wave=CubicSpline(sample_time,points,extrapolate=False)
    alt=CubicSpline(sample_time,val3@rotate(0).T,extrapolate=False)
    up_only=CubicSpline(sample_time,np.outer(val3[:,2],M[:,2]),extrapolate=False)
    shifts=np.array([0]+[20*k for k in range(-16,17)if k])
    def trajectory(t,der=0):
        paths=wave(t[None,:]+shifts[:,None],der)
        return np.concatenate([paths,np.zeros_like(paths[:1]),((-1)**der)*wave(a+b-t,der)[None],
                          up_only(t,der)[None],alt(t,der)[None]])
    def phase(r,s):
        t=reverse(np.arctan2(s,r))
        p=trajectory(t)
        return r*p[:,:,0]+s*p[:,:,1]
    # constant azimuth frequency and constant angle give different apparent range for a moving point.
    deriv=trajectory(times,1)
    v=kr*deriv[:,:,0]+centers*deriv[:,:,1]
    factor=v/(angle.deriv()(times)*(kr**2+centers**2))
    xy=trajectory(times)+np.stack([-centers*factor,kr*factor],axis=2)
    eps=1.e-5
    numeric=np.stack([(phase(kr+eps,centers)-phase(kr-eps,centers))/(2*eps),
                      (phase(kr,centers+eps)-phase(kr,centers-eps))/(2*eps)],axis=2)
    diff=np.max(abs(xy-numeric))
    assert xy.shape==(len(LABELS),len(times),2) and diff<2.e-5
    meta=dict(first=a,last=b,looks=times.tolist(),center_frequency_per_m=centers.tolist(),width=width,
              row_m=sr,col_m=sa,radial=radial,carrier=kr,origin=src['rc'],projection_xyz=M.tolist(),
              derivative_max_error_m=float(diff),positions=xy.tolist())
    return meta,wave,reverse

def materialize(folder,src):
    real=np.empty((513,src['width']),np.complex64)
    for i,seg in enumerate(src['pieces']):
        raw=(folder/seg['name']).read_bytes()
        assert sha(raw)==seg['sha256']
        assert seg['start']==1089+(src['row_zero']+57*i)*src['width']*4
        v=np.frombuffer(raw,'>i2').reshape(57,src['width'],2)
        real[57*i:57*i+57].real=v[:,:,0]
        real[57*i:57*i+57].imag=v[:,:,1]
    assert len(src['pieces'])==9 and np.all(np.isfinite(real))
    return real

class Rectangles:
    def __init__(self,xy,spacing,origin):
        def corners(x,w):
            a,b=(x-w)/spacing+origin+.5,(x+w)/spacing+origin+.5
            return a.T,b.T
        self.c=corners((xy[:,None,:]+GRID[None,:,:]).reshape(-1,2),np.array([1.5,12.]))
        self.b=corners(np.zeros((1,2)),np.array([40.,500.]))
        self.ratio=(80*1000)/(3*24)
    def mean(self,x):
        table=np.zeros((x.shape[0]+1,x.shape[1]+1))
        table[1:,1:]=np.cumsum(np.cumsum(x,axis=0,dtype=float),axis=1)
        def sample(coords):
            (i,k),(j,l)=coords
            points=np.stack([np.r_[j,j,i,i],np.r_[l,k,l,k]])
            assert np.all(points>=0) and np.all(points<=np.asarray(x.shape)[:,None])
            a,b,c,d=np.split(map_coordinates(table,points,order=1,prefilter=False),4)
            return a-b-c+d
        return sample(self.c).reshape(len(LABELS),len(GRID)),float(sample(self.b)[0])

def localwave(field,js,window,scale,half):
    T=np.zeros((len(field),N),dtype=complex)
    assert np.ptp(js)<N
    T[:,js%N]=field*(window*scale)[None,:]
    view=fft.ifft(T,axis=1,workers=1,overwrite_x=True)
    return view[:,np.arange(-half,half+1)%N]

def point(A,ks,meta,wave,angle_time,extra,ix0):
    # Forward sum uses a different time at each grid cell. It never reads or shifts the predicted boxes.
    rows=A.shape[0]
    radial=fft.fftfreq(rows,d=meta['row_m'])+meta['carrier']
    rr=np.flatnonzero((radial>=meta['radial'][0])&(radial<=meta['radial'][1]))
    kr=radial[rr,None]
    ka=ks[None,:]
    tau=angle_time(np.arctan2(ka,kr))
    loc=wave(tau)
    cycles=kr*loc[:,:,0]+ka*loc[:,:,1]
    cycles+=(kr-meta['carrier'])*extra[0]+ka*extra[1]
    F=np.zeros_like(A,dtype=complex)
    F[rr]=np.exp((-1j*TAU)*cycles)
    assert np.isfinite(F).all()
    S=fft.ifft(F,axis=0,workers=1)*rows/len(rr)
    return np.roll(S,ix0,axis=0),float(max(0.,meta['first']-tau.min(),tau.max()-meta['last']))

def later(data):
    # Search every clock separately. No fitted position carries across candidates.
    m=data.shape[0]//2
    trained=np.stack([a.mean(0) for a in [data[:m],data[m:],data]])
    ix=trained.argmax(2)
    held=np.take_along_axis(trained[[1,0,2]],ix[:,:,None],axis=2)[:,:,0]
    scores=np.vstack([held,held[:2].min(0)])
    nominal=trained[2,:,np.flatnonzero((GRID==0).all(1))[0]]
    answer={}
    for k,i in [('whole',2),('held_minimum',3)]:
        v=scores[i]
        timing=int((v[0]>v[1:33]).sum())
        win=bool(timing>=31 and v[0]>max(v[33],v[34]))
        answer[k]=dict(beaten=timing,static=bool(v[0]>v[33]),reverse=bool(v[0]>v[34]),
                      vertical=bool(v[0]>v[35]),passes=win,stronger=bool(win and v[0]>v[35]))
    return dict(check=answer,passes=all(w['passes'] for w in answer.values()),
       stronger=all(w['stronger'] for w in answer.values()),
       fit_offsets=GRID[ix].tolist(),scores=scores.tolist(),nominal=nominal.tolist(),
       nominal_beat=int((nominal[0]>nominal[1:33]).sum()),
       observed_best_means=trained[2,0].reshape(49,25).tolist(),
       observed_contributions=data[:,0,ix[2,0]].tolist(),held_observed=np.r_[data[:m,0,ix[1,0]],data[m:,0,ix[0,0]]].tolist())

def run(folder,src,case):
    geom,wave,invtime=case_geometry(folder,src,case)
    pos=np.asarray(geom['positions'])
    a=materialize(folder,src)
    w=src['width']
    row0=src['row_zero']
    base=np.array(src['rc'])
    ir,ia=np.rint(base).astype(int)
    ic=ir-row0
    assert ic==256
    sa=geom['col_m']
    sr=geom['row_m']
    dc=w*sa/N
    half=int(np.ceil(500./dc))+3
    frac=base-[ir,ia]
    extra=frac*np.array([sr,sa])
    spacing=np.array([sr,dc])
    origin=np.array([ic,half])+extra/spacing
    assert half<N//2
    i=(np.arange(513)-base[0]+row0)*sr
    j=(np.arange(w)-base[1])*sa
    aa=a[np.ix_(abs(i)<=40.,abs(j)<=500.)]
    scale=float(np.sqrt(np.mean(abs(aa.astype(complex))**2)))
    assert scale>0.
    original=a
    spectrum=fft.fft(a.astype(complex),axis=1,workers=1,overwrite_x=True)
    width=geom['width']
    all_scores={k:[] for k in SCALES}
    errors=[]
    xy_errors=[]
    outside=[]
    freq=np.array([float(case['sicd']['extract']['col']['DeltaK'+str(h)]) for h in [1,2]])
    total=int(np.sum((fft.fftfreq(w,d=sa)>=freq[0])&(fft.fftfreq(w,d=sa)<=freq[1])))
    assert .6*w<total<=w
    for L,center in enumerate(geom['center_frequency_per_m']):
        js=np.arange(int(np.ceil((center-width/2)*w*sa)),1+int(np.floor((center+width/2)*w*sa)))
        ks=js/(w*sa)
        win=.5+.5*np.cos(TAU*(ks-center)/width)
        assert np.all((win>=0)&(win<=1))
        rect=Rectangles(pos[:,L],spacing,origin)
        sel=spectrum[:,js%w]*np.exp(1j*TAU*(js*ia%w)/w)
        Z=localwave(sel,js,win,N/w,half)
        P,err=point(sel,ks,geom,wave,invtime,extra,ic)
        T=localwave(P,js,win,N/total,half)
        outside.append(err)
        if L in (0,1,len(geom['looks'])//2,len(geom['looks'])-1):
            for j0 in [-103,0,71]:
                check=np.exp(1j*TAU*((js*j0)%N)/N)*win
                for u,matrix,factor in [(Z,sel,1./w),(T,P,1./total)]:
                    calc=np.einsum('ij,j->i',matrix,check)*factor
                    errors.append(float(np.max(abs(calc-u[:,half+j0]))/np.max(abs(calc))))
            print('direct',L,max(errors),flush=True)
            # Repeat an actual Fourier coefficient from the original pixels without FFT.
            for m in [0,len(js)//2,-1]:
                calc=np.sum(original[ic]*np.exp(-1j*TAU*(js[m]*(np.arange(w)-ia)%w)/w))
                xy_errors.append(float(abs(calc-sel[ic,m])/np.sqrt(np.sum(abs(original[ic].astype(complex))**2))))
        R,r=rect.mean(abs(Z)**2)
        U,u=rect.mean(abs(T)**2)
        C,cross=rect.mean(2*(T*Z.conj()).real)
        for n in SCALES:
            if n=='real':rows,bg=R,r
            elif n=='point':rows,bg=U,u
            else:
                q=scale*float(n[4:])
                rows,bg=R+q*C+q*q*U,r+q*cross+q*q*u
            assert bg>0 and np.isfinite(rows).all()
            assert rows.min()>-1e-11*bg
            vals=np.log(np.maximum(rows*rect.ratio/bg,1.e-14))
            all_scores[n].append(vals)
        if L%10==0:print(case['scene'][-15:],L,flush=True)
        time.sleep(.025)
    print('numerics',max(errors),max(xy_errors),max(outside))
    assert max(errors)<1e-9 and max(xy_errors)<1e-4
    return dict(geometry=geom,rms=scale,full_band_bins=total,max_resynthesis_error=max(errors),
       max_forward_error=max(xy_errors),clock_extrapolation_s=max(outside),
       tests={n:later(np.array(rows)) for n,rows in all_scores.items()})


def main(args):
    ref=read(args.stamp)
    assert sha(args.index.read_bytes())==ref['index_hash']
    report=dict(plan=PLAN,calibration=PLAN2,inputs=sha(args.stamp.read_bytes()),
                source=sha(Path(__file__).read_bytes()),labels=LABELS,
                score_rows=['fit early score late','fit late score early','fit and score whole','lower held'],
                offset_order=['fit early','fit late','fit whole'],
                unit='Log local to reference mean power ratio. m offsets in range and azimuth. Point additions are sensitivity controls only.',
                treatment='The grid search uses equal-area coordinates. Every candidate uses a common background at each look. The grid origin is the mean of two GPS projections. The point amplitude reference uses the RMS of pixel centres inside the full-resolution reference box.',
                dates={})
    for case in read(args.index)['duck']['cases']:
        day=case['scene'].split('_')[-2][:8]
        r=report['dates'][day]=run(args.folder/day,ref['dates'][day],case)
        print(day,r['max_resynthesis_error'],r['max_forward_error'])
        for k,v in r['tests'].items():
            print(day,k,[(h['beaten'],h['static'],h['reverse'],h['vertical']) for h in v['check'].values()],v['passes'],v['fit_offsets'][2][0],flush=True)
        save(args.out,report)
    for level in ['passes','stronger']:
        report[level]={k:bool(report['dates']['20230901']['tests'][k][level] and
                             sum(d['tests'][k][level]for d in report['dates'].values())>=2)for k in SCALES}
    save(args.out,report)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['folder','stamp','out']:p.add_argument(name,type=Path)
    p.add_argument('--index',type=Path,default=INDEX)
    main(p.parse_args())
