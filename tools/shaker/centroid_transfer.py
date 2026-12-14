"""Transfer a paired first-order Doppler scan to public Giza images.
https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7693311896
See ../replay/inputs.json, centroid.py and centroid_search.py for sensor and shaker sources.
The controlled point is a sensitivity calculation. The image samples themselves stay local.
"""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'king'))
from edges import REPLAY,m,s,np
from centroid import signal,TAU,fresnel,dump,sha,read,argparse,history
from scipy import fft
from time import sleep
PLAN='https://github.com/kravtsovd/giza-radar-check/issues/3#issuecomment-7693311896'
DATES=('20240916','20241004','20250602')
RMS=(1.65,.52)
def prototype(width):
    # Start at a conservative lower length for this transition, then verify every accepted response.
    fp,fs=.45*width,.55*width
    dp=(10**(.01/20)-1)/(10**(.01/20)+1)
    for taps in range(31+16*max(0,int((36./width-31)/16)),int(70./width),16):
        try:
            h=signal.remez(taps,[0,fp,fs,.5],[1,0],weight=[1,dp*1.e4],fs=1.,maxiter=64)
        except ValueError:
            continue
        f,r=signal.freqz(h,worN=max(32768,32*taps),fs=1.,include_nyquist=True)
        dev=np.max(abs(abs(r[f<=fp])-1))
        side=np.max(abs(r[f>=fs]))
        if dev<=dp and side<=1.e-4:
            return h,dict(taps=taps,absolute_ripple=dev,absolute_stop=side)
    raise ValueError(width)


def clock(sc,ice,step=.96):
    t=np.linspace(0.,sc.T,65537)
    if ice:
        carrier=sc.properties['sar:center_frequency']
        k=(t/sc.T-.5)*sc.fraction
        band=sc.properties['iceye:processing_bandwidth_azimuth']
    else:
        carrier=sc.collect['radar']['center_frequency']
        polar=np.polynomial.polynomial.polyval(t,sc.g['polar_angle_polynomial']['coefficients'])
        k=np.tan(polar)*(2*carrier/m.core.C)*sc.g['col_sample_spacing']
        band=sc.im['processed_azimuth_bandwidth']
    if k[-1]<k[0]:
        k,t=k[::-1],t[::-1]
    assert np.all(np.diff(k)>0) and max(abs(k))<.5
    slope,offset=np.polyfit(k,t,1)
    n=1+round((sc.T/step-1)/.05)
    w=np.ptp(k)/(1+(n-1)*.05)
    h,filt=prototype(w)
    fc=np.linspace(k[0]+w/2,k[-1]-w/2,n)
    gap=np.maximum(0.,np.minimum(fc-k[0],k[-1]-fc)-w/2)
    S,C=fresnel(gap*band/np.ptp(k)/np.sqrt(band/sc.T/2))
    rho=np.sqrt(2)*np.hypot(.5-S,.5-C)
    use=np.flatnonzero(rho<=10**(-10/20))
    assert len(use)>2 and np.all(np.diff(use)==1)
    if slope<0:use=use[::-1]
    fc=fc[use]
    times=np.interp(fc,k,t)
    assert min(np.diff(times))>0
    df=1/(len(times)*np.mean(np.diff(times)))
    f=df*np.arange(1,1+len(times)//2)
    f=f[(f>=.5)&(f<=5.)]
    shifts=np.rint(abs(slope)*f).astype(int)
    meta=dict(total_s=sc.T,carrier_hz=carrier,processed_hz=band,clock_slope=slope,
             full_bounds=k[[0,-1]],nominal_looks=n,used_index=use,centres=fc,filter=filt,
             width=w,focus_span_s=np.ptp(times),t=times,clock_residual_s=np.ptp(t-slope*k-offset),
             edge_bound=rho,step_hz=df,frequencies=f,shifts=shifts)
    return dict(meta=meta,k=k,t=t,h=h,f= f,shifts=shifts,times=times,
                wave=np.exp(-1j*TAU*np.outer(f,times-times.mean())))

def prepare(rule):
    # a centred circular convolution is valid only where the full FIR has real support.
    h=rule['h']
    m=len(h)//2
    r=int(rule['shifts'].max())
    ix=np.arange(-r-2-m,r+2+m)
    n=fft.next_fast_len(len(ix))
    hh=np.zeros(n)
    hh[np.arange(-m,m+1)%n]=h
    rule.update(radius=r,indices=ix,n_fft=n,H=fft.fft(hh),
                mix=np.exp(-1j*TAU*np.outer(rule['meta']['centres'],ix)))
    return rule

def filtered(lines,r,check=False):
    mix=r['mix']
    hh=r['H']
    pad=len(r['h'])//2
    q=r['radius']
    v=np.empty((len(mix),len(lines),2*q+4),complex)
    for low in range(0,len(mix),48):
        part=slice(low,low+48)
        z=mix[part,None,:]*lines
        u=fft.fft(z,n=r['n_fft'],axis=-1,workers=1)
        v[part]=fft.ifft(u*hh,axis=-1,workers=1)[:,:,pad:pad+v.shape[2]]
    error=0.
    if check:
        for j in [0,3,len(mix)//2,len(mix)-1]:
            for k in range(len(lines)):
                ref=np.convolve(mix[j]*lines[k],r['h'],'valid')
                error=max(error,float(np.max(abs(v[j,k]-ref))/np.max(abs(ref))))
        assert error<1.e-9
    return v,error

def curve(v,r,center=False):
    # Sums are over range and three consecutive azimuth products. The look direction remains separate.
    a=v[:,:,1:]
    b=v[:,:,:-1]
    z=(a*b.conj()).sum(axis=1)
    all_pts=np.angle(z[:,:-2]+z[:,1:-1]+z[:,2:])/TAU
    if center:
        return all_pts[:,r['radius']]
    return all_pts

def scores(v,r,full=False):
    x=curve(v,r)
    with np.errstate(all='ignore'):
        p=abs(r['wave']@(x-x.mean(0)))**2
    assert np.isfinite(p).all()
    total=p.sum(0)
    sh=np.divide(p,total[None,:],out=np.zeros_like(p),where=total[None,:]>0)
    f=r['f']
    j=np.arange(len(f))
    d=r['shifts']
    base=r['radius']
    out={}
    for mode,off in [('predicted',d),('reversed_offsets',d[::-1])]:
        pair=np.vstack([sh[j,base-off],sh[j,base+off]])
        score=pair.min(0)
        best=int(score.argmax())
        out[mode]=dict(peak_hz=f[best],max_score=score[best],shift=off[best],both=pair[:,best])
        if full:
            out[mode].update(score=score,peak_hz_on_each=f[sh[:,base+np.array([-1,1])*off[best]].argmax(0)])
    out['central']=dict(peak_hz=f[sh[:,base].argmax()],max_score=max(sh[:,base]),rms_cycles=x[:,base].std())
    if full:
        out['central']['score']=sh[:,base]
    return out

def model(r,f,kind,rms=0.,deg=0):
    # The local transfer starts with one return in the centre range line. Its static central amplitude equals one.
    n=65536
    u=fft.fftfreq(n)
    select=(u>=r['k'][0])&(u<=r['k'][-1])
    ts=np.interp(u[select],r['k'],r['t'])
    disp=rms*np.sqrt(2.)*.001*np.cos(TAU*f*(ts-r['meta']['total_s']/2)+np.deg2rad(deg))
    beta=TAU*(2*r['meta']['carrier_hz']/m.core.C)*disp
    weight=dict(phase=np.exp(-1j*beta),amplitude=1+beta,static=np.ones_like(beta))[kind]
    a=np.zeros(n,dtype=complex)
    a[select]=weight*(n/np.sum(select))
    y=fft.ifft(a)[r['indices']]
    if kind=='static':assert abs(y[r['indices']==0][0]-1.)<1.e-12
    return filtered(y[None,:],r)[0][:,0,:]

def slab(sc,ice,rc,r):
    az=int(max(abs(r['indices'])))
    ext=np.array([1,az]) if ice else np.array([az,1])
    origin=rc.min(0)-ext
    shape=tuple(rc.max(0)+ext-origin+1)
    im=sc.read(origin,shape)
    xy=rc-origin
    if not ice:
        im=im.T
        xy=xy[:,::-1]
    rows=xy[:,0,None,None]+np.arange(-1,2)[None,:,None]
    cols=xy[:,1,None,None]+r['indices']
    return np.asarray(im[rows,cols],dtype=complex)

def order(v,others):
    return int(np.sum(v>np.array(others)))

def evaluate(rec,pred,rule,site,peers):
    nearest=int(abs(rule['f']-pred).argmin())
    z=rec['predicted']
    mode='predicted'
    beat=order(z['max_score'],[v[mode]['max_score']for j,v in enumerate(peers)if j!=site])
    delta=float(abs(z['peak_hz']-pred))
    return dict(beat=beat,peak_error_hz=delta,hit=bool(delta<=rule['meta']['step_hz']+1.e-10),
        passes=bool(delta<=rule['meta']['step_hz']+1.e-10 and beat>=31),
        passes_010=bool(delta<=.100000001 and beat>=31),expected_bin_hz=rule['f'][nearest])

def primary(rows,pred,rule):
    summary={}
    nearest=int(abs(rule['f']-pred).argmin())
    for mode in ['predicted','reversed_offsets','central']:
        t=rows[0][mode]
        others=[x[mode] for x in rows[1:]]
        beat=order(t['max_score'],[x['max_score']for x in others])
        fixed=order(t['score'][nearest],[x['score'][nearest]for x in others])
        delta=float(abs(t['peak_hz']-pred))
        summary[mode]=dict(beat=beat,peak_hz=t['peak_hz'],top=t['max_score'],error=delta,
            expected_bin_hz=rule['f'][nearest],share=t['score'][nearest],fixed_beat=fixed,
            passes=bool(beat>=31 and delta<=rule['meta']['step_hz']+1.e-10),
            passes_010=bool(beat>=31 and delta<=.100000001))
    return summary

def sensitivity(rule,pred,peers,lines,cache):
    result=[]
    for kind in ('static','phase','amplitude'):
        for rms in ((0.,) if kind=='static' else RMS):
            for deg in ((0,) if kind=='static' else (0,90,180,270)):
                mov=model(rule,pred,kind,rms,deg)
                single=scores(mov[:,None,:],rule)
                doses=[]
                for site in (0,31):
                    for gain in (1.,10.):
                        z=cache[site].copy()
                        z[:,1,:]+=gain*lines[site,1,rule['indices']==0][0]*mov
                        y=scores(z,rule)
                        doses.append(dict(site=site,amplitude_gain=gain,**y,**evaluate(y,pred,rule,site,peers)))
                result.append(dict(kind=kind,radial_rms_mm=rms,start_phase_deg=deg,isolated=single,doses=doses))
                sleep(.04)
    return result

def run(day,root,folder,pred,condition):
    ice=day=='20250602'
    source=read(REPLAY/(day+'-source.json'))
    p=REPLAY/(day+'.npz')
    assert s.sha(p)==source['output_sha256']
    sub=root/'ICEYE' if ice else root
    assert m.sha(sub/source['product'])==m.HASHES[day]==source['input_sha256']
    assert m.sha(sub/source['metadata'])==source['metadata_sha256']
    with np.load(p,allow_pickle=False)as d:
        pts=d['lat_lon_hae'][:33]
        known=d['native_row_col'][:33]
    sc=m.ice.Iceye(sub) if ice else m.core.Scene(sub/source['product'])
    try:
        xy=sc.rpc(pts)
        np.testing.assert_allclose(xy,known,rtol=0,atol=2.e-7)
        rc=np.rint(xy).astype(int)
        assert len(np.unique(rc,axis=0))==33
        rule=prepare(clock(sc,ice))
        lines=slab(sc,ice,rc,rule)
    finally:
        sc.f.close()
    cache={};rows=[];errors=[]
    for j,ln in enumerate(lines):
        filtered_lines,err=filtered(ln,rule,True)
        errors.append(err)
        if j in (0,31):cache[j]=filtered_lines
        rows.append(scores(filtered_lines,rule,True))
        sleep(.05)
    meta=rule['meta']
    value=primary(rows,pred,rule)
    out=dict(plan=PLAN,day=day,code=sha(Path(__file__).read_bytes()),source=source['input_sha256'],
        metadata=source['metadata_sha256'],points=source['output_sha256'],positions=rc,clock=meta,
        prediction=pred,summary=value,lines=rows,maximum_direct_error=max(errors))
    print(day,meta['nominal_looks'],len(meta['t']),value['predicted'],flush=True)
    if condition:
        out['sensitivity']=sensitivity(rule,pred,rows,lines,cache)
    dump(folder/('centroid_'+day+'.json'),out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dates',nargs='+',choices=DATES,default=DATES)
    p.add_argument('--measured-only',action='store_true')
    a=p.parse_args()
    anchors=read(a.reference)['results']
    a.out.mkdir(exist_ok=True,parents=True)
    for d in a.dates:
        run(d,a.root,a.out,anchors[d]['King']['513']['geometric_hz'],not a.measured_only)

if __name__=='__main__':
    main()

