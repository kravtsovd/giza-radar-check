"""Apply the bridge estimator to known displacements of isolated points.
https://github.com/kravtsovd/giza-radar-check/issues/18#issuecomment-7666105499
These are transfer functions. No hypothetical point is labelled a radar detection.
"""
from bridge_primary import (np,Path,argparse,read,dump,sha,source,schedule,extract,ifft_check,lag,
                            timing,relative,read_curves,FREQUENCY,FREQS,harmonic,FEATURED,rms)
from bridge_strip import PLAN
from scipy.interpolate import make_interp_spline
from itertools import product


def seconds(info,n):
    # integrate velocity in physical time even when testing a plot's nominal clock.
    bins=np.arange(n)-n//2
    ky=bins/(n*info['Grid/Col/SS'])
    valid=(bins>=-2*n//5)&(bins<2*n//5)
    b=np.arctan2(ky[valid],info['Grid/Row/KCtr'])
    s=np.linspace(0,info['Timeline/CollectDuration'],50001)
    theta=np.polynomial.polynomial.polyval(s,info['pfa'])
    t=np.interp(b,theta[::-1],s[::-1])
    assert np.all(np.diff(t)<0) and t[-1]>0 and t[0]<s[-1]
    return bins[valid]/n,valid,t


def trajectories(waves,t):
    center=(t.min()+t.max())/2
    w=2*np.pi*FREQUENCY
    data={'tone':(lambda x:np.cos(w*(x-center)),lambda x:np.sin(w*(x-center))/w,0.)}
    for key,wave in zip(FEATURED,waves):
        s,v=wave[3].T
        s=s+center-(s[0]+s[-1])/2
        pad=max(s[0]-t.min(),t.max()-s[-1])
        assert 0<pad<.08
        velocity=make_interp_spline(np.r_[t.min(),s,t.max()],np.r_[v[0],v,v[-1]],k=1)
        data[key]=(velocity,velocity.antiderivative(),float(pad))
    return data


def centered(a):
    return a-np.mean(a)


def describe(y,true,t,measured=None):
    x=centered(true)
    a=centered(y)
    if measured is None:measured=t
    def peak(v,tt):
        z=harmonic(v,tt,FREQS)
        return float(FREQS[z.argmax()])
    hx=peak(x,t)
    hy=peak(a,measured)
    return dict(n=len(a),truth_rms=rms(x),estimate_rms=rms(a),
                rms_gain=rms(a)/rms(x),correlation=float(np.corrcoef(a,x)[0,1]),
                error_rms=rms(a-x),normalized_error=rms(a-x)/rms(x),
                true_hz=hx,estimate_hz=hy,delta_hz=hy-hx,
                fraction_at_known=float(harmonic(a,measured,[FREQUENCY])[0]))


def run(d,src):
    z,info=source(d)
    waves,_=read_curves(src,20)
    plotted=waves[0][1][:,0]
    n=z.shape[1]
    start,width=schedule(n)
    k=info['Grid/Row/KCtr']
    f,valid,t=seconds(info,n)
    inputs=trajectories(waves,t)
    assert start.min()==np.where(valid)[0][0] and start.max()+width==np.where(valid)[0][-1]+1
    scenarios=list(product(inputs,[.1,1.,3.],[-.4,0.,.4]))
    s=np.zeros((len(scenarios),n),np.complex128)
    ix=n//2
    for i,(name,amplitude,offset) in enumerate(scenarios):
        _,distance,_=inputs[name]
        s[i,valid]=np.exp(-2j*np.pi*(k*amplitude*distance(t)*.001+f*(ix+offset)))
    keys=np.arange(len(s))
    pts=np.c_[keys,np.full(len(s),ix)]
    u=extract(s,pts,keys,'native',start,width)
    error=ifft_check(s,u,pts,keys,'native',start,width)
    v=relative(lag(u,'circular')[1])
    clocks=timing(info,start,width,n)
    tt=clocks['angular']
    tm=(tt[1:]+tt[:-1])/2
    dp=np.angle(u[:,1:,3]*np.conj(u[:,:-1,3]))
    vp=-1000*dp/(2*np.pi*k*np.diff(tt))
    rows=[]
    for j,(name,gain,offset) in enumerate(scenarios):
        fun,_,pad=inputs[name]
        a=gain*fun(tt)
        b=gain*fun(tm)
        row=dict(source=name,scale=gain,offset_px=offset,extension_s=pad,
                 azimuth=describe(v[j],a,tt,plotted),angular=describe(v[j],a,tt),
                 phase=describe(vp[j],b,tm))
        rows.append(row)
        if gain==1 and offset==0:
            print(name,*(str(key)+' '+str([round(row[key][h],5) for h in (
                  'true_hz','estimate_hz','rms_gain','correlation','normalized_error')]) for key in ('azimuth','angular','phase')))
    dump(d/'bridge_positive.json',dict(protocol=sha(PLAN.read_bytes()),samples=int(valid.sum()),kc=k,
         inference='Sensitivity only. Positive velocity increases slant range. Mean removed before scoring.',
         truth='Center the ground trace on the occupied interval. Use linear interpolation and constant endpoints. '
               'Peak comparisons use the physical sample times of actual input velocity. Only azimuth assigns the published time axis to estimates.',
         occupied=[float(t.min()),float(t.max())],width=width,centers=tt,plot_s=plotted,max_abs_step_rad=float(abs(dp).max()),
         direct_error=error,rows=rows))
    print('receipt',sha((d/'bridge_positive.json').read_bytes()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--sources',type=Path,required=True)
    q=p.parse_args()
    run(q.folder,q.sources)

