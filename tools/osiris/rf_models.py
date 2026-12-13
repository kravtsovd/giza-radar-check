"""Range-dependent aperture clock and matched point templates for the held-out experiment.
Registration https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665322444
Inputs and outside sources are identified by rf_plan.json. The image axes below are range, azimuth.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal.windows import tukey
from scipy.interpolate import CubicHermiteSpline
from scipy.special import jv
from scipy import fft
import x50,rf_support as support

HERE=Path(__file__).resolve().parent
SHAKER=HERE.parent/'shaker'
sys.path.insert(0,str(SHAKER))
import echo2
from fetch import meta,read

TAU=2*np.pi
OFFSET=np.arange(-10,11)/20.
PHASE=TAU*np.arange(72)/72.
BETA=np.array([.05,.10,.20,.40,.80,1.20])
MODELS=['point','fixed','central','reverse','lower','upper','motion']
SIGNS=('low','high')
ICE_SHAPE=(97,769)
GLO_SHAPE=(65,129)
COORD=np.array([0]+[m*s for m in range(1000,16001,1000) for s in (-1,1)])
INDICES=np.arange(128,149)
TONE=13.25
TEST=139
PLAN='3e97dd704970e061fcc47d334bbed3a4d466d5ae9eecb13ccf047d54fc6e6a01'
REGISTRY='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7665322444'

def coords(z):
    return np.fft.fftshift(np.fft.fftfreq(z))

def ice_clock(sc):
    # use the fixed site and the published orbit. Changing position with range-bin sign would bias the comparison.
    p=sc.properties
    h=read(HERE/'fixed_geometry.json')
    t0=x50.seconds(p['start_datetime'])
    t1=x50.seconds(p['end_datetime'])
    span=t1-t0
    mid=.5*(t0+t1)
    orbit=p['iceye:orbit_states']
    ts=np.array([x50.seconds(s['time'])-mid for s in orbit])
    xyz,vel=[np.array([s[k] for s in orbit]) for k in ('position','velocity')]
    assert np.all(np.diff(ts)>0) and ts[0]<-span/2 and ts[-1]>span/2
    path=CubicHermiteSpline(ts,xyz,vel)
    target=x50.line(x50.xyz(x50.LINE[:,:3]),np.array([TEST]),x50.G['line_m'])[0]
    up=x50.unit(x50.xyz(x50.geodetic(target)+[0,0,1])[0]-target)
    u0=x50.unit(path(0)-target)
    az=x50.unit(np.cross(u0,up))
    prf=p['iceye:processing_prf']
    sampling=p['iceye:acquisition_range_sampling_rate']
    fc=p['sar:center_frequency']
    bw=p['iceye:processing_bandwidth_azimuth']
    t=np.linspace(-span/2,span/2,100001)
    k=-2*fc/299792458.*p['sar:pixel_spacing_azimuth']*prf*np.einsum('ij,j->i',x50.unit(path(t)-target),az)
    assert np.all(np.diff(k)<0)
    k-=k[len(t)//2]
    def tau(x):
        return interp(x,k[::-1],t[::-1])
    center_step=h['true_dt']
    assert abs(span/bw-center_step)<1.e-10
    scale=16.193/.746/h['s'][TEST]/prf/center_step
    f=scale*np.array([TONE-.5,TONE,TONE+.5])
    return dict(fs=sampling,prf=prf,tau=tau,support=[float(k[-1]),float(k[0])],
        linear=-center_step,rates=f,fc=fc,bw=bw,rbw=p['iceye:processing_bandwidth_range'])

def interp(x,k,t):
    out=np.interp(x,k,t)
    for i,j in ((0,1),(-1,-2)):
        beyond=x<k[i] if i==0 else x>k[i]
        out=np.where(beyond,t[i]+(x-k[i])*(t[j]-t[i])/(k[j]-k[i]),out)
    return out

def plane(shape,keep,b,clock,central,line,reverse,train,outer,rates):
    nr,na=shape
    u=coords(nr)[keep[0]]
    v=coords(na)[keep[1]]
    lo=outer&(u<0)
    hi=outer&(u>0)
    assert len(u)==len(b)==len(train) and len(v)==clock.shape[1] and not np.any(train&outer)
    slices=dict(train=train,low=lo,high=hi)
    for sub in slices.values():assert sub.sum()>=3
    model={}
    for k,t,w,f in [('fixed',line,1.,rates[1]),('central',central,1.,rates[1]),
            ('reverse',reverse,2-b,rates[1]),('lower',clock,b,rates[0]),('upper',clock,b,rates[2]),
            ('motion',clock,b,rates[1])]:
        model[k]=(np.broadcast_to(TAU*f*t,clock.shape),np.broadcast_to(w,b.shape))
    return dict(shape=shape,mask=np.ix_(*keep),u=u,v=v,slices=slices,models=model,rates=rates)

def ice_plane(g):
    nr,na=ICE_SHAPE
    r=coords(nr)*g['fs']
    a=coords(na)*g['prf']
    keep=(abs(r)<550e6,abs(a)<38000.)
    r,a=r[keep[0]],a[keep[1]]
    b=1+r/g['fc']
    train=abs(r)<=300e6
    outer=~train
    first,last=np.flatnonzero(train)[[0,-1]]
    outer[[first-1,last+1]]=False
    assert np.max(abs(a))/min(b.min(),2-b.max())<min(abs(np.array(g['support'])))
    return plane(ICE_SHAPE,keep,b,g['tau'](a[None,:]/b[:,None]),g['tau'](a),a*g['linear'],
                 g['tau'](a[None,:]/(2-b[:,None])),train,outer,g['rates'])

def glasgow_plane(z,g):
    band=echo2.plane(z,g,*GLO_SHAPE)
    a=band['A'][0]
    b=1+band['R'][:,0]/g['kr']
    lo=band['mask'][0][:,0]
    hi=band['mask'][1][0]
    reverse=interp(a[None,:]/(2-b[:,None])/g['kr'],g['slope'],g['t'])-g['mid']
    return plane(GLO_SHAPE,(lo,hi),b,band['t'],band['t0'],a*g['gradient'],reverse,
                 band['center'],band['outer'],np.array([1.,2.,3.]))

def synth(g):
    # The echo lands between bins on a larger grid. Synthesis has its own taper and direct exponential, no harmonic truncation.
    nr,na=[2*n for n in ICE_SHAPE]
    v,u=coords(na),coords(nr)
    r=u*g['fs']
    a=v*g['prf']
    b=1+r/g['fc']
    def window(q):
        return np.where(abs(q)<=.8,1.,np.where(abs(q)>=1,0.,.5*(1+np.cos(np.pi*(abs(q)-.8)/.2))))
    weights=window(2*r/g['rbw'])[:,None]*window(2*a[None,:]/(b[:,None]*g['bw']))
    delay=np.exp(1j*(np.deg2rad(152)-TAU*(.17*u[:,None]-.23*v[None,:])))
    nu=TAU*g['rates'][1]
    orbit=nu*g['tau'](a[None,:]/b[:,None])
    fixed=nu*a[None,:]*g['linear']
    phase=np.deg2rad(37.)
    out={}
    for model,w,t in [('point',0.,0.),('fixed',1.,fixed),('motion',b[:,None],orbit)]:
        Y=weights*delay*np.exp(.2j*w*np.sin(t+phase))
        z=fft.fftshift(fft.ifft2(fft.ifftshift(Y)))/weights.mean()
        dr,da=[n//2 for n in ICE_SHAPE]
        patch=z[nr//2-dr:nr//2+dr+1,na//2-da:na//2+da+1]
        assert patch.shape==ICE_SHAPE
        out[model]=patch
    ref=abs(out['point'][dr,da])
    assert .8<ref<1.
    return {k:v/ref for k,v in out.items()}

def field_spectra(chips,spec):
    win=tukey(chips.shape[1],.33)[:,None]*tukey(chips.shape[2],.33)[None,:]
    assert tuple(chips.shape[1:])==tuple(spec['shape'])
    tmp=fft.fftshift(fft.fft2(fft.ifftshift(chips*win,axes=(-2,-1)),workers=1),axes=(-2,-1))
    return tmp[(slice(None),*spec['mask'])]

