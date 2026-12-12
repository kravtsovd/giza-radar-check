"""Sufficient statistics for a fixed harmonic and arbitrary, nonuniform pulse times. See transfer-phase-plan.json."""
import numpy as np
from motion_io import bins,PLAN,CENTERS,INJECT_PHASE,metric
from scipy.linalg.blas import zgemm

HALF=[slice(None),slice(0,1),slice(1,2)]
F0=12500.
C=299792458.
KING=0


def augment(y,t,k,median):
    # the control is added before any block fit with the same initial carrier and starting clock in both bands.
    src=y[:,CENTERS]
    out=[y]
    ix=y.shape[1]
    tests=[]
    for phase in (0.,np.pi/2,np.pi):
        for db in (0.,20.):
            ref=ix
            for mm in (0.,.1,1.):
                shift=phase+k*mm*np.sin(2*np.pi*F0*t+INJECT_PHASE)
                z=src+(np.exp(1j*shift)*10**(db/20))[:,None]*median
                out.append(z)
                if mm:tests.append(dict(phase=phase,db=db,mm=mm,ix=ix,static=ref))
                ix+=len(CENTERS)
    return np.hstack(out),tests


def estimate(d):
    power=d['n'][:,None]*abs(d['g'][:,:,0])**2
    corr=d['n'][:,None,None]*np.conj(d['g'][:,:,:1])*d['g'][:,:,1:]
    total=power.sum(axis=0)
    hit=corr.sum(axis=0)
    assert total.min()>0
    return hit/total[:,None]


def fit(t,y,k,inject=False,f=F0):
    ix=bins(t,.25)
    cut=np.argmin(abs(t[ix[:-1]]-t[-1]/2))
    assert min(cut,len(ix)-cut-1)>1
    if inject:
        median=np.median(abs(y[:,CENTERS]),axis=0)
        assert f==F0 and y.shape[1]==264
    gram=[];total=[];raw=[];each=[];configs=[]
    for i,j in zip(ix,ix[1:]):
        clock=t[i:j]
        if inject:z,configs=augment(y[i:j],clock,k,median)
        else:z=y[i:j]
        arg=2*np.pi*f*clock
        design=np.c_[np.ones(len(arg)),np.cos(arg),np.sin(arg)]
        gg=np.einsum('ti,tj->ij',design,design)
        g=zgemm(1.,design.astype(np.complex128,order='F'),np.asarray(z,dtype=np.complex128,order='F'),trans_a=True)
        p=np.einsum('ij,jk->ki',np.linalg.inv(gg),g)
        if len(gram) in [0,cut] or j==len(y):
            sim=np.linalg.lstsq(design,z[:,::35],rcond=None)[0]
            assert np.linalg.norm(sim-p[::35].T)<np.linalg.norm(sim)*1e-9
        total.append(np.einsum('ij,ij->j',z.conj(),z,dtype=np.complex128).real)
        gram.append(gg)
        raw.append(g.T)
        each.append(p)
    full=dict(G=np.stack(gram),raw=np.stack(raw),energy=np.stack(total),g=np.stack(each),n=np.diff(ix),time=t[ix[:-1]])
    out=[full]+[{k:v[u] for k,v in full.items()} for u in [slice(0,cut),slice(cut,None)]]
    for s in out:s['beta']=estimate(s)
    return out,configs


def score(model,other,scale=1.,amp=False):
    # two competing projections, both with a freely fitted complex level per test block. Only the training side picks the modulation pair.
    b=model['beta']
    pair=b.real if amp else 1j*b.imag
    design=np.column_stack([np.ones(len(pair)),pair*scale])
    g=other['G']
    v=other['raw']
    energy=other['energy']
    base=abs(v[:,:,0])**2/other['n'][:,None]
    s=np.einsum('mi,bmi->bm',design.conj(),v)
    norm=np.einsum('mi,bij,mj->bm',design.conj(),g,design).real
    difference=abs(s)**2/norm-base
    leftover=energy-base
    assert leftover.min()>0 and np.all(difference<leftover)
    gain=difference.sum(axis=0)/leftover.sum(axis=0)
    return dict(gain=gain,block_wins=np.sum(difference>0,axis=0),gain_blocks=difference/leftover)


def directions(a,b=None):
    if b is None:b=a
    return metric(a['beta'].imag,b['beta'].imag)


def influence(d):
    power=d['n'][:,None]*abs(d['g'][:,:,0])**2
    corr=d['n'][:,None,None]*np.conj(d['g'][:,:,:1])*d['g'][:,:,1:]
    total=power.sum(axis=0)
    without=(corr.sum(axis=0)-corr)/(total-power)[:,:,None]
    angles=metric(d['beta'].imag,without.imag)
    mag=np.linalg.norm(d['beta'].imag,axis=-1)
    ratio=np.linalg.norm(without.imag,axis=-1)/mag
    shares=power/total
    peak=shares.max(axis=0)
    n_eff=1/np.sum(shares**2,axis=0)
    # Absolute RMS predicted by the normalized phase pair, expressed in raw sample units before quadrature attenuation.
    scale=np.sqrt(total/d['n'].sum())
    return dict(min_cos=angles.min(axis=0),min_strength=ratio.min(axis=0),max_strength=ratio.max(axis=0),
               max_block_power=peak,eff_blocks=n_eff,carrier_rms=scale,phase_component=mag*scale,
               carrier_fraction=total/d['energy'].sum(axis=0),strong_index=np.argmax(shares,axis=0))


def transfer(d,k):
    a,b,c=d
    x=score(b,c)
    r=score(c,b)
    first=score(b,c,amp=True)
    second=score(c,b,amp=True)
    return dict(phase_rad=np.linalg.norm(a['beta'].imag,axis=-1),amplitude=np.linalg.norm(a['beta'].real,axis=-1),
         pair=a['beta'].imag,equivalent_mm=np.linalg.norm(a['beta'].imag,axis=-1)/k,
         direction=directions(b,c),time_gain=np.column_stack([x['gain'],r['gain']]),
         time_wins=np.column_stack([x['block_wins'],r['block_wins']]),amp_gain=np.column_stack([first['gain'],second['gain']]),
         passes=(x['gain']>0)&(r['gain']>0),**influence(a))


def cross(y,z,ky,kz):
    a=np.linalg.norm(y[0]['beta'].imag,axis=1)/ky
    b=np.linalg.norm(z[0]['beta'].imag,axis=1)/kz
    ratio=a/b
    cos=directions(y[0],z[0])
    split=[];gains=[]
    for first,last,factor in [(y,z,kz/ky),(z,y,ky/kz)]:
        gains.append(score(first[0],last[0],factor)['gain'])
        for i in (1,2):
            split.append(score(first[i],last[3-i],factor)['gain'])
    pair=(ratio>=.5)&(ratio<=2.)&(cos>=.8)
    both=pair&np.all(np.stack(gains)>0,axis=0)
    return dict(low_to_high=ratio,cosine=cos,band_gains=np.column_stack(gains),crossed_gains=np.column_stack(split),
                pair_pass=pair,band_pass=both,all_four=both&np.all(np.stack(split)>0,axis=0))


def trajectory(d):
    a,b,c=d
    bo=a['g'][:,KING,0]
    num=(a['n'][:,None]*np.conj(bo[:,None])*a['g'][:,KING,1:]).imag
    den=a['n']*abs(bo)**2
    return dict(seconds=a['time'],split=len(b['n']),weights=den/den.sum(),contributions=num/den.sum(),
                normalized_gain=np.r_[score(c,b)['gain_blocks'][:,KING],score(b,c)['gain_blocks'][:,KING]])

