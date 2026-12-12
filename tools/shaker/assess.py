"""Tone response at the selected moving reflector and 32 neighboring pixels in each scene."""
# the phase line and the adjacent difference have different physical units and clocks.
from fetch import HERE, read, sha, dump
from extract import verify_lock
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(HERE.parent/'king'))
import king_recheck as king

GRID=np.arange(50,501)/100.
TOL=.100000001
def trend(t,a):
    m=np.column_stack([np.ones(len(t)),t-t.mean()])
    return a-np.einsum('ij,j...->i...',m,np.linalg.lstsq(m,a,rcond=None)[0],optimize=False)

def oscillations(t,y,f):
    # Partial residual sum of squares for an affine fit versus adding both quadratures of one real tone.
    u=trend(t,y)
    theta=2*np.pi*t[:,None]*f
    c=trend(t,np.cos(theta))
    s=trend(t,np.sin(theta))
    c=c/np.linalg.norm(c,axis=0)
    s=s-c*np.sum(c*s,axis=0)
    s=s/np.linalg.norm(s,axis=0)
    return (abs(np.einsum('ti,tj->ij',c,u))**2+abs(np.einsum('ti,tj->ij',s,u))**2)/(np.linalg.norm(u,axis=0)**2)

def joint(t,y):
    n=trend(t,y)
    a=2*np.pi*t[:,None]*np.array([2.,4.])
    h=trend(t,np.column_stack([np.cos(a),np.sin(a)]))
    c=np.linalg.lstsq(h,n,rcond=None)[0]
    return dict(r2=1-np.linalg.norm(n-np.einsum('ij,j->i',h,c))**2/np.linalg.norm(n)**2,amplitude=np.sqrt(abs(c[:2])**2+abs(c[2:])**2))

def wins(v):
    return int(np.sum(v[0]>v[1:]))

def report(t,value,fgrid):
    assert value.shape==(len(fgrid),33)
    assert np.isfinite(value).all()
    i=np.where(fgrid==2.)[0].item()
    v=value[i]
    peaks=fgrid[np.argmax(value,axis=0)]
    best=peaks[0]
    rank=wins(v)
    a=abs(best-2)<=TOL
    c=dict(peak_hz=best,peak_score=float(np.max(value[:,0])),score_2hz=v[0],rank_2hz=rank,peer_median_2hz=np.median(v[1:]),
        peer_max_2hz=v[1:].max(),peer_peak_in_band=int(np.sum(np.abs(peaks[1:]-2)<=TOL)),tone_ok=a,location_ok=rank>=31,
        both=a and rank>=31,f_min=fgrid[0],f_max=fgrid[-1],seconds=np.ptp(t),binsize_hz=1/np.ptp(t),
        peer_2hz=v[1:],peer_peaks=peaks[1:])
    if fgrid[-1]>=4:
        z=value[np.where(fgrid==4.)[0].item()]
        c.update(score_4hz=z[0],rank_4hz=wins(z))
    return c

def complex_scan(t,x,L,direction):
    h=king.whiten(king.centered(np.exp(direction*2j*np.pi*t[:,None]*GRID)),L)
    y=king.whiten(king.centered(x),L)
    return abs(np.einsum('ti,tj->ij',h.conj(),y))**2 / (np.sum(abs(h)**2,axis=0)[:,None]*np.sum(abs(y)**2,axis=0))

def ideal(T):
    w=T*.5
    delta=T/384
    f=2.
    x=w*f
    G=np.sinc(x)+(.46/(2*.54))*(np.sinc(x-1)+np.sinc(x+1))
    diff=2*abs(np.sin(np.pi*f*delta))
    return dict(hamming_s=w,center_spacing_s=delta,hamming_gain_at_2hz=abs(G),
        difference_gain_at_2hz=diff,combined_abs_gain_at_2hz=abs(G)*diff)

def local(t,y,grid):
    centers=np.arange(t[0]+.875,t[-1]-.875+1e-6,.35)
    values=[]
    for h in centers:
        subset=abs(t-h)<=.875
        if subset.sum()<8:continue
        p=oscillations(t[subset],y[subset,0:1],grid)[:,0]
        values.append([h,grid[np.argmax(p)],p.max()])
    return values

def trial(number,folder):
    old=read(folder/f'shaker{number}.json')
    assert old['processor_sha256']==sha((HERE/'extract.py').read_bytes())
    p=folder/old['path']
    assert old['sha256']==sha(p.read_bytes())
    with np.load(p,allow_pickle=False) as f:
        z={k:f[k] for k in f.files}
    T=float(z['span'])
    t=z['adjacent_times']
    ta=z['interpolated_times']
    td=z['direct_time']
    y=king.complex_shift(z['registration_shift'],z['spacing'])
    obs,refs=king.reference_residual(y[:,:33],y[:,33:])
    chol=king.factor(refs,.25)
    assert len(t)==192 and np.all(np.diff(t)>0)
    tone=complex_scan(t,obs,chol,1)
    exact=king.score(obs,np.tile(np.exp(2j*np.pi*2*t)[:,None],(1,33)),chol)
    np.testing.assert_allclose(tone[np.where(GRID==2.)[0][0]],exact,rtol=1e-8,atol=1e-12)
    h=np.exp(2j*np.pi*2*t)[:,None]
    injected=complex_scan(t,h,chol,1)
    Q=report(t,tone,GRID)
    Q['king_rule_at_2hz']=Q['location_ok'] and Q['rank_2hz']>max(wins(z['median_power'][:33]),wins(np.linalg.norm(obs,axis=0)))
    ic=GRID[np.argmax(injected[:,0])]
    assert abs(ic-2)<=.0100001
    info=dict(trial=number,T=T,source_sha256=old['source']['chip_sha256'],
        azimuth_range_spacing_m=z['spacing'],support_s=z['tau_range_on_support'],power_retained=z['power_retained'],
        point_magnitude=abs(z['data_pixel'][0]),mag_rank=wins(abs(z['data_pixel'][:33])),
        median_power_rank=wins(z['median_power'][:33]),motion_rank=wins(np.linalg.norm(obs,axis=0)),
        median_registration_quality=np.median(z['registration_quality'][:,0]),largest_coarse_pixel=np.abs(z['registration_integer']).max(),
        recovered_injection_hz=ic,ideal_linear_example=ideal(T),
        main=Q,opposite=report(t,complex_scan(t,obs,chol,-1),GRID),
        ordinary=report(t,complex_scan(t,obs,None,1),GRID))
    pair=np.unwrap(z['registration_phase'],axis=0)
    look=np.unwrap(np.angle(z['central_look_values'].astype(complex)),axis=0)
    raw=z['direct_mm']
    use=(td>=t.min())&(td<=t.max())
    modes=[('both_axes',t,obs),('pair_phase',t,pair),('look_phase',ta,look),
        ('line',td,raw),('same_time_line',td[use],raw[use]),('referenced_line',td,raw-np.median(raw[:,33:],axis=1)[:,None])]
    profiles=dict(positive=Q,grid=GRID)
    for label,clock,trace in modes:
        lim=.5/np.diff(clock).max()
        freq=GRID[GRID<lim]
        data=trace[:,:33]
        scores=oscillations(clock,data,freq)
        r=report(clock,scores,freq)
        r['conservative_frequency_limit_hz']=lim
        checked=2.
        u=trend(clock,data[:,0])
        r['detrended_rms']=np.linalg.norm(u)/np.sqrt(len(u))
        if freq[-1]>=4:r['joint']=joint(clock,data[:,0])
        if number==9:r['sliding']=local(clock,data,freq)
        info[label]=r
        profiles[label]=scores[:,0]
    info['pixel_phase_full_rms_mm']=np.std(raw[:,0])
    info['units']="Shift axes in metres. Look and pair phase in radians. Direct phase line in mm. Normalized powers and explained fractions are unitless. Phase sign is not calibrated."
    profiles['positive']=tone[:,0]
    profiles['negative']=complex_scan(t,obs,chol,-1)[:,0]
    if number==9:
        info['main']['sliding_both_axes']=local(t,obs,GRID)
    return info,profiles

def main(folder):
    tests=[]
    spectra={}
    for i in (2,3,5,8,9):
        p,v=trial(i,folder)
        tests.append(p)
        spectra[str(i)]=v
        print(i,*[(k,round(p[k]['peak_hz'],2),p[k]['rank_2hz']) for k in ('main','both_axes','look_phase','line','same_time_line')])
    out=dict(protocol_sha256=sha((HERE/'protocol.sha256').read_bytes()),assessment_sha256=sha(Path(__file__).read_bytes()),
        pass_primary=all(u['main']['both'] for u in tests[:2]),tests=tests)
    dump(folder/'shaker_results.json',out)
    dump(folder/'shaker_profiles.json',spectra)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--replay',type=Path,default=HERE.parent/'replay')
    p.add_argument('--folder',type=Path,required=True)
    a=p.parse_args()
    verify_lock(a.replay)
    main(a.folder)

