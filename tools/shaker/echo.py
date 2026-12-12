"""Measure one limitation of one-look radar motion inference.

The series is the Bessel generating function (https://dlmf.nist.gov/10.12.E1)
at unit modulus. Fixed complex coefficients are allowed to have either sign.
Angular clocks, occupied bands, nominal displacement and calibration scenes
are given in echo_plan.json, sources.json and the public Umbra image headers.
"""
# the same phase must be used for corresponding static weights and moving phasors. A change of columns is independent of time order.
from fetch import Path, sha, dump, read, meta, HERE
from scipy.signal.windows import tukey
from scipy.special import jv
from scipy import fft
import numpy as np
import argparse, math

TAU=2*np.pi
PHASE=TAU*np.arange(72)/72
NUISANCE=np.linspace(-.5,.5,21)
N=2048

def layout(z,q):
    kr=z['Grid/Row/KCtr']
    lo,hi=z['PFA/Krg1'],z['PFA/Krg2']
    assert lo<kr<hi
    spacing=z['Grid/Col/SS']
    k=fft.fftshift(fft.fftfreq(N,spacing))
    t=np.linspace(z['ImageFormation/TStartProc'],z['ImageFormation/TEndProc'],100001)
    slope=np.tan(np.polynomial.polynomial.polyval(t,z['pfa']))
    if slope[-1]<slope[0]:t,slope=t[::-1],slope[::-1]
    assert np.all(np.diff(slope)>0)
    start=max(z['PFA/Kaz1'],kr*slope[0])
    end=min(z['PFA/Kaz2'],kr*slope[-1])
    keep=(k>=start)&(k<=end)
    kk=k[keep]
    clock=np.interp(kk/kr,slope,t)
    gradient,mid=np.polyfit(kk,clock,1)
    delta=clock-mid-gradient*kk
    common=(kk>=max(lo*slope[0],hi*slope[0]))&(kk<=min(lo*slope[-1],hi*slope[-1]))
    assert .8*len(kk)<=common.sum()<=len(kk)
    return dict(kr=kr,lo=lo,hi=hi,spacing=spacing,k=k,keep=keep,kk=kk,start=start,end=end,t=t,
                slope=slope,clock=clock,mid=mid,gradient=gradient,delta=delta,common=common,
                a=q['radial_rms_mm']*np.sqrt(2)*1.e-3)

def comb(g,f,order):
    n=np.arange(-order,order+1)
    beta=-TAU*g['kr']*g['a']
    coefficients=jv(n,beta)[None,:]*np.exp(1j*np.outer(PHASE,n))
    locations=-n*f*g['gradient']
    fixed=np.exp(-1j*TAU*np.outer(locations,g['kk']))
    with np.errstate(all='ignore'):
        y=coefficients@fixed
    assert np.isfinite(y).all()
    return y

def moving(g,f,linear=False):
    ticks=g['gradient']*g['kk'] if linear else g['clock']-g['mid']
    return np.exp(-1j*TAU*g['kr']*g['a']*np.sin(TAU*f*ticks+PHASE[:,None]))

def compare(a,b):
    dn=np.linalg.norm(a-b,axis=-1)
    ref=np.linalg.norm(b,axis=-1)
    oscillation=np.linalg.norm(b-1.,axis=-1)
    return dict(max_relative_rms=np.max(dn/ref),median_relative_rms=np.median(dn/ref),
                max_relative_to_variation=np.max(dn/oscillation),worst_bin=np.max(abs(a-b)))

def polar(g,f,steps,reference):
    z=g['lo']+(np.arange(steps)+.5)*(g['hi']-g['lo'])/steps
    u=g['kk'][None,:]/z[:,None]
    t=np.interp(u,g['slope'],g['t'])
    ok=(u>=g['slope'][0])&(u<=g['slope'][-1])
    common=g['common']
    assert ok[:,common].all()
    result=np.empty_like(reference)
    err=[]
    for i,sub in enumerate(np.array_split(PHASE,len(PHASE)//4)):
        c=slice(4*i,4*i+4)
        m=np.exp(-1j*TAU*z[None,:,None]*g['a']*np.sin(TAU*f*(t[None,:,:]-g['mid'])+sub[:,None,None]))
        result[c]=(m*ok).mean(axis=1)
        d=m[:,:,common]
        delta=reference[c][:,None,common]-d
        norm=np.sqrt(np.sum(abs(delta)**2,axis=(1,2)))
        move=np.sqrt(np.sum(abs(d-1.)**2,axis=(1,2)))
        err.extend(zip(norm/np.sqrt(d.shape[1]*d.shape[2]),norm/move))
    e=np.array(err)
    return result,dict(nodes=steps,worst_relative_rms=e[:,0].max(),median_relative_rms=np.median(e[:,0]),
                       worst_relative_to_variation=e[:,1].max(),minimum_range_fraction_by_bin=ok.mean(axis=0).min())

def theoretical(g,f):
    ideal=moving(g,f,True)
    true=moving(g,f)
    errors={}
    beta=TAU*g['kr']*g['a']
    for n in [1,2,3,4,6,20]:
        fixed=comb(g,f,n)
        errors[n]=compare(fixed,ideal)
        # Power-series upper bound on the sum of both omitted Bessel tails.
        tail=2*np.exp(beta**2/(4*(n+2)))*(beta/2)**(n+1)/math.factorial(n+1)/(1-beta/(2*(n+2)))
        errors[n]['tail_bound']=tail
        assert errors[n]['worst_bin']<tail+1e-12
    assert errors[20]['max_relative_rms']<1.e-12
    nonlinear=compare(fixed,true)
    return dict(order_errors=errors,central_nonlinearity=nonlinear,modulation_index=beta,
                first_spacing_m=abs(f*g['gradient']),power_by_order_per_side=jv(np.arange(7),beta)**2)

def observe(g,row):
    assert row.shape==(129,) and np.isfinite(row).all()
    idx=fft.fftshift(fft.fftfreq(len(row),g['spacing']))
    trim=.035*(g['end']-g['start'])
    good=(idx>g['start']+trim)&(idx<g['end']-trim)
    def spectrum(x):
        data=fft.ifftshift(x*tukey(x.shape[-1],.33),axes=-1)
        return fft.fftshift(fft.fft(data,axis=-1),axes=-1)[...,good]
    measured=spectrum(row.astype('complex128'))
    # Apply the measured finite aperture to every template. A common complex gain absorbs scalar FFT normalization.
    def templates(inside):
        expected=[]
        for u in NUISANCE:
            pred=np.zeros((len(inside),N),np.complex128)
            pred[:,g['keep']]=inside*np.exp(-1j*TAU*g['kk']*u*g['spacing'])
            img=fft.fftshift(fft.ifft(fft.ifftshift(pred,axes=-1),axis=-1),axes=-1)
            expected.append(spectrum(img[:,N//2-64:N//2+65]))
        return np.stack(expected)
    return measured,templates,idx[good]

def holdout(y,h):
    n=len(y)
    blocks=np.array_split(np.arange(n),8)
    err=0.
    records=[]
    assert h.shape[0]==21 and h.shape[1] in (1,72)
    for j in (0,1):
        train=np.concatenate(blocks[j::2])
        test=np.concatenate(blocks[1-j::2])
        a=h[...,train]
        coef=(a.conj()*y[train]).sum(axis=-1)/(abs(a)**2).sum(axis=-1)
        mse=np.sum(abs(a*coef[...,None]-y[train])**2,axis=-1)
        setting=np.unravel_index(mse.argmin(),mse.shape)
        pred=h[setting][test]*coef[setting]
        loss=np.sum(abs(pred-y[test])**2)
        err+=loss
        records.append(dict(train_parity=j,training_size=len(train),held_size=len(test),
                            offset_px=NUISANCE[setting[0]],phase_deg=setting[1]*5 if h.shape[1]>1 else None,
                            held_nrmse=np.sqrt(loss/np.sum(abs(y[test])**2))))
    return dict(error=np.sqrt(err/np.sum(abs(y)**2)),folds=records)

def run_test(d,q,src):
    i=q['trial']
    p=d/f'spot{i}.npy'
    assert sha(p.read_bytes())==read(d/f'spot{i}_input.json')['hash']
    xml=(d/f't{i}.xml').read_bytes()
    assert sha(xml)==src['xml_sha256']
    g=layout(meta(xml),q)
    a=np.load(p,allow_pickle=False)
    assert a.shape==(5,3000)
    y,model,idx=observe(g,a[2,1500-64:1500+65])
    reg=theoretical(g,2.)
    lone=holdout(y,model(np.ones((1,len(g['kk'])))))
    bands={}
    for f in [2,1,3]:
        fixed=comb(g,f,20)
        true=moving(g,f)
        lin=moving(g,f,True)
        radial,errors=polar(g,f,41,fixed)
        more,diagnostic=polar(g,f,81,fixed)
        r=dict(polar_grid=errors,polar_grid_81=diagnostic,range_integral_check=compare(radial,more))
        for name,series in [('comb',fixed),('linear',lin),('center',true),('range_average',radial)]:
            r[name]=holdout(y,model(series))
        assert abs(r['comb']['error']-r['linear']['error'])<1.e-10
        bands[f]=r
    err1=bands[2]['comb']['error']
    err2=bands[2]['center']['error']
    matched=max(err1,err2)<lone['error'] and abs(err1-err2)<=.05
    print('Trial',i,'single comb nonlinear polar',*[round(v,5) for v in (lone['error'],err1,err2,bands[2]['range_average']['error'])],bool(matched),flush=True)
    return dict(source=src['url'],input_sha256=sha(p.read_bytes()),theory=reg,
                rms_mm=q['radial_rms_mm'],spatial_k_center=g['kr'],clock_s_per_cycle_m=g['gradient'],
                nonlinear_clock_error_max_s=np.abs(g['delta']).max(),occupied=len(g['kk']),common=np.count_nonzero(g['common']),
                held_bins=len(idx),single=lone,frequencies=bands,comparison_pass=bool(matched))

def giza():
    # The nonlinear clock check above is for the two drive trials only. These are labels under the replica's convention.
    x=read(HERE.parent/'osiris'/'fixed_geometry.json')
    spacing,prf=x['spacing'][0],x['prf']
    dt=16.193/(.746*prf)
    s=x['s'][135]
    return dict(spacing_m=spacing,prf_hz=prf,dt_s_per_hz=dt,approx_scale_at_135=s,
                examples=[dict(depth_label_m=value,rate_hz=f,spacing_px=f*prf*dt,spacing_m=f*prf*dt*spacing)
                          for value in (None,13.25,16.25,43.,648.) for f in [value/s if value is not None else 2.]])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    d=p.parse_args().folder
    checksum,name=(HERE/'echo_plan.sha256').read_text().split()
    assert sha((HERE/name).read_bytes())==checksum
    plan=read(HERE/name)
    sources={r['test']:r for r in read(HERE/'sources.json')['scenes']}
    data={q['trial']:run_test(d,q,sources[q['trial']]) for q in plan['tests']}
    report=dict(plan_sha256=checksum,implementation_sha256=sha(Path(__file__).read_bytes()),
                results=data,passes=all(v['comparison_pass'] for v in data.values()),giza=giza())
    dump(d/'echo_result.json',report)
    print(sha((d/'echo_result.json').read_bytes()))

