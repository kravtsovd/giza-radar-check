"""Reconstruct the gain of the two-stage displacement estimator.

Study plan: https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7663501175
The perturbation is an imposed translation of an existing field. A chip
taken after translation need not have the periodic continuation of that chip.
No archaeology or mechanical parameter is used as an input here.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import fft
import injection_field as w
import injection
import precision
import x50
from precision_map import record

PLAN='https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7663501175'
H=np.array([0.,-.1,.1,-1.,1.])
EXTENT=(128,256,512,1024)
CORE=np.s_[52:76,48:80]
TAU=2*np.pi


def moment(x,y,dy,d):
    """Derivative of a continuous local maximum of log |C| in two coordinates."""
    u=TAU*fft.fftfreq(len(y))[:,None]
    v=TAU*fft.fftfreq(y.shape[1])[None,:]
    r=np.exp(1j*(d[0]*u+d[1]*v))
    a=fft.fft2(x).conj()*r
    b=fft.fft2(y)
    db=fft.fft2(dy)
    z=a*b
    p=z.sum()
    z/=p
    mu=np.array([(u*z).sum(),(v*z).sum()])
    m11,m12,m22=(u**2*z).sum(),(u*v*z).sum(),(v**2*z).sum()
    hessian=-(np.array([[m11,m12],[m12,m22]])-np.outer(mu,mu)).real
    b1=(a*db)/p
    partial=-(np.array([(u*b1).sum(),(v*b1).sum()])-mu*b1.sum()).imag
    eigenvalues=np.linalg.eigvalsh(-hessian)
    if eigenvalues[0]<=0:
        raise ValueError('non-maximal or singular fitted point')
    slope=np.linalg.solve(-hessian,partial)
    changed=fft.ifft2((db+1j*(u*slope[0]+v*slope[1])*b)*r)
    return slope,fft.ifft2(b*r),changed,eigenvalues


def two_stage(x,y,dy,baseline):
    # the core sees a field already shifted by the moving context peak.
    d=baseline[3:]
    outer,aligned,changed,c1=moment(x,y,dy,d)
    inner,_,_,c2=moment(x[CORE],aligned[CORE],changed[CORE],baseline[:2]-d)
    return outer+inner,dict(context=outer.tolist(),residual=inner.tolist(),
                             curvature=[c1.tolist(),c2.tolist()])


def open_fit(y,dy,moving):
    """First-order open-strip least squares. Project out a free complex scale."""
    den=np.vdot(y,y).real
    tangent=dy-y*(np.vdot(y,dy)/den)
    t=np.vdot(tangent,tangent).real
    # Each amplitude is refitted using only the measured chip and its reference.
    shift=[]
    residual=[]
    for z in moving:
        a=np.vdot(y,z)/den
        net=z/a-y
        delta=np.vdot(tangent,net).real/t
        shift.append(delta)
        residual.append(float(np.linalg.norm(net-delta*tangent)/np.sqrt(den)))
    return dict(shift=shift,normalized_residual=residual,tangent_norm=np.sqrt(t/den))


def sample(inputs,banks,idx,center,large=True):
    """Direct off-grid inverse DFT, including its exact derivative on the strip."""
    row,col=inputs['pts'][idx]
    p=inputs['prf']
    j=col-inputs['lo']
    width=w.W
    k=center
    f=inputs['first'][1]+np.arange(k,k+width)
    x=banks[1][k:k+width,j-64:j+64]
    rates=2j*np.pi*f/p
    a=np.exp(np.outer(np.arange(row-64,row+64),rates))/p
    dy=w.multiply(a*(-rates),x)
    moving=np.stack([w.multiply(a*np.exp(-rates*s),x) for s in H])
    y=moving[0]
    fixed=w.direct(banks[0],inputs['first'][0]+np.arange(len(banks[0])),
                   (row,col),inputs['lo'],p,center)
    # Identical chip, but translate it periodically *after* cropping.
    u=TAU*fft.fftfreq(128)[:,None]
    spectrum=fft.fft2(y)
    periodic=fft.ifft2(spectrum[None,:,:]*np.exp(-1j*H[:,None,None]*u))
    periodic[0]=y
    dp=fft.ifft2(spectrum*(-1j*u))
    shifted=np.concatenate([moving,periodic[1:]])
    out=dict(open_fit=open_fit(y,dy,moving),sizes={})
    for name,ref in [('self',y),('pair',fixed)]:
        raw=precision.register(np.concatenate([np.broadcast_to(ref,shifted.shape),shifted]),len(shifted))
        series=dict()
        for mode,obs,derivative in [('field',raw[:5],dy),('chip',raw[[0,5,6,7,8]],dp)]:
            prediction,extra=two_stage(ref,y,derivative,obs[0])
            if mode=='chip':
                assert np.max(abs(prediction-[1.,0.]))<1.e-8
            series[mode]=dict(predicted=prediction.tolist(),rows=obs.tolist(),**extra)
        out[name]=series
    for n in (EXTENT if large else EXTENT[:1]):
        if n==128:
            wide,change=y,dy
        else:
            rows=np.arange(row-n//2,row+n//2)
            b=np.exp(np.outer(rows,rates))/p
            wide=w.multiply(b,x)
            change=w.multiply(b*(-rates),x)
            assert w.rel(wide[n//2-64:n//2+64]-y,y)<1.e-9
        main,_,_,eigs=moment(wide,wide,change,np.zeros(2))
        # Relative squared mismatch across the artificial seam, compared with the whole interior.
        seam=np.linalg.norm(wide[0]-wide[-1])**2
        internal=np.linalg.norm(np.diff(wide,axis=0))**2
        out['sizes'][str(n)]=dict(self_context=main.tolist(),curvature=eigs.tolist(),
                                  seam_share=seam/(seam+internal),cycles=n*width/p)
    return out

def summary(samples,qa,raw):
    out={}
    for name in ('self','pair'):
        for mode in ('field','chip'):
            group=[row[name][mode] for row in samples]
            pred=np.array([t['predicted'] for t in group])
            rows=np.array([t['rows'] for t in group])
            mismatch=abs(rows[:,0,[0,1,3,4]]-raw[:,[0,1,3,4]]).max()
            if name=='pair':
                assert mismatch<1.e-8, float(mismatch)
            label=name+'_'+mode
            block=dict(predicted=w.stats(pred[:,0]),context_only=w.stats([g['context'][0] for g in group]))
            for j,h in [(1,.1),(3,1.)]:
                slopes=(rows[:,j+1,:2]-rows[:,j,:2])/(2*h)
                if name=='pair' and mode=='field':
                    previous=qa['calibration'][str(h)]['slopes']
                    assert np.max(abs(slopes-previous))<1.e-8
                good=(slopes[:,0]>=.8)&(slopes[:,0]<=1.2)
                err=abs(pred-slopes)
                block[str(h)]=dict(accuracy_count=int(good.sum()),fraction=float(good.mean()),
                     accuracy_gate=bool(good.mean()>=.8),gain=w.stats(slopes[:,0]),
                     range_gain=w.stats(slopes[:,1]),absolute_error=w.stats(err[:,0]),
                     range_error=w.stats(err[:,1]),median_error_gate=bool(np.median(err[:,0])<.002))
            out[label]=block
    z=np.array([row['open_fit']['shift'] for row in samples])
    positive={}
    for j,h in [(1,.1),(3,1.)]:
        slopes=(z[:,j+1]-z[:,j])/(2*h)
        good=(slopes>=.8)&(slopes<=1.2)
        positive[str(h)]=dict(gain=w.stats(slopes),accuracy_count=int(good.sum()),
                              accuracy_gate=bool(good.mean()>=.8))
    out['open_fit']=positive
    out['aperture']={n:dict(gain=w.stats([row['sizes'][n]['self_context'][0] for row in samples]),
                          seam=w.stats([row['sizes'][n]['seam_share'] for row in samples]))
                     for n in samples[0]['sizes']}
    return out


def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    sc=x50.scene(args.iceye,True)
    try:
        for case in args.cases:
            for idx in ([139,111] if case=='raw' else [139]):
                name=f'{case}{idx}.json'
                source=args.inject/name
                prior=json.loads(source.read_bytes())
                assert prior['source']==injection.source_digest()
                output=args.out/name
                if output.exists():
                    check=json.loads(output.read_bytes())
                    assert check['injection']==record(source) and check['script']==record(Path(__file__))
                    print('checked',output.name,record(output),flush=True)
                    continue
                data=dict(registration=PLAN,script=record(Path(__file__)),injection=record(source),case=case,site=idx,
                      centers_Hz=(w.SAMPLE-850).tolist(),shifts_px=H.tolist(),
                      quantiles=[0,10,50,90,100],row_order=['azimuth','range','coherence','context azimuth','context range'],
                      banks={})
                for tag,gap in injection.BANKS.items():
                    inputs,banks,shifts,meta=w.grid_info(sc,case,args.fine,gap)
                    previous=prior['banks'][tag]['qa']
                    assert meta['baseline_sha256']==previous['inputs']['baseline_sha256']
                    rows=[sample(inputs,banks,idx,i) for i in w.SAMPLE]
                    stats=summary(rows,previous,shifts[idx,w.SAMPLE])
                    data['banks'][tag]=dict(inputs=meta,stats=stats,samples=rows)
                    print(case,idx,tag,stats['pair_field']['0.1'],flush=True)
                injection.save(output,data)
    finally:
        sc.f.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('iceye','fine','inject','out'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--cases',nargs='+',choices=('c1','c2','noise','raw'),default=['c1','c2','noise','raw'])
    run(ap.parse_args())

