"""An explicit second implementation with a 0.0001 pixel context grid.

The former context grid is retained in tracking.py. The original predictor
hash covers its peak finder, sliding windows and aperture bank. No global
patches to the signed code or the other running process are needed.
See ../validation/precision_plan.json and sweep_design.json for sources.
"""
from __future__ import annotations
import time
import tracking as old
from x50 import np, fft
from sweep import N, Looks

FINE=0.0001


def register(fields,gap,force_grid=False,context_step=FINE):
    # both shifts are added in native pixels only after fractional phase alignment.
    assert len(fields)==2*gap and context_step in (.01,FINE)
    spectrum=fft.fft2(fields,workers=1)
    cross=spectrum[gap:]*spectrum[:gap].conj()
    step,_=old.peak(cross,context_step,force_grid)
    sl=np.s_[:,52:76,48:80]
    reference=fields[:gap][sl]
    moving=fields[gap:][sl].copy()
    idx=np.flatnonzero(np.any(step!=0,axis=1))
    if len(idx):
        w,v,_=old.derivatives(128,128)
        shift=np.exp(step[idx,0,None,None]*w[:,None]+step[idx,1,None,None]*v)
        moving[idx]=fft.ifft2(spectrum[gap:][idx]*shift,workers=1,overwrite_x=True)[sl]
    core=fft.fft2(moving,workers=1)*fft.fft2(reference,workers=1).conj()
    residual,power=old.peak(core,FINE,force_grid)
    norm=24*32*np.linalg.norm(reference,axis=(1,2))*np.linalg.norm(moving,axis=(1,2))
    coherence=power/norm
    assert np.isfinite(coherence).all() and coherence.max()<=1+1.e-8
    return np.column_stack([step+residual,coherence,step])


def trace(info,X,gap,bins,block=32,check=True,subset=None,context_step=FINE):
    pts=info['pts'] if subset is None else info['pts'][subset]
    qa=dict(context_px=context_step,core_px=FINE,gap_Hz=gap,bins=bins,pairs=N,grid_checks=0,
            grid_disagreements=0,grid_max_error_px=0.,max_direct_look_error=0.,context_disagreements=0)
    result=np.empty((len(pts),N,5))
    started=time.monotonic()
    for i,pt in enumerate(pts):
        looks=[Looks(pt,info['lo'],f,u,info['prf'],bins) for f,u in zip(info['first'],X)]
        for start in range(0,N,block):
            n=min(block,N-start)
            fields=np.concatenate([s.block(start,n) for s in looks])
            values=register(fields,n,context_step=context_step)
            result[i,start:start+n]=values
            if check and i%8==0 and not start:
                grid=register(fields,n,True,context_step)
                err=abs(grid-values)
                qa['grid_checks']+=n
                qa['context_disagreements']+=int((err[:,3:].max(axis=1)>1.e-8).sum())
                qa['grid_disagreements']+=int((err[:,:2].max(axis=1)>1.e-8).sum())
                qa['grid_max_error_px']=max(qa['grid_max_error_px'],float(err[:,:2].max()))
        for side in looks:
            ref=side.direct(N-1)
            rel=float(np.linalg.norm(ref-side.value)/np.linalg.norm(ref))
            assert rel<1.e-10
            qa['max_direct_look_error']=max(qa['max_direct_look_error'],rel)
        if i in (0,4) or (i+1)%20==0:
            print('measured fine',i+1,len(pts),round(time.monotonic()-started,1),flush=True)
    qa['mean_coherence']=float(result[:-20,:,2].mean()) if len(result)>20 else None
    qa['cluster_mean_coherence']=float(result[120:149,:,2].mean()) if len(result)>=149 else None
    return result,qa

