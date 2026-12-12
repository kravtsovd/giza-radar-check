"""Sliding complex correlation with a fractional alignment before the core fit.

The Fourier bins have 1 Hz spacing in the processing grid, not the pulse rate.
This implementation groups all looks at one spatial sample instead of all
spatial samples at one look. Neither a full-scene look stack nor raw pulses
are needed. See design.json and README for sources and ambiguity.
"""
from __future__ import annotations
from x50 import np, fft, Path
import functools
import time
import json

@functools.lru_cache(maxsize=8)
def derivatives(na,nr):
    a,r = 2j*np.pi*fft.fftfreq(na),2j*np.pi*fft.fftfreq(nr)
    # Six moments give a local Newton step for the magnitude squared.
    ia = np.broadcast_to(a[:,None],(na,nr)).ravel()
    ir = np.broadcast_to(r[None,:],(na,nr)).ravel()
    return a,r,np.stack((ia**0,ia,ir,ia*ia,ia*ir,ir*ir),axis=1).copy()

def local(cross,center,step,radius):
    n,na,nr = cross.shape
    a,r,_ = derivatives(na,nr)
    shift = step*np.arange(-radius,radius+1)
    phi_a = np.exp((center[:,0,None,None]+shift[None,:,None])*a)
    phi_r = np.exp((center[:,1,None,None]+shift[None,None,:])*r[None,:,None])
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        score = np.abs((phi_a @ cross) @ phi_r)
    winner = score.reshape(n,-1).argmax(axis=1)
    ia,ir = np.divmod(winner,len(shift))
    return center+np.stack([shift[ia],shift[ir]],axis=1),score[np.arange(n),ia,ir],(abs(ia-radius)==radius)|(abs(ir-radius)==radius)

def ground_truth(cross,base,step):
    val = base
    for grid in (.1,.01,.001,.0001):
        if grid<step:break
        val,score,_ = local(cross,val,grid,10)
    return val,score

def peak(cross,step,force_grid=False):
    """Check a circular integer maximum and then maximize on a subpixel grid."""
    n,na,nr = cross.shape
    a,r,D = derivatives(na,nr)
    m = abs(fft.ifft2(cross,workers=1)).reshape(n,-1).argmax(axis=1)
    base = np.column_stack((m//nr,m%nr))
    shape = np.array([na,nr])
    base = (base+shape//2)%shape-shape//2
    if force_grid:
        return ground_truth(cross,base,step)
    if np.any(base):
        nonzero = np.flatnonzero(np.any(base!=0,axis=1))
        x = cross.copy()
        x[nonzero] *= np.exp(base[nonzero,0,None,None]*a[:,None] + base[nonzero,1,None,None]*r)
    else:
        x = cross
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        f,u,v,uu,uv,vv = (x.reshape(n,-1) @ D).T
    z = f.conj()
    gx,gy = (u*z).real,(v*z).real
    h1,h2,h3 = (uu*z+u*u.conj()).real,(uv*z+u*v.conj()).real,(vv*z+v*v.conj()).real
    det = h1*h3-h2*h2
    ok = (h1<0)&(det>0)
    delta = np.column_stack([h2*gy-h3*gx,h2*gx-h1*gy])/np.where(ok,det,1.)[:,None]
    estimate = base+np.rint(np.clip(delta,-.5,.5)/step)*step
    pos,value,border = local(cross,estimate,step,2)
    slow = border | ~ok | (np.max(abs(delta),axis=1) > (.09 if step>.001 else .05))
    if slow.any():
        pos[slow],value[slow] = ground_truth(cross[slow],base[slow],step)
    assert np.isfinite(value).all() and np.isfinite(pos).all()
    return np.rint(pos/step)*step,value

def register(fields,gap=2,force_grid=False):
    z = fft.fft2(fields,workers=1)
    d, _ = peak(z[gap:]*z[:-gap].conj(),.01,force_grid)
    x = fields[:-gap,52:76,48:80]
    y = fields[gap:,52:76,48:80].copy()
    idx = np.flatnonzero((d!=0).any(axis=1))
    if idx.size:
        a,r,_ = derivatives(128,128)
        ph = np.exp(d[idx,0,None,None]*a[:,None]+d[idx,1,None,None]*r)
        y[idx] = fft.ifft2(z[gap:][idx]*ph,workers=1,overwrite_x=True)[:,52:76,48:80]
    residual,score = peak(fft.fft2(y)*fft.fft2(x).conj(),.0001,force_grid)
    coherence = score / (24*32*np.linalg.norm(x,axis=(1,2))*np.linalg.norm(y,axis=(1,2)))
    assert np.max(coherence)<=1+1e-8
    return np.column_stack((d+residual,coherence,d))

def extract(X,pts,lo,prf,first,span,width,gap,block=32,limit=None,validate=False,carrier=0):
    # In the inclusive convention a nominal 1700 Hz band has 1701 bins.
    left = int(np.ceil(-span/2-width/2))-first
    right = int(np.floor(-span/2+width/2))+1-first
    assert left>=0 and right+span<=len(X)
    count = span+1-gap
    if limit: count=min(count,limit)
    ticks = np.arange(count+gap-1)
    f = np.arange(left+first,right+first+span)+carrier
    raw = np.empty((len(pts),count,5),float)
    qa = {'max_direct_look_error':0.,'grid_checks':0,'grid_disagreements':0,'grid_max_error_px':0.,
          'n_bins':right-left,'n_pairs':count,'width_hz':width,'gap_hz':gap,'span_hz':span}
    start_time = time.monotonic()
    for index,(a,r) in enumerate(pts):
        spectrum = X[left:right+span,r-lo-64:r-lo+64]
        exp = np.exp(2j*np.pi/prf*np.outer(a+np.arange(-64,64),f)).T/prf
        m = right-left
        def direct(k):
            with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
                return exp[k:k+m].T @ spectrum[k:k+m]
        fixed = direct(0)
        for j in range(0,count,block):
            end = min(j+block,count)
            n = end-j
            seq = ticks[j:end+gap-1]
            images = np.empty((n+gap,128,128),complex)
            images[0] = fixed
            images[1:] = exp[seq+m,:,None]*spectrum[seq+m,None,:]
            images[1:] -= exp[seq,:,None]*spectrum[seq,None,:]
            np.cumsum(images,axis=0,out=images)
            fixed = images[n].copy()
            result = register(images,gap)
            raw[index,j:end] = result
            if end==count:
                check = direct(count+gap-1)
                err = np.linalg.norm(check-images[-1])/np.linalg.norm(check)
                qa['max_direct_look_error'] = max(qa['max_direct_look_error'],float(err))
                assert err < 1e-10
            if validate and j==0 and index%8==0:
                y = register(images,gap,True)
                d = abs(y[:,:2]-result[:,:2]).max(axis=1)
                qa['grid_checks'] += len(d)
                qa['grid_disagreements'] += int((d>1e-8).sum())
                qa['grid_max_error_px'] = max(qa['grid_max_error_px'],float(d.max()))
        if index in (0,1,4) or (index+1)%10==0:
            print('tracked',index+1,len(pts),round(time.monotonic()-start_time,2),flush=True)
    qa['median_center_coherence'] = float(np.median(raw[:149,:,2]))
    qa['fraction_moved_coarse'] = float((abs(raw[:,:,3:]).max(axis=-1)>0).mean())
    return raw,qa

def run(cache,out,width=1772.85,span=1700,gap=2,block=32,validate=False,subset=None,limit=None):
    with np.load(cache,allow_pickle=False) as f:
        source = {key:f[key] for key in f.files if key!='X'}
        pts = source['pts']
        if subset is not None:pts = pts[subset]
        X = f['X']
        raw,qa = extract(X,pts,int(f['lo']),float(f['prf']),int(f['first']-f['slice_hz']),
                         span,width,gap,block,limit,validate,carrier=int(f['slice_hz']))
    print(json.dumps(qa),flush=True)
    np.savez_compressed(out,**source,raw=raw,tracking=json.dumps(qa))
    return qa
