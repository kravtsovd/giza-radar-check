"""Reconstruct the 850-Hz experiment. See sweep_design.json for observed inputs.

The figure gives a nonintegral 88.57-Hz offset. Evaluating both Fourier
grids directly keeps the pair centroids exactly on integer Hz. A leap is
the distance between successive pair centroids, not the pair separation.
"""
from __future__ import annotations
import x50 as geom
from x50 import np, json, Path, HERE
import tracking
import argparse
import time

PLAN = json.loads((HERE/'sweep_design.json').read_text())
N = PLAN['figure4']['pairs']

def cache_name(work,case,phase):
    return work/f'grid_{case}_{phase:.7f}.npz'

def field(sc,case,pts):
    lo = int(pts[:,1].min())-64
    data = geom.read_strip(sc,lo,int(pts[:,1].max())+64)
    qa = {}
    if case.startswith('noise'):
        if case=='noise':
            data,qa = geom.noise(data)
        else:
            seed = int(case[5:])
            spectrum = geom.fft.fft2(data,workers=1,overwrite_x=True)
            rng = np.random.default_rng(seed)
            for i in range(0,len(spectrum),256):
                part = spectrum[i:i+256]
                part[:] = abs(part)*np.exp(1j*rng.uniform(-np.pi,np.pi,part.shape))
            data = geom.fft.ifft2(spectrum,workers=1,overwrite_x=True)
            qa['random_seed'] = seed
    elif case not in ('raw','c1','c2','endpoints'):
        qa=geom.band_edit(data,lo,pts,case)
    return data,lo,qa

def bank_inputs(sc,case,work,gap,bins):
    offset = {'c1':-2100,'c2':-1300}.get(case,0)
    total = 148. if case=='endpoints' else geom.G['line_m']
    pts = geom.locations(sc,offset,total)
    prf = float(sc.properties['iceye:processing_prf'])
    first = -850.-(bins-1)/2+np.array([-gap,gap])/2
    d = None
    spectra = []
    qa = []
    for f0 in first:
        phase = round(f0%1,7)
        fn = cache_name(work,case,phase)
        if not fn.exists():
            if d is None:
                d,lo,meta = field(sc,case,pts)
            X,err = geom.spectrum(d,prf,-1400+phase,1400+phase)
            tmp = fn.with_suffix('.partial.npz')
            np.savez(tmp,X=X,pts=pts,low=lo,prf=prf,qa=json.dumps(dict(meta,direct_dft_error=err)))
            tmp.replace(fn)
        with np.load(fn,allow_pickle=False) as z:
            start = int(round(f0+1400-phase))
            assert abs(start-1400+phase-f0)<1.e-8
            assert np.array_equal(pts,z['pts']) and prf==z['prf']
            lo = int(z['low'])
            X=z['X'][start:start+bins+N-1]
            assert len(X)==bins+N-1
            spectra.append(X)
            qa.append(json.loads(str(z['qa'])))
    result = dict(pts=pts,s=geom.scale(sc,total),delta=16.193/(.746*prf),spacing=sc.spacing[::-1],prf=prf,
                  true_dt=sc.T/sc.properties['iceye:processing_bandwidth_azimuth'],qa=json.dumps(qa),first=first,lo=lo)
    return result,spectra

class Looks:
    """Rank-one edge updates on a single chip. Never interpolate Doppler bins."""
    def __init__(self,pt,lo,f0,X,prf,bins):
        row,col=pt
        self.X=X[:,col-lo-64:col-lo+64]
        freq = f0+np.arange(len(X))
        self.A=np.exp(2j*np.pi/prf*np.outer(freq,row+np.arange(-64,64)))/prf
        self.bins = bins
        self.value = self.direct(0)
    def direct(self,j):
        cut = slice(j,j+self.bins)
        with np.errstate(invalid='ignore',over='ignore',divide='ignore'):
            return self.A[cut].T @ self.X[cut]
    def block(self,start,num):
        m=self.bins
        out=np.empty((num+1,128,128),complex)
        out[0] = self.value
        j=slice(start,min(start+num,N-1))
        add=slice(j.start+m,j.stop+m)
        k=j.stop-j.start
        out[1:1+k] = self.A[add,:,None]*self.X[add,None,:]
        out[1:1+k] -= self.A[j,:,None]*self.X[j,None,:]
        np.cumsum(out[:1+k],axis=0,out=out[:1+k])
        self.value = out[k].copy()
        return out[:num]

def trace(info,X,gap,bins,block=32,check=True,subset=None):
    pts = info['pts'] if subset is None else info['pts'][subset]
    out = np.empty((len(pts),N,5))
    qa = dict(gap_Hz=gap,bins=bins,pairs=N,max_direct_look_error=0.,grid_checks=0,grid_disagreements=0,grid_max_error_px=0.)
    stamp = time.monotonic()
    for i,pt in enumerate(pts):
        sides = [Looks(pt,info['lo'],freq,spec,info['prf'],bins) for freq,spec in zip(info['first'],X)]
        for j in range(0,N,block):
            n=min(block,N-j)
            fields = np.concatenate([side.block(j,n) for side in sides])
            disp = tracking.register(fields,gap=n)
            out[i,j:j+n]=disp
            if check and i%8==0 and j==0:
                exact = tracking.register(fields,gap=n,force_grid=True)
                err = np.max(abs(exact[:,:2]-disp[:,:2]),axis=1)
                qa['grid_checks']+=len(err)
                qa['grid_disagreements']+=int((err>1e-8).sum())
                qa['grid_max_error_px']=max(qa['grid_max_error_px'],float(err.max()))
        for side in sides:
            last = side.direct(N-1)
            rel = float(np.linalg.norm(last-side.value)/np.linalg.norm(last))
            assert rel<1e-10
            qa['max_direct_look_error']=max(qa['max_direct_look_error'],rel)
        if i in (0,4) or (i+1)%20==0:
            print('measured',i+1,len(pts),round(time.monotonic()-stamp,1),flush=True)
    qa['mean_coherence'] = float(out[:-20,:,2].mean()) if len(out)>20 else None
    qa['cluster_mean_coherence'] = float(out[120:149,:,2].mean()) if len(out)>=149 else None
    return out,qa

def name(case,gap,bins):
    return f'{case}_w{bins}_b{gap:g}'.replace('.','d')

def do(sc,work,case,gap,bins=850):
    label = name(case,gap,bins)
    dest = work/f'sweep_{label}.npz'
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            assert f['raw'].shape==(169,N,5)
        return
    print('start',label,flush=True)
    info,X=bank_inputs(sc,case,work,gap,bins)
    raw,qa=trace(info,X,gap,bins)
    print('measured',label,json.dumps(qa),flush=True)
    tmp=dest.with_suffix('.pending.npz')
    np.savez_compressed(tmp,**info,raw=raw,tracking=json.dumps(qa),case=case)
    tmp.replace(dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iceye',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=['raw'])
    p.add_argument('--gaps',type=float,nargs='+',default=PLAN['observed_sweep']['declared_shifts'])
    p.add_argument('--bins',type=int,default=850,choices=(849,850,851))
    args=p.parse_args()
    assert all(0<g<=90 for g in args.gaps)
    assert all(case in ['raw','c1','c2','endpoints','cut_near','cut_far','phase_near','phase_far','noise'] or
               (case.startswith('noise') and case[5:].isdigit()) for case in args.cases)
    digest,file=(HERE/'sweep_design.sha256').read_text().split()
    geom.check(HERE/file,digest)
    args.work.mkdir(parents=True,exist_ok=True)
    sc=geom.scene(args.iceye)
    try:
        for gap in args.gaps:
            for case in args.cases:
                do(sc,args.work,case,gap,args.bins)
    finally:
        sc.f.close()

if __name__=='__main__':
    main()

