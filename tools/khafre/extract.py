"""Measure the eight targets, 32 control layouts and the reference circle.

Use with geometry.py and ../osiris. Input hashes and coordinate conventions
are locked in protocol.json. The output is an offset series, not an image
of the subsurface. Work files include parts of the original complex images.
Keep them local.
"""
from __future__ import annotations
from geometry import Path, np, scene, geometry, LOCK, DATES, GAPS, N, json, write, HERE, hashlib
from geometry import core
from x50 import iceye, read_strip, spectrum
import sweep
import argparse
import time

BINS=850

def digest():
    code=['geometry.py','extract.py','../osiris/x50.py','../osiris/tracking.py',
          '../osiris/sweep.py',core.__file__,iceye.__file__]
    h=hashlib.sha256(LOCK.encode())
    for name in code:
        h.update((HERE/name).read_bytes())
    return h.hexdigest()

def transforms(work,sc,geo,gap,sha):
    low,high=int(geo['pts'][:,1].min()-64),int(geo['pts'][:,1].max()+64)
    first=-850.-(BINS-1)/2+np.array([-gap,gap])/2
    prf=geo['prf']
    spectra,errors={},{}
    for phase in np.unique(np.round(first%1,7)):
        path=work/f'fourier_{phase:.7f}.npy'
        meta=path.with_suffix('.json')
        shape=(2801,high-low)
        if not (path.exists() and meta.exists()):
            # Spanning every azimuth sample is essential. Chunk by range only.
            tmp=path.with_suffix('.pending.npy')
            data=np.lib.format.open_memmap(tmp,dtype=complex,mode='w+',shape=shape)
            err=[]
            for offset in range(low,high,144):
                end=min(offset+144,high)
                if isinstance(sc,iceye.Iceye):
                    strip=read_strip(sc,offset,end)
                else:
                    strip=sc.read([0,offset],[sc.im['rows'],end-offset]).astype(complex)
                X,e=spectrum(strip,prf,-1400+phase,1400+phase)
                data[:,offset-low:end-low]=X
                err.append(e)
                del X,strip
            data.flush()
            del data
            tmp.replace(path)
            write(meta,dict(key=sha,low=low,high=high,prf=prf,phase=phase,direct_error=err))
        m=json.loads(meta.read_text())
        assert (m['key'],m['low'],m['high'],m['prf'],m['phase'])==(sha,low,high,prf,phase)
        spectra[phase]=np.load(path,mmap_mode='r',allow_pickle=False)
        assert spectra[phase].shape==shape
        errors[str(phase)]=max(m['direct_error'])
    fields=[]
    for f in first:
        phase=round(f%1,7)
        j=int(round(f+1400-phase))
        assert abs(j-1400+phase-f)<1e-8
        fields.append(spectra[phase][j:j+BINS+N-1])
        assert len(fields[-1])==BINS+N-1
    return dict(prf=prf,lo=low,first=first),fields,errors

def run(root,work,date,gaps,surfaces):
    key=digest()
    shelf=work/date
    shelf.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with scene(root,date) as sc:
        geo=geometry(sc)
        # Process the reference positions and named locations early, then 32 layouts.
        index=np.arange(len(geo['pts'])-32).reshape(2,2,33,8)
        refs=np.arange(index.size,index.size+32)
        for gap in gaps:
            positions=index[:surfaces].transpose(2,0,1,3).ravel()
            wanted=np.r_[refs,positions]
            used,order,inv=np.unique(geo['pts'][wanted],axis=0,return_index=True,return_inverse=True)
            renumber=np.argsort(order)
            used=used[renumber]
            inv=np.argsort(renumber)[inv.ravel()]
            assert np.array_equal(geo['pts'][wanted],used[inv])
            label=sweep.name(date,gap,BINS)
            dest=work/f'{label}_s{surfaces}.npz'
            print('job',label,len(used),flush=True)
            if dest.exists():
                with np.load(dest,allow_pickle=False) as a:
                    assert str(a['key'])==key and np.array_equal(used,a['pts'])
                    assert a['raw'].shape==(len(used),N,5)
                continue
            info,X,errors=transforms(shelf,sc,geo,gap,key)
            print('grid',errors,flush=True)
            info['pts']=used
            raw=np.zeros((len(used),N,5))
            quality=[]
            for i in range(0,len(used),32):
                sl=slice(i,min(i+32,len(used)))
                dst=shelf/f'{label}_part_{i:04d}.npz'
                if not dst.exists():
                    y,qa=sweep.trace(info,X,gap,BINS,subset=sl)
                    qa.pop('mean_coherence')
                    qa.pop('cluster_mean_coherence')
                    tmp=dst.with_suffix('.pending.npz')
                    np.savez(tmp,key=key,pts=used[sl],data=y,qa=json.dumps(qa))
                    tmp.replace(dst)
                with np.load(dst,allow_pickle=False) as x:
                    assert str(x['key'])==key and np.array_equal(used[sl],x['pts'])
                    raw[sl]=x['data']
                    quality.append(json.loads(str(x['qa'])))
                print(date,gap,sl.stop,len(used),round(time.monotonic()-start,1),flush=True)
            assert np.isfinite(raw).all()
            qa={k:sum(v[k] for v in quality) for k in ['grid_checks','grid_disagreements']}
            qa.update({k:max(v[k] for v in quality) for k in ['grid_max_error_px','max_direct_look_error']})
            qa.update(direct_dft_relative_error=errors,median_coherence=np.median(raw[:,:,2]),
                      min_coherence=np.min(raw[:,:,2]),max_coherence=np.max(raw[:,:,2]),
                      unique_points=len(used),requests=len(wanted),protocol_sha256=LOCK,
                      input_sha256_verified=True,measurer_sha256=key)
            print('qa',qa,flush=True)
            write(dest.with_suffix('.json'),qa)
            tmp=dest.with_suffix('.pending.npz')
            np.savez_compressed(tmp,key=key,protocol=LOCK,raw=raw,wanted=wanted,inv=inv,pts=used,
                spacing=geo['spacing'],scale=geo['scale_per_m'],dt=geo['dt'],prf=geo['prf'],gap=gap,surfaces=surfaces)
            tmp.replace(dest)
            del raw,X

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--dates',choices=DATES,nargs='+',default=DATES)
    p.add_argument('--gaps',type=float,choices=GAPS,nargs='+',default=GAPS)
    a=p.parse_args()
    # No partial-surface result may substitute for the locked geometry.
    for gap in a.gaps:
        for date in a.dates:
            run(a.root,a.work,date,[gap],2)

if __name__=='__main__':main()
