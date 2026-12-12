"""Read the three complex products for the signed locations. No key is accepted."""
from pathlib import Path
import hashlib
import time
import json
from locate import HERE,np,LOCK,EXTRA,digest,write,scene,mapping,quality,initialize,parser,radar,sweep,check,DATES,GAP,N

def hashes():
    return {filename:h for h,filename in (s.split() for s in (HERE/'field.sha256').read_text().splitlines())}

def identity():
    parts=[LOCK,EXTRA,hashes()['targets.json'],radar.digest(),
           digest(HERE/'locate.py'),digest(HERE/'measure_blind.py')]
    return hashlib.sha256(''.join(parts).encode('ascii')).hexdigest()

def measure(args,date,rows,pts):
    start=time.monotonic()
    sha=identity()
    shelf=args.work/date
    shelf.mkdir(parents=True,exist_ok=True)
    dest=args.work/(date+'.npz')
    ids=[q['id'] for q in rows]
    with scene(args.root,date,verify=True) as sc:
        geo=mapping(sc,pts)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as f:
                assert str(f['digest'])==sha and np.array_equal(f['ids'],ids)
                assert np.array_equal(geo['pts'],f['points'])
                assert f['raw'].shape==(len(rows),35,N,5)
            return
        used,inv=np.unique(geo['pts'],axis=0,return_inverse=True)
        inv=inv.ravel()
        assert np.array_equal(used[inv],geo['pts'])
        print(date,len(used),'unique centers',flush=True)
        info,X,err=radar.transforms(shelf,sc,geo,GAP,sha)
        print(date,'grid',err,flush=True)
        info['pts']=used
        out=np.empty((len(used),N,5))
        tests=[]
        # Keep centers in sorted azimuth order. The inverse map puts every reference back in its own row.
        for i in range(0,len(used),32):
            cut=slice(i,min(i+32,len(used)))
            cache=shelf/f'part_{i:04d}.npz'
            if not cache.exists():
                y,qa=sweep.trace(info,X,GAP,radar.BINS,subset=cut)
                qa.pop('mean_coherence')
                qa.pop('cluster_mean_coherence')
                tmp=cache.with_suffix('.tmp.npz')
                np.savez(tmp,sha=sha,points=used[cut],qa=json.dumps(qa),data=y)
                tmp.replace(cache)
            with np.load(cache,allow_pickle=False) as b:
                assert str(b['sha'])==sha and np.array_equal(used[cut],b['points'])
                out[cut]=b['data']
                tests.append(json.loads(str(b['qa'])))
            print(date,cut.stop,len(used),round(time.monotonic()-start,2),flush=True)
        assert np.isfinite(out).all()
        qa=dict(direct_dft_error=err,input_files_verified=True,
                 median_coherence=float(np.median(out[:,:,2])),
                 grid_checks=sum(t['grid_checks'] for t in tests),
                 grid_disagreements=sum(t['grid_disagreements'] for t in tests),
                 grid_max_error_px=max(t['grid_max_error_px'] for t in tests),
                 max_direct_look_error=max(t['max_direct_look_error'] for t in tests),
                 digest=sha,protocol=LOCK,anonymous_input=hashes()['targets.json'])
        write(shelf/'measurements.json',qa)
        tmp=dest.with_suffix('.pending.npz')
        np.savez_compressed(tmp,digest=sha,date=date,ids=ids,points=geo['pts'],
              raw=out[inv].reshape(len(rows),35,N,5),spacing=geo['spacing'],
              scale=geo['scale_per_m'].reshape(len(rows),35),dt=geo['dt'])
        tmp.replace(dest)

def main():
    p=parser()
    p.add_argument('--dates',nargs='+',choices=DATES,default=DATES)
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    check(a.targets,hashes()['targets.json'])
    rows,pts=initialize(a)
    for date in a.dates:measure(a,date,rows,pts)

if __name__=='__main__':main()
