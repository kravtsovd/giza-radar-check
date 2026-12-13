"""X50 extension past the ends of the line and the pair-center interval.

See https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7662179624
for the protocol and design.json for the acquisition and source links.
The score is separate. This program measures chips, using no target outcomes.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import x50
import sweep
import precision
from precision_map import BANKS, record

POSITIONS = 250
EXTRA = 402
PAIRS = 1701 + 2 * EXTRA
WIDTH = 850
BLOCK = 32
FILES = ('x50.py', 'sweep.py', 'precision.py', 'tracking.py', 'precision_map.py')
HERE = Path(__file__).resolve().parent


def locations(sc):
    base = x50.locations(sc)
    interval = np.arange(POSITIONS)
    pts = np.rint(x50.line(x50.LINE[:,3:], interval, x50.G['line_m'])).astype(int)
    assert np.array_equal(pts[:149], base[:149])
    return np.vstack((pts, base[-20:]))


def original(a, label):
    src = a.fine / ('fine_' + sweep.name('raw', BANKS[label][1], WIDTH) + '.npz')
    x50.check(src, src.with_suffix('.sha256').read_text().split()[0])
    with np.load(src,allow_pickle=False) as z:
        assert str(z['case']) == 'raw'
        return record(src), {k:z[k] for k in ('raw','spacing','pts','prf','first','delta')}


def spectra(a, sc, points, prf, first):
    # bound memory on a shared machine by transforming a few columns at a time.
    low = int(points[:,1].min())-64
    high = int(points[:,1].max())+64
    banks = {}
    answer = []
    checks = {}
    assert low>=0 and high<=sc.rows
    for f0 in first:
        offset = round(f0 % 1, 7)
        lower = -1800+offset
        if offset not in banks:
            target = a.work / f'grid_raw_extended_{offset:.7f}.npz'
            if not target.exists():
                t = np.empty((3601,high-low), complex)
                errors = []
                for j in range(low,high,64):
                    end = min(high,j+64)
                    d = x50.read_strip(sc, j, end)
                    sub, err = x50.spectrum(d, prf, lower, lower+3600)
                    t[:,j-low:end-low] = sub
                    errors.append(err)
                    del d, sub
                assert np.isfinite(t).all()
                tmp = target.with_suffix('.part.npz')
                np.savez(tmp, low=low, high=high, prf=prf, grid=t, lower=lower, errors=errors,
                         code=record(Path(__file__)), image=x50.DESIGN['sha256']['tif'])
                tmp.replace(target)
                target.with_suffix('.sha256').write_text(record(target)+'  '+target.name+'\n')
                del t
            x50.check(target,target.with_suffix('.sha256').read_text().split()[0])
            with np.load(target,allow_pickle=False) as z:
                assert z['low']==low and z['high']==high and z['prf']==prf and z['lower']==lower
                assert str(z['code'])==record(Path(__file__)) and str(z['image'])==x50.DESIGN['sha256']['tif']
                banks[offset] = z['grid']
                checks[target.name] = dict(max_direct_error=float(z['errors'].max()),sha256=record(target))
        start = int(round(f0-lower))
        assert abs(start+lower-f0)<1.e-9 and start>=0
        answer.append(banks[offset][start:start+PAIRS+WIDTH-1])
        assert answer[-1].shape==(PAIRS+WIDTH-1,high-low)
    return low,answer,checks


def measure(pt, low, freq, X, prf, check):
    # each half has its own exact first look. The old sliding helper expects at most 1701 centers.
    result = np.empty((PAIRS,5))
    check_rows = 0
    grid_error = direct = 0.
    for j, length in [(0,1252),(1252,1253)]:
        looks = [sweep.Looks(pt,low,f+j,v[j:j+length+WIDTH-1],prf,WIDTH) for f,v in zip(freq,X)]
        for t in range(0,length,BLOCK):
            # End the rolling updates one short of the last look to avoid stepping beyond the loaded bins.
            n = min(BLOCK,length-1-t)
            if n<=0:
                break
            fields = np.concatenate([s.block(t,n) for s in looks])
            current = precision.register(fields,n)
            result[j+t:j+t+n] = current
            if check and t==0:
                other = precision.register(fields,n,True)
                grid_error = max(grid_error,float(np.max(abs(other-current))))
                check_rows += n
        for side in looks:
            full = side.direct(length-1)
            direct = max(direct,float(np.linalg.norm(full-side.value)/np.linalg.norm(full)))
        result[j+length-1] = precision.register(np.stack([s.value for s in looks]),1)[0]
    assert np.isfinite(result).all() and direct<1.e-10 and grid_error<1.e-8
    return result, (check_rows,grid_error,direct)


def compare(raw, old):
    middle = np.concatenate((raw[:149],raw[-20:]))[:,EXTRA:-EXTRA]
    assert middle.shape == old.shape == (169,1701,5)
    diff = abs(middle-old)
    return dict(rows=int(np.prod(diff.shape[:2])),max_abs_error_by_column=diff.max(axis=(0,1)).tolist(),
                changed_1e8_by_column=(diff>1.e-8).sum(axis=(0,1)).tolist())


def collect(a,sc,label):
    src, old = original(a,label)
    pts = locations(sc)
    first = old['first']-EXTRA
    prf = float(sc.properties['iceye:processing_prf'])
    assert np.array_equal(np.concatenate((pts[:149],pts[-20:])),old['pts']) and prf==old['prf']
    assert abs(first[1]-first[0]-BANKS[label][1])<1.e-10
    assert min(first)>-prf/2 and max(first)+PAIRS+WIDTH-2<prf/2
    code = {f:record(HERE/f) for f in (*FILES,Path(__file__).name)}
    key = json.dumps(dict(code=code, origin=src, pairs=PAIRS, width=WIDTH, label=label),sort_keys=True)
    target = a.work / ('extended_'+label+'.npz')
    if not target.exists():
        low,X,checks = spectra(a,sc,pts,prf,first)
        saved = a.work / ('partial_'+label+'.npz')
        raw = np.zeros((len(pts),PAIRS,5))
        tests = np.zeros((len(pts),3))
        n = 0
        if saved.exists():
            with np.load(saved,allow_pickle=False) as z:
                assert str(z['key']) == key
                n = len(z['raw'])
                raw[:n] = z['raw']
                tests[:n] = z['tests']
        start = time.monotonic()
        for i in range(n,len(pts)):
            raw[i], tests[i] = measure(pts[i], low, first, X, prf, i%8==0)
            if (i+1)%10==0 or i in (0,1,4,len(pts)-1):
                print(label,i+1,len(pts),round(time.monotonic()-start,2),flush=True)
                tmp = saved.with_suffix('.next.npz')
                np.savez(tmp,key=key,raw=raw[:i+1],tests=tests[:i+1])
                tmp.replace(saved)
        tmp = target.with_suffix('.next.npz')
        np.savez_compressed(tmp,key=key,raw=raw,tests=tests,pts=pts,first=first,checks=json.dumps(checks),
                            spacing=old['spacing'],delta=old['delta'],prf=prf)
        tmp.replace(target)
        target.with_suffix('.sha256').write_text(record(target)+'  '+target.name+'\n')
    x50.check(target,target.with_suffix('.sha256').read_text().split()[0])
    with np.load(target,allow_pickle=False) as z:
        assert str(z['key'])==key and np.array_equal(pts,z['pts'])
        raw, tests = z['raw'], z['tests']
        assert raw.shape==(270,2505,5) and (tests[:,1]<1.e-8).all() and (tests[:,2]<1.e-10).all()
        qa = dict(original=src, archive=record(target), code=code,
                  dft=json.loads(str(z['checks'])), frequency0=first.tolist(), prf=prf,
                  sample_centers=[-1252,1252], guard=list(map(int,pts[-21])),
                  points=pts.tolist(), spacing=old['spacing'].tolist(), delta=float(old['delta']),
                  grid_pairs=int(tests[:,0].sum()), max_grid_error=float(tests[:,1].max()),
                  max_look_error=float(tests[:,2].max()), match=compare(raw,old['raw']))
        print(label,qa['match'],flush=True)
        return qa


def main(a):
    a.work.mkdir(parents=True,exist_ok=True)
    sc = x50.scene(a.iceye)
    try:
        results = {name:collect(a,sc,name) for name in ('G','F')}
        dest = a.work/'extension_measurements.json'
        with dest.open('x') as f:
            f.write(json.dumps(results,allow_nan=False,indent=2)+'\n')
        print(record(dest))
    finally:
        sc.f.close()


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ('iceye','fine','work'):
        p.add_argument('--'+opt,type=Path,required=True)
    main(p.parse_args())
