"""X50 two-stage registration sensitivity. No external package code runs here.

At 2 Hz, compare against the public map from 12 December. Inputs and scene
coordinates come from design.json and sweep_design.json. The 88.57-Hz
run is a separate test with much less overlap than the 2-Hz reconstruction.
"""
from pathlib import Path
import argparse
import os
import hashlib
import json
import numpy as np
import sweep
import x50
import precision


def capture(sc, work, case, gap, bins):
    # isolate the new measurements from the frozen coarse ledger.
    stem = 'fine_' + sweep.name(case,gap,bins)
    dest = work / (stem+'.npz')
    seal = work / (stem+'.sha256')
    code = {m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (sweep,precision,x50,precision.old)}
    if not dest.exists():
        print('new',stem,flush=True)
        info,X = sweep.bank_inputs(sc,case,work,gap,bins)
        raw,qa = precision.trace(info,X,gap,bins)
        print('result',stem,json.dumps(qa),flush=True)
        if qa['context_disagreements'] or qa['grid_disagreements']:
            raise ValueError('registration failed cross-check')
        tmp = dest.with_suffix('.pending.npz')
        np.savez_compressed(tmp,**info,raw=raw,tracking=json.dumps(qa),case=case,implementation=json.dumps(code))
        if dest.exists() or seal.exists():
            raise ValueError('another run is active')
        tmp.replace(dest)
        with seal.open('x') as f:
            f.write(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
    x50.check(dest,seal.read_text().split()[0])
    with np.load(dest,allow_pickle=False) as d:
        assert json.loads(str(d['implementation'])) == code
        assert d['raw'].shape == (169,sweep.N,5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iceye',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--gaps',nargs='+',type=float,default=[2.,88.57])
    p.add_argument('--cases',nargs='+',default=['raw'])
    p.add_argument('--bins',type=int,choices=(849,850,851),default=850)
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    digest,name=(sweep.HERE/'sweep_design.sha256').read_text().split()
    x50.check(sweep.HERE/name,digest)
    sc=x50.scene(a.iceye)
    try:
        for gap in a.gaps:
            assert 0<gap<=90
            for case in a.cases:
                assert case in ('raw','c1','c2','noise','phase_far','phase_near','cut_far','cut_near','endpoints')
                capture(sc,a.work,case,gap,a.bins)
    finally:
        sc.f.close()

if __name__=='__main__':
    main()
