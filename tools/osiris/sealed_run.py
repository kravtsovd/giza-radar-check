"""Run the fixed X50 jobs in a dedicated directory with byte-level checks.

Call this file, not the underlying historical programs, when resuming work.
The signed estimator remains unchanged. A partial stage needs a new directory.
Only the ledger is a publication candidate. All large products stay private.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys

from x50 import HERE, DESIGN, iceye, check
sys.path.insert(0, str(HERE))  # Prefer the local X50 estimator over the six-scene module.
import measure
import score_line
import score_sweep
import sweep

JOBS=('line','conditions','extended','shift','mask','sweep','controls')
BASES=['x50.py','measure.py','tracking.py','sweep.py','score_line.py','side_review.py','score_sweep.py','focus.py',
       'design.json','sweep_design.json','sealed_run.py']
LEDGER='receipt.json'
LOCK='receipt.lock'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source(ice):
    for seal in ('measurement','sweep_code','design','sweep_design'):
        for row in (HERE/(seal+'.sha256')).read_text().splitlines():
            expected,filename=row.split()
            check(HERE/filename,expected)
    for ext,h in DESIGN['sha256'].items():
        check(ice/(DESIGN['scene']+'.'+ext),h)
    return dict(scene=DESIGN['scene'],input_sha256=DESIGN['sha256'],code={k:sha(HERE/k) for k in BASES}
                |{'iceye.py':sha(Path(iceye.__file__))},python=platform.python_version(),
                libraries={p:importlib.metadata.version(p) for p in ['numpy','scipy']})


def inventory(folder):
    out={}
    for path in sorted(folder.iterdir()):
        if path.is_symlink() or not path.is_file():
            raise ValueError('Unexpected object in calculation folder')
        if path.name not in (LEDGER,LOCK):
            if not path.suffix in ('.npz','.json'):
                raise ValueError('Unexpected cache file')
            out[path.name]=sha(path)
    return out


def previous(work,recipe):
    # the original file names encode only some parameters.
    actual=inventory(work)
    p=work/LEDGER
    if not p.exists():
        if actual:raise ValueError('Unsealed cache. Start in a new empty directory.')
        return dict(source=recipe,files={},stages=[])
    log=json.loads(p.read_text())
    if actual!=log['files'] or recipe!=log['source']:
        raise ValueError('Cached bytes, inputs, code or runtime have changed. Use a new directory.')
    return log


def execute(ice,work,job):
    raw=['raw','c1','c2','noise']
    if job=='line':
        measure.measure(ice,work,list(measure.CASES),False)
        for f in (score_line.edit_summary,score_line.benchmark):
            f(work,True)
        score_line.positive(work)
    elif job=='conditions':
        score_line.extra(work,True)
    elif job=='extended':
        measure.measure(ice,work,raw+['minus','plus'],True)
        score_line.long_bank(work,True)
    else:
        sc=sweep.geom.scene(ice)
        try:
            if job=='shift':
                for gap in (88.57,1,2):
                    for case in (raw+list(score_line.CHANGES) if gap==88.57 else ['raw']):
                        sweep.do(sc,work,case,gap,850)
                    if gap==88.57:
                        score_sweep.selectivity(work,gap)
                        score_sweep.localization(work,gap)
                    score_sweep.plots(work,'raw',gap,850,redo=True)
            elif job=='sweep':
                for gap in sweep.PLAN['observed_sweep']['declared_shifts']:
                    sweep.do(sc,work,'raw',gap,850)
                    score_sweep.plots(work,'raw',gap,850,redo=True)
            elif job=='mask':
                for bins in (849,851):
                    for gap in (88.57,1,2):
                        sweep.do(sc,work,'raw',gap,bins)
                        score_sweep.plots(work,'raw',gap,bins,redo=True)
            elif job=='controls':
                for gap in (1,2):
                    for case in raw+list(score_line.CHANGES):
                        sweep.do(sc,work,case,gap,850)
                    score_sweep.selectivity(work,gap)
                    score_sweep.localization(work,gap)
        finally:
            sc.f.close()


def run(args):
    if not __debug__:raise RuntimeError('Checks must stay enabled')
    work=args.work
    if work.is_symlink():raise ValueError('Choose a local output folder')
    work.mkdir(parents=True,exist_ok=True)
    with (work/LOCK).open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=previous(work,source(args.iceye))
        print('Verified cached files',len(receipt['files']),flush=True)
        for job in args.stages:
            if job in receipt['stages']:continue
            if job=='conditions' and 'line' not in receipt['stages']:
                raise ValueError('Run line before conditions')
            print('Starting',job,flush=True)
            execute(args.iceye,work,job)
            if receipt['source']!=source(args.iceye):raise ValueError('Source changed during calculation')
            receipt['files']=inventory(work)
            receipt['stages'].append(job)
            p=work/LEDGER
            tmp=p.with_suffix('.writing')
            tmp.write_text(json.dumps(receipt,sort_keys=True,indent=1,allow_nan=False)+'\n')
            tmp.replace(p)
            print('Stage sealed',job,len(receipt['files']),sha(p),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iceye',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('stages',nargs='+',choices=JOBS)
    run(p.parse_args())

