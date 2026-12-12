"""Repeat published numerical tests without changing the checked files.

Sources: the three dates and six arrays in replay/inputs.json, the fixed
plans in king/, and the protocol and traced coordinates in lngs/.
The native products are not needed for these checks.
"""
import json
import os
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / 'data/evidence/king'
R = ROOT / 'tools/replay'


def run(tool, *args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='')
    for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[v] = '1'
    return subprocess.check_output([sys.executable, '-B', ROOT / 'tools' / tool, *args],
                                   cwd=ROOT, env=env, text=True)


def load(p):
    return json.loads(p.read_bytes())


def compare(x, y, at=''):
    # ranks and choices must agree exactly. Only floating point residuals have a numerical tolerance.
    if isinstance(x, dict) and isinstance(y, dict) and x.keys() == y.keys():
        for k in x:
            compare(x[k], y[k], at + '/' + str(k))
        return
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i,(a,b) in enumerate(zip(x,y)):
            compare(a, b, at + '/' + str(i))
        return
    if isinstance(x,float) and isinstance(y,float) and math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-10):
        return
    if x != y or type(x) is not type(y):
        raise ValueError('Difference at ' + at + '  ' + str(x)[:80] + ' versus ' + str(y)[:80])


def verify():
    if not __debug__:
        raise RuntimeError('Run with normal assertion checks enabled.')
    print(run('check_public.py').strip())
    print(run('replay/run.py').strip())
    run('king/verify_transfer.py','--results',K,'--replay',R)
    print('Transfer ranks, peak intervals and input hashes verified.')
    with tempfile.TemporaryDirectory(prefix='giza-replay-') as tmp:
        tmp = Path(tmp)
        run('king/king_recheck.py','--out',tmp/'king','npz')
        compare(load(tmp/'king/king_npz.json'),load(ROOT/'tools/king/king_npz.json'))
        print('Three date track scores verified.')
        for name,filename in [('references','reference_check.json'),('azimuth','azimuth_check.json')]:
            scratch = tmp / name
            shutil.copytree(K / name, scratch)
            (scratch / filename).unlink()
            run('king/verify_'+name+'.py',scratch)
            audit = load(scratch / filename)
            expected = load(K / name / filename)
            # Independent matrix methods need to meet their tolerance. The final rounding error can vary by library.
            for key in ['max_absolute_error','max_focus_difference']:
                if key in expected:
                    if not 0 <= audit.pop(key) < 1.e-10 or not 0 <= expected.pop(key) < 1.e-10:
                        raise ValueError(name + ' tolerance')
            compare(audit, expected)
            print(name, audit.get('groups'), 'groups verified.')
    compare(json.loads(run('lngs/plan.py')), load(ROOT / 'tools/lngs/plan_results.json'))
    print('Gran Sasso calculation verified from the supplied drawing coordinates.')


if __name__ == '__main__':
    verify()

