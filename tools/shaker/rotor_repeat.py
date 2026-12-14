"""Repeat both Hartelbrug checks with the empirically tested frequency grid.
The original code and the original readings stay separate. See rotor_alignment_plan.txt and issue 30.
Use separate, empty output folders for this run. Inputs are the same as the earlier tests.
"""
# keep the header validation exact. Change only the interpretation of the frequency grid and the corresponding zero padding.
from contextlib import contextmanager
from argparse import ArgumentParser
import json
from pathlib import Path
import rotor as r
import rotor_profiles as cache
import rotor_accel as accel
import rotor_verify as verify
import rotor_accel_check as recheck
import rotor_dose as dose
INTERVAL=19531.25
COUNT=61440

@contextmanager
def calibrated(source):
    path=source/'rotor_alignment.json'
    note=json.loads(path.read_bytes())
    assert note['verified'] and len(note['counts'])==6 and min(note['counts'])>=6
    assert note['trial_hz']==INTERVAL and note['header_hz']==r.DF and note['carrier_hz']==r.FREF
    assert note['plan']==r.sha(Path(__file__).with_name('rotor_alignment_plan.txt'))
    old=r.F0,r.DF,r.NFFT
    read=r.meta
    def set_grid():
        r.F0=r.FREF-r.HALF*INTERVAL
        r.DF=INTERVAL
        r.NFFT=COUNT
        assert r.D==r.C/(2*r.NFFT*r.DF)
        assert r.F0+r.HALF*r.DF==r.FREF
    def audited(file):
        r.F0,r.DF,r.NFFT=old
        try: p,t,dt,d=read(file)
        finally:set_grid()
        d.update(applied_grid=dict(header_interval_hz=old[1],interval_hz=r.DF,first_hz=r.F0,
            last_hz=r.F0+(r.COLS-1)*r.DF,transform_length=r.NFFT,alignment=r.sha(path),driver=r.sha(Path(__file__))))
        return p,t,dt,d
    r.meta=audited
    set_grid()
    try: yield
    finally:
        r.meta=read
        r.F0,r.DF,r.NFFT=old

def run(folder,source,batch,output,stages):
    assert source.resolve()!=output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    batch.mkdir(parents=True,exist_ok=True)
    lock=output/'applied_grid.json'
    original=source/'rotor_process.json'
    params=dict(original=r.sha(original),validation=r.sha(source/'rotor_alignment.json'),
        first_header_hz=r.F0,original_hz=r.DF,interval_hz=INTERVAL,transform_length=COUNT,carrier_hz=r.FREF,
        engines={p.name:r.sha(p) for p in (Path(file) for file in [__file__,r.__file__,cache.__file__,accel.__file__,dose.__file__,verify.__file__,recheck.__file__])})
    if lock.exists():
        assert params==json.loads(lock.read_bytes()) and (batch/'applied_grid.json').read_bytes()==lock.read_bytes()
    else:
        assert not (output/'rotor_self.json').exists() and not (batch/'rotor_cache.json').exists()
        r.save(lock,params)
        r.save(batch/'applied_grid.json',params)
    with calibrated(source):
        if 'rotation' in stages:
            print('motion checks',flush=True)
            if not (output/'rotor_self.json').is_file():
                r.first_run(folder,output/'rotor_self.json')
            r.extract(folder,output)
            r.results(output)
            verify.check(output)
            assert r.sha(output/'rotor_time.npy')==r.sha(source/'rotor_time.npy')
        if 'acceleration' in stages:
            print('acceleration checks',flush=True)
            cache.cache(folder,batch)
            accel.lock(folder,batch,output)
            accel.extract(folder,batch,output)
            accel.result(batch,output)
            recheck.run(folder,batch,output)
        if 'sensitivity' in stages:
            print('response checks',flush=True)
            dose.run(folder,batch,output)
    assert r.DF==params['original_hz']

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    for x in ['folder','source','batch','output']:cli.add_argument(x,type=Path)
    cli.add_argument('stages',nargs='+',choices=['rotation','acceleration','sensitivity'])
    args=cli.parse_args()
    run(**vars(args))

