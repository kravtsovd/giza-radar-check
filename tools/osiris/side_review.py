"""Review side-power statistics separately from the frozen depth predictor.

A zero surface or constant rank carries no correlation. Never turn it into
a zero coefficient. The comparison is against the side POWER from x50.py,
calibrated in that file's original single-layer coordinates, for every trial.
The 1990-sample fits have no matching 1300-sample predictor.
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import focus as f

def side(x,L,detail=False):
    Z=f.Z
    if L.shape!=(16,)+x.shape or not np.isfinite(L).all() or not np.isfinite(x).all():
        raise ValueError("Expected finite maps on a common comparison grid")
    def ranks(m):
        a=rankdata(m[:,Z>=8.].ravel())
        a-=a.mean()
        norm=np.linalg.norm(a)
        return a/norm if norm>0 else None
    a=ranks(x)
    def rho(y):
        b=ranks(y)
        if a is None or b is None:return None
        v=float(np.sum(a*b))
        assert np.isclose(v,np.sum(b*a))
        return min(1.,max(-1.,v))
    nominal=rho(L[5])
    record=dict(rho=nominal,defined=nominal is not None,
                predictor='Fixed single-layer baseline. Rows at nominal depths of 8 m or more. See x50.side_power.')
    if detail:
        spec=[rho(y) for y in L]
        shifted=[rho(np.roll(L[5],s,axis=0)) for s in range(8,142)]
        peak=max((s for s in spec if s is not None),default=None)
        finite=[s for s in shifted if s is not None]
        record.update(rho_by_scale_05_to_20=spec,
                      peak_scale=None if peak is None else (spec.index(peak)+5)/10,
                      shifted_equal_or_above=None if nominal is None else sum(s>=nominal for s in finite),
                      shifts=len(finite),undefined_shifts=len(shifted)-len(finite))
    return record

def infer(source,dest,mode='median',fixed=None,boundary=0.,metadata=False,order='normal',
          width=1300,component='both',full=True,check=True):
    # Keep focus.py byte identical to the sealed blind trial. Only the reporting
    # of the secondary, fixed-coordinate comparison changes in this entry point.
    with np.load(source,allow_pickle=False) as archive:
        y=f.correct(archive,mode,fixed,component)
        if order=='shuffle':
            y=y[:,np.random.default_rng(1901).permutation(y.shape[1])]
        s,delta=archive['s'],float(archive['true_dt' if metadata else 'delta'])
        L=archive['L'] if width==1300 else None
        result={'tracking':json.loads(str(archive['tracking'])),'product':json.loads(str(archive['qa']))}
    settings=dict(w=width,boundary=boundary,check=check,lambda_m=.0807481657 if metadata else .0807)
    m,checks=f.focus(y,s,delta,**settings)
    result.update(direct_OLS_max_error=max(checks) if checks else None,maps={},
                  options=dict(settings,flanks=mode if fixed is None else 'fixed',order=order,delta=delta,component=component))
    for k,x in m.items():
        if not (k in ('open','b0.3_p5','b0.3_p10') or full):continue
        out=f.metrics(x,full=full)
        out['side']=side(x,L,detail=full and k in ('open','b0.3_p10')) if L is not None else None
        result['maps'][k]=out
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**m)
    tmp.replace(dest.with_suffix('.npz'))
    j=dest.with_suffix('.tmp')
    j.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    j.replace(dest.with_suffix('.json'))
    print(dest.stem,[(k,r['A']['depth']['n_equal_or_above'],r['window']['n_equal_or_above'],
                      r['side']['rho'] if r['side'] else None)
                     for k,r in result['maps'].items() if k in ('open','b0.3_p5','b0.3_p10')],flush=True)
    return result

if __name__=='__main__':
    # Constant ranks have no order. These identities exercise both denominators.
    z=np.ones((2,len(f.Z)))
    x=z*f.Z
    flat=np.stack([z]*16)
    ordered=np.stack([x]*16)
    assert side(z,flat,True)['peak_scale'] is None and side(z,ordered)['rho'] is None
    assert side(x,flat)['rho'] is None
    assert np.isclose(side(x,ordered)['rho'],1) and np.isclose(side(-x,ordered)['rho'],-1)
    print('Rank undefined and reversal checks passed.')
