"""Location check for common windows at the two X50 separations.

Plan https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7662147369
The two inputs at a given start are filtered before their maxima are scored.
The extra joint run must fit within the translated target. Use one line only.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from paired_windows import endpoints, geometry, DEPTH, field, record
from common_window import span
from focus import support


def runs(g, f):
    # a clipped run can fall below ten even if both full fields contain longer runs.
    joint = ((g > 0) & (f > 0))
    c = np.zeros((len(joint) + 1, *joint.shape[1:]), np.int16)
    np.cumsum(joint, axis=0, dtype=np.int16, out=c[1:])
    return c[10:] - c[:-10] == 10


def line(a, case, s, common, paired):
    rg, g = endpoints(a, case, 'G', s, common['G'])
    rf, f = endpoints(a, case, 'F', s, common['F'])
    assert [x+y for x, y in zip(rg, rf)] == paired['rows']
    assert DEPTH[24] == 13.25
    run = runs(g, f)
    gv = np.ascontiguousarray(np.moveaxis(g, -1, 0))
    fv = np.ascontiguousarray(np.moveaxis(f, -1, 0))
    out = []
    for k in range(102):
        both = np.zeros(402, bool)
        peak = np.zeros_like(both)
        equal = np.zeros_like(both)
        for i, (x, y) in enumerate(zip(gv, fv)):
            j = field(x, k)
            if not j['passes']:
                continue
            h = field(y, k)
            if h['passes']:
                both[i] = True
                equal[i] = j['depth_m'] == h['depth_m']
                peak[i] = equal[i] and j['position'] == h['position']
        lo, hi = k + 27, k + 48
        active = run[lo:hi-9].any(axis=0)
        # The second calculation opens the clipped target from scratch, one column at a time.
        for col in (0, 24, 97):
            u = (g[lo:hi, col] > 0) & (f[lo:hi, col] > 0)
            assert np.array_equal(support(u, 10).any(axis=0), active[col])
        masks = dict(both=both, run_any=both & active.any(axis=0), run_13d25=both & active[24],
                     same_label=equal, same_peak=peak)
        counts = {name:int(z.sum()) for name,z in masks.items()}
        assert counts['run_13d25'] <= counts['run_any'] <= counts['both']
        assert counts['same_peak'] <= counts['same_label'] <= counts['both']
        out.append(dict(start=k, target=[lo, hi-1], **counts,
                        intervals={name:span(np.flatnonzero(z).tolist()) for name,z in masks.items()}))
    assert out[-1]['both'] == paired['passing_both']
    assert out[-1]['run_13d25'] == paired['ten_shared_points_13d25_both_pass']
    assert out[-1]['same_peak'] == paired['by_depth'][0]['same_point']
    return out


def report(comparisons, target):
    ans = {}
    for label in ('both','run_any','run_13d25','same_label','same_peak'):
        scores = {k:v[label] for k,v in comparisons.items()}
        high = max(scores.values())
        base = target[label]
        ans[label] = dict(target=base, alternatives=len(scores), higher=sum(x>base for x in scores.values()),
                          equal=sum(x==base for x in scores.values()), best=high,
                          best_boxes=[k for k,v in scores.items() if v==high])
    return ans


def main(a):
    s = geometry(a)
    cases = {}
    source = {}
    for suffix in ['real','controls']:
        fname = 'common_real' if suffix=='real' else 'common_controls_GF'
        first = a.fine / (fname+'.json')
        second = a.fine / ('paired_'+suffix+'.json')
        source[first.name] = record(first)
        source[second.name] = record(second)
        common = json.loads(first.read_text())['cases']
        paired = json.loads(second.read_text())
        assert paired['reference'] == source[first.name]
        for k,t in common.items():
            cases[k] = line(a,k,s,t,paired['cases'][k])
            print(k,max(q['both'] for q in cases[k]),max(q['run_13d25'] for q in cases[k]))
    assert set(cases) == {'raw','c1','c2','noise'}
    target = cases['raw'][-1]
    groups = dict(other=101,disjoint_target=81,disjoint_box=54)
    by_case = {k:{g:report({str(z['start']):z for z in r[:m]},target) for g,m in groups.items()} for k,r in cases.items()}
    # Include the last 21 placements of control lines in the strictest cross-line comparison.
    pool = {k+'/'+str(z['start']):z for k,r in cases.items() for z in r if k!='raw' or z['start']<=80}
    combined = report(pool,target)
    flag = all(combined[t]['target'] > combined[t]['best'] for t in ('both','run_13d25'))
    result = dict(script=record(Path(__file__)), source=source,
                  units='Starts are zero based and intervals are inclusive. A run always needs a joint pass. Label units do not establish depth.',
                  strong_location=flag, combined_disjoint_and_controls=combined, compared_to_raw_101=by_case, cases=cases)
    with a.out.open('x') as f:
        f.write(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print(record(a.out),flag)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ('iceye','coarse','fine','out'):
        p.add_argument('--'+opt,type=Path,required=True)
    main(p.parse_args())
