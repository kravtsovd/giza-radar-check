"""Score the original sealed outputs from sites.py, with no new parameter search.
Protocol and previous public trial: protocol.json and its previous.public_record.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import hashlib
import math
import json
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'blind'))
import evaluate as e
from evaluate import require, group_rows, load, digest, locked

DESIGN = '94e14cb3a86a4d8269e1a3865d8263590ec8ce2b7fdf15faa590bcea05f2faef'
METHOD = 'f2a20da6c7e3bc162fe638d9cdff9879893218f1a9806a24da74087e267d972a'
COMPARISON = 'ad8d6f3d2b4714ab0a63399cb0348cf18fcae5014fc15a7b864a1b7c3b294df2'
SITES = ('center', 'north', 'south')
TOL = 1.e-12


def code():
    require(locked(HERE, 'judge.sha256') == digest(Path(__file__)), 'Judge changed')
    require(locked(HERE, 'sites.sha256') == digest(HERE/'sites.py'), 'Forecast wrapper changed')
    require(locked(HERE, 'protocol.sha256') == DESIGN, 'Trial changed')
    require(digest(Path(e.__file__)) == COMPARISON, 'Original comparison code changed')
    fingerprint = hashlib.sha256()
    for part in (DESIGN, METHOD, digest(HERE / 'sites.py')):
        fingerprint.update(part.encode() + b'\x00')
    return fingerprint.hexdigest()


def equal_weights(groups):
    shares = np.zeros(len(groups))
    blocks = group_rows(groups)
    for b in blocks:
        shares[b] = 1. / (len(blocks) * len(b))
    require(abs(shares.sum()-1.) < TOL, 'Invalid weights')
    return shares


def strata(groups, areas):
    clusters = defaultdict(list)
    for ids in group_rows(groups):
        require(len(set(areas[ids])) == 1, 'Survey area must be fixed within a building')
        clusters[str(areas[ids[0]]), len(ids)].append(ids)
    return dict(sorted(clusters.items()))


def permutations(groups, areas, m=19999):
    # whole building records may only move within the same area and size.
    blocks = strata(groups, areas)
    rng = np.random.default_rng(121226)
    indexes = np.empty((m, len(groups)), dtype=int)
    for i in range(m):
        for units in blocks.values():
            origin = rng.permutation(len(units))
            for item, j in zip(units, origin):
                indexes[i, item] = rng.permutation(units[j])
    require(np.all(np.sort(indexes, axis=1) == np.arange(len(groups))), 'Lost or duplicated a label')
    require(np.all(areas[indexes] == areas), 'Survey stratum mismatch')
    for g in group_rows(groups):
        require(np.all(groups[indexes[:, g]] == groups[indexes[:, g[0], None]]), 'Split a building')
    return indexes


def reference(x, y, groups, areas):
    weights = equal_weights(groups)
    index = permutations(groups, areas)
    simulated = (abs(y[index]-x)*weights).sum(1)
    observed = float(np.sum(abs(y-x)*weights))
    n = int((simulated < observed-TOL).sum())
    t = int((abs(simulated-observed) <= TOL).sum())
    blocks = strata(groups, areas)
    return dict(draws=len(index), better=n, tied=t, fraction=(1+n+t)/(1+len(index)),
                observed_m=observed, mean_m=float(simulated.mean()),
                quantiles_m=np.percentile(simulated, [2.5, 50, 97.5]).tolist(),
                possible_permutations=math.prod(math.factorial(len(b))*math.factorial(s)**len(b)
                                                for (_,s),b in blocks.items()),
                strata=[dict(area=a, shafts_per_building=s, buildings=len(b)) for (a,s),b in blocks.items()],
                note='Counts reassignments of indexed labels, including ties. Exchangeability is unproven.')


def rule(n, buildings, center, shifted_mae, baseline, ranking, controls, complete):
    quality = dict(complete=bool(complete), controls=bool(controls*5 >= n*4),
                   at_least_twenty=n >= 20, ten_buildings=buildings >= 10)
    checks = dict(restricted_rank=ranking['fraction'] < .05,
                  positive_order=center['spearman'] is not None and center['spearman'] > 0.,
                  beats_shifts=bool(center['group_balanced_mae_m'] < shifted_mae - TOL))
    scale = dict(half_within_3m=center['hits']['3']*2 >= n,
                 beats_median_by_twenty_percent=bool(baseline > 0. and center['mae_m'] <= .8 * baseline + TOL))
    if not quality['complete'] or not quality['controls']:
        result = absolute = 'inconclusive'
    elif not all(quality.values()):
        result = absolute = 'exploratory'
    else:
        result = 'replicated' if all(checks.values()) else 'failed'
        absolute = 'passed' if all(checks.values()) and all(scale.values()) else 'failed'
    return dict(association=result, useful_metres=absolute, quality=quality, association_checks=checks,
                additional_scale_checks=scale)


def compare(rows, forecast, key):
    ids = [r['id'] for r in rows]
    require(ids == sorted(set(ids)) == sorted(key['answers']), 'Answer list mismatch')
    n = len(rows)
    g = np.array([r['building_group'] for r in rows])
    require(len(set(g)) >= 2, 'No independent median comparator')
    records = [key['answers'][k] for k in ids]
    require([r['structure_group'] for r in records] == g.tolist(), 'Building mismatch')
    require(all(type(r['survey_area']) is str and r['survey_area'].strip() for r in records), 'Missing area')
    area = np.array([r['survey_area'].strip() for r in records])
    require(len(set(s.casefold() for s in area)) == len(set(area)), 'Area capitalization mismatch')
    y = np.array([float(r['depth_m']) for r in records])
    require(np.isfinite(y).all() and y.min() > 0., 'Unusable reference depth')
    reference_rows = [dict(id=k, depth_m=float(v)) for k,v in zip(ids,y)]
    locations = forecast['records']
    require(set(locations) == set(SITES), 'Geographic controls missing')
    models = {}
    open_depth = {}
    for site in SITES:
        recs = locations[site]
        require([r['id'] for r in recs] == ids, 'Incomplete geographic list')
        require(all('open' in r['predicted_m'] for r in recs), 'Missing open forecast')
        for i, r in enumerate(recs):
            v = r['predicted_m']['open']
            require(v is None or (.25 <= v <= 50 and int(v*4) == v*4), 'Depth off grid')
            require(r['injected_m'] == (5.25,12.25,19.25,28.25)[i % 4], 'Changed injection')
        raw = [r['predicted_m']['open'] for r in recs]
        report, values, valid = e.numbers(raw, y, g)
        models[site] = report
        open_depth[site] = values
    standard = e.compare(rows, dict(records=locations['center'], dates=forecast['dates']), reference_rows)
    center = standard['models']['open']
    require(all(center[k] == v for k,v in models['center'].items()), 'Loss inconsistency')
    x = open_depth['center']
    ranked = reference(x, y, g, area)
    require(abs(center['group_balanced_mae_m'] - ranked['observed_m']) < TOL, 'Unbalanced metric')
    shifted = .5*(abs(open_depth['north']-y) + abs(open_depth['south']-y))
    shift_cost = float(np.sum(shifted*equal_weights(g)))
    require(abs(shift_cost - .5*(models['north']['group_balanced_mae_m']+
                                  models['south']['group_balanced_mae_m'])) < TOL, 'Shift control imbalance')
    verdict = rule(n, len(set(g)), center, shift_cost, standard['baseline']['mae_m'], ranked,
                   standard['positive_control']['hits']['3'], list(e.DATES) == forecast['dates'])
    fit = {}
    source = [r['predicted_m']['open'] for r in locations['center']]
    for tag, a, b in (('median_1', 0., 8.165), ('linear_1', .07978723404255321, 6.89063829787234),
                      ('scale_1', .2982456140350877, 0.)):
        guess = [a*v+b if v is not None else (b if a==0. else None) for v in source]
        f = e.numbers(guess, y, g)[0]
        for k in ('at_grid_end', 'fitted_offset_diagnostic'):
            f.pop(k)
        fit[tag] = dict(slope=a, intercept=b, **f)

    def sensitivity(keep):
        v = equal_weights(g[keep])
        return dict(shafts=int(keep.sum()), buildings=len(set(g[keep])), spearman=e.rho(x[keep],y[keep]),
                    mae_m=float(abs(x-y)[keep].mean()), shifted_gain_m=float(np.sum(v*(shifted-abs(x-y))[keep])),
                    balanced_mae_m=float(np.sum(v*abs(x-y)[keep])))
    per_area = {str(k):sensitivity(area==k) for k in sorted(set(area))}
    minus = {str(k):sensitivity(g!=k) for k in sorted(set(g))}
    points = []
    for i,k in enumerate(ids):
        points.append(dict(id=k, group=str(g[i]), area=str(area[i]), measured_m=float(y[i]),
                           estimates_m={s:locations[s][i]['predicted_m']['open'] for s in SITES},
                           evaluated_loss_m=float(abs(x[i]-y[i])), mean_shifted_error_m=float(shifted[i]),
                           median_other_m=standard['records'][i]['baseline_m']))
    return dict(decision=verdict, n=n, buildings=len(set(g)), areas=per_area,
                out_of_grid=standard['n_outside_grid'], center=center,
                north=models['north'], south=models['south'], shifted_mean_balanced_mae_m=shift_cost,
                restricted=ranked, baseline=standard['baseline'], software_check=standard['positive_control'],
                trial_one_transform=fit, other_variants=standard['models'], drop_one_building=minus, rows=points)


def receipt(folder, targets):
    labels = {f:h for h,f in (line.split() for line in (HERE/'field.sha256').read_text().splitlines())}
    require(set(labels) == {'key.json','targets.json'} and labels['targets.json']==digest(targets),'Changed roster')
    h = locked(folder,'forecast.sha256')
    data = load(folder/'forecast.json')
    require(h == digest(folder/'forecast.json') and data['protocol'] == DESIGN and data['code'] == code(),
            'Unsigned method or result')
    require(data['field'] == labels and data['implementation'] == METHOD and data['model'] == 'open', 'Method mismatch')
    rows = sorted(load(targets)['targets'], key=lambda r:r['id'])
    require(len({(r['lat'], r['lon']) for r in rows}) == len(rows), 'Duplicate coordinates')
    require(data['dates']==list(e.DATES), 'One or more products unavailable')
    for date in e.DATES:
        path = folder / date / 'audit.json'
        q = load(path)
        require(data['measurement_audits'][date] == digest(path) and q['files_verified'], 'Source mismatch')
        require(q['grid_checks']>0 and q['grid_disagreements']==0, 'Tracker cross-check')
        require(q['n'] == len(rows) and q['measurements'] == len(rows)*105, 'Incomplete sampling')
    return h, rows, data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--targets', type=Path, required=True)
    p.add_argument('--key', type=Path, required=True)
    p.add_argument('--forecast-sha256', required=True, help='Read back the published prediction checksum')
    a=p.parse_args()
    h, rows, data = receipt(a.work,a.targets)
    require(a.forecast_sha256==h, 'Forecast does not match the public timestamp')
    require(data['field']['key.json']==digest(a.key), 'Changed answer file')
    answers = load(a.key)
    require(answers['target_file_sha256']==digest(a.targets), 'Changed coordinates')
    scored=compare(rows,data,answers)
    result=dict(protocol=DESIGN, method=data['code'], judge=digest(Path(__file__)), forecast=h,
                field=data['field'], **scored)
    dest=a.work/'score.json'
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    require(not dest.exists() or dest.read_text()==text,'Never replace the original result')
    if not dest.exists():
        with dest.open('x') as f:
            f.write(text)
    print('SCORE',digest(dest),scored['decision'])


if __name__=='__main__':
    main()
