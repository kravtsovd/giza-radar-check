#!/usr/bin/env python3
"""Independently score the southern field test with exact finite assignment counts."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate, combinations, permutations
import json
import math
from pathlib import Path
from statistics import mean, median

ROLES = ('center', 'north', 'south')
PENALTY = Fraction(25)


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def mean_abs(x, y):
    return abs(x-y) if x is not None else PENALTY


def fraction(x):
    return Fraction(str(x)) if x is not None else None


def stratum_hist(ordered_ids, forecast, answers, ticks):
    """A mask records the source building vectors already assigned."""
    n = len(ordered_ids)
    size = len(ordered_ids[0])
    within = [list(permutations(answers[i] for i in group)) for group in ordered_ids]
    costs = [[Counter() for _ in range(n)] for _ in range(n)]
    for receiver, group in enumerate(ordered_ids):
        assert len(group) == size
        for source, candidates in enumerate(within):
            for perm in candidates:
                unit_cost = sum(mean_abs(forecast[i], y) for i, y in zip(group, perm))*ticks/size
                assert unit_cost.denominator == 1
                costs[receiver][source][unit_cost.numerator] += 1
    state = {0: Counter({0: 1})}
    for r in range(n):
        step = defaultdict(Counter)
        for mask, hist in state.items():
            for source, price in enumerate(costs[r]):
                bit = 1 << source
                if mask & bit:
                    continue
                dst = step[mask | bit]
                for extra, multiplicity in price.items():
                    for previous, count in hist.items():
                        dst[previous+extra] += count*multiplicity
        state = step
    hist = state[(1 << n)-1]
    assert sum(hist.values()) == math.factorial(n)*math.factorial(size)**n
    return hist


def brute_stratum(groups, forecast, answers, ticks):
    # A direct check on the small strata. Count duplicate value assignments as draws.
    from itertools import product

    observed = Counter()
    for sources in permutations(groups):
        components = []
        for receiver, source in zip(groups, sources):
            components.append([sum(mean_abs(forecast[i], y) for i, y in zip(receiver, row))
                               for row in permutations(answers[j] for j in source)])
        for costs in product(*components):
            value = sum(costs)*ticks/len(groups[0])
            assert value.denominator == 1
            observed[value.numerator] += 1
    return observed


def half_join_singletons(groups, forecast, answers, ticks):
    """Independent check by joining two five-building partial assignments."""
    building = [g[0] for g in groups]
    n = len(building)
    costs = [[mean_abs(forecast[i], answers[j])*ticks for j in building] for i in building]
    assert all(c.denominator == 1 for row in costs for c in row)
    costs = [[int(c) for c in row] for row in costs]
    result = Counter()
    for left in combinations(range(n), n//2):
        right = set(range(n)) - set(left)
        a = Counter(sum(costs[i][j] for i,j in enumerate(seq)) for seq in permutations(left))
        b = Counter(sum(costs[i][j] for i,j in enumerate(seq, n//2)) for seq in permutations(right))
        for x, m in a.items():
            for y, k in b.items():
                result[x+y] += m*k
    return result


def combine(hists, observed):
    """Count tails by joining sparse cost histograms at the observed threshold."""
    ranked = sorted(hists, key=len)
    right = Counter({0: 1})
    for histogram in ranked[:-1]:
        combined = Counter()
        for a, n in right.items():
            for b, m in histogram.items():
                combined[a+b] += n*m
        right = combined
    scores = sorted(right)
    prefix = [0, *accumulate(right[x] for x in scores)]
    less, equal = 0, 0
    for cost, weight in ranked[-1].items():
        cut = observed - cost
        lo, hi = bisect_left(scores, cut), bisect_right(scores, cut)
        less += weight*prefix[lo]
        equal += weight*(prefix[hi]-prefix[lo])
    return less, equal


def average_rank(values):
    if None in values:
        raise ValueError('Rank convention for missing shaft forecasts requires review.')
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0]*len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + 1 + j)/2
        i = j
    return ranks


def spearman(x, y):
    a, b = average_rank(x), average_rank(y)
    a0, b0 = mean(a), mean(b)
    aa, bb = [u-a0 for u in a], [v-b0 for v in b]
    return sum(u*v for u, v in zip(aa, bb))/math.sqrt(sum(u*u for u in aa)*sum(v*v for v in bb))


def crps(grid, p, y):
    """Subtract one triangular half of the independent pair expectation."""
    mass, first_moment, spread = 0., 0., 0.
    for x, w in zip(grid, p):
        spread += w*(x*mass-first_moment)
        mass += w
        first_moment += w*x
    return math.fsum(w*abs(x-y) for x, w in zip(grid, p))-spread


def crps_cdf(grid, p, y):
    """Cross-check via the integral of the squared empirical CDF error."""
    xs = sorted(set(grid) | {y})
    weights = dict(zip(grid, p))
    prefix = 0.
    integral = 0.
    for a, b in zip(xs, xs[1:]):
        prefix += weights.get(a, 0.)
        integral += (b-a)*(prefix-(a >= y))**2
    return integral


def building_mean(groups, cost):
    return mean(mean(cost[i] for i in shafts) for shafts in groups.values())


def discrete_median(grid, p):
    return next(x for x, mass in zip(grid, accumulate(p)) if mass >= .5)


def check_distributions(records, grid, truth, groups):
    keys = ('prior', *ROLES)
    loss = {k: {} for k in keys}
    errors = {k: {} for k in keys}
    references = {k: {} for k in keys}
    track = dict(mass_difference=0., crps_formula_difference=0.)
    initial = records[0]['models']['prior']['mass']
    for row in records:
        rid = row['id']
        a = row['models']
        assert a['prior']['mass'] == initial
        for k in keys:
            p = a[k]['mass']
            assert len(p) == len(grid) and min(p) >= 0 and abs(math.fsum(p)-1) < 1e-12
            if k != 'prior':
                raw = row['open_curves']
                other = [name for name in ROLES if name != k]
                test = [w*(.10+c)/(.10+(n+s)/2) for w,c,n,s in
                        zip(initial,raw[k],raw[other[0]],raw[other[1]])]
                norm = math.fsum(test)
                err = max(abs(v/norm - z) for v, z in zip(test, p))
                track['mass_difference'] = max(track['mass_difference'], err)
            y = float(truth[rid])
            loss[k][rid] = crps(grid, p, y)
            err = abs(loss[k][rid] - crps_cdf(grid, p, y))
            track['crps_formula_difference'] = max(track['crps_formula_difference'], err)
            m = discrete_median(grid, p)
            assert m == a[k]['median_m']
            errors[k][rid] = abs(m-y)
            references[k][rid] = m
    assert max(track.values()) < 1e-12
    crps_average = {k: building_mean(groups, loss[k]) for k in keys}
    med_abs = {k: building_mean(groups, errors[k]) for k in keys}
    crps_average['shifted_average'] = mean(crps_average[k] for k in ('north','south'))
    med_abs['shifted_average'] = mean(med_abs[k] for k in ('north','south'))
    return dict(crps_m=crps_average, median_mae_m=med_abs,
                prior_median_m=next(iter(references['prior'].values())),
                difference_to_prior_m=crps_average['center']-crps_average['prior'],
                difference_to_shift_m=crps_average['center']-crps_average['shifted_average'],
                passes=crps_average['center'] < min(crps_average['prior'], crps_average['shifted_average']),
                maximum_check_error=track)


def run(plan_path, key_path, forecast_path):
    plan, plan_hash = load(plan_path)
    key, key_hash = load(key_path)
    pred, pred_hash = load(forecast_path)
    assert pred['register']['targets.json'] == key['target_file_sha256']
    assert pred['register']['key.json'] == key_hash
    assert pred['code']['plan'] == plan_hash
    ordered = [r['id'] for r in pred['ordered_targets']]
    # The preregistered series prefix is added to keys by the blind forecast.
    key_rows = {'J'+i:r for i,r in key['answers'].items()}
    ids = sorted(key_rows)
    assert len(ordered) == len(set(ordered)) and sorted(ordered) == ids
    groups, key_groups = defaultdict(list), defaultdict(list)
    for r in pred['ordered_targets']:
        groups[r['building_group']].append(r['id'])
    for rid, row in key_rows.items():
        assert 'J'+row['id'] == rid
        key_groups['J'+row['structure_group']].append(rid)
    assert {k: sorted(v) for k, v in groups.items()} == {k: sorted(v) for k, v in key_groups.items()}
    assert {g[0] for g in groups} == {'J'}
    groups = {k: sorted(v) for k, v in sorted(groups.items())}
    truth = {k: fraction(v['depth_m']) for k, v in key_rows.items()}
    assert None not in truth.values()
    models = {}
    for role in ROLES:
        curves = pred['records'][role]
        assert [r['id'] for r in curves] == ordered
        models[role] = {r['id']: fraction(r['predicted_m']['open']) for r in curves}
    assert [r['id'] for r in pred['distributions']] == ordered
    assert pred['grid_m'] == [i/4 for i in range(1,201)]
    for row in pred['distributions']:
        for role in ROLES:
            curve = row['open_curves'][role]
            peak = max(curve)
            positions = [z for z, score in zip(pred['grid_m'],curve) if score == peak]
            estimate = positions[(len(positions)-1)//2] if peak > 0 else None
            assert models[role][row['id']] == fraction(estimate)
    costs = {k: {i: mean_abs(v[i],truth[i]) for i in ids} for k,v in models.items()}
    mae = {k: building_mean(groups, v) for k,v in costs.items()}
    mae['shifted_average'] = mean(mae[k] for k in ('north','south'))
    strata = defaultdict(list)
    for group, shafts in groups.items():
        strata[(group[0],len(shafts))].append(shafts)
    ticks = math.lcm(*(v.denominator for v in truth.values()),
                     *(v.denominator for v in models['center'].values() if v is not None))
    ticks *= math.lcm(*(len(v) for v in groups.values()))
    assert Fraction(1, ticks*len(groups)) > Fraction('1e-12')
    observed = mae['center']*ticks*len(groups)
    assert observed.denominator == 1
    hists, strata_description = [], []
    for (area, size), block in sorted(strata.items()):
        hist = stratum_hist(block, models['center'], truth, ticks)
        if len(block) < 6:
            assert hist == brute_stratum(block, models['center'], truth, ticks)
        elif size == 1:
            assert hist == half_join_singletons(block, models['center'], truth, ticks)
        hists.append(hist)
        strata_description.append(dict(pool=area, shafts_per_building=size, buildings=len(block),
                                       assignments=sum(hist.values()), distinct_costs=len(hist)))
    less,equal = combine(hists, observed.numerator)
    assignments = math.prod(sum(hist.values()) for hist in hists)
    assert 0 < equal and less+equal <= assignments

    centers = pred['records']['center']
    targets = [fraction(r['injected_m']) for r in centers]
    assert targets == [Fraction(x) for x in ([5.25,12.25,19.25,28.25]*len(ids))[:len(ids)]]
    rotating = [fraction(r['predicted_m']['injected']) for r in centers]
    open_injected = list(map(fraction, pred['open_control']['peak_m']))
    assert len(targets) == len(rotating) == len(open_injected)
    rotating_count = sum(mean_abs(a,b) <= 3 for a,b in zip(rotating,targets))
    open_number = sum(mean_abs(a,b) <= 3 for a,b in zip(open_injected,targets))
    assert set(pred['dates']) == set(pred['measurement_audits']) == set(pred['profile_files'])
    assert len(pred['dates']) == 3
    complete = all(None not in m.values() for m in models.values())
    quality = (complete and len(ids) >= 20 and len(groups) >= 10 and
               min(rotating_count,open_number)*5 >= 4*len(ids))
    corr = spearman([models['center'][i] for i in ids],[truth[i] for i in ids])
    exact = Fraction(less+equal,assignments)
    association = (quality and exact < Fraction('.05') and corr > 0 and mae['center'] < mae['shifted_average'])
    within = sum(costs['center'][i] <= 3 for i in ids)
    unweighted = mean(costs['center'].values())
    benchmark = mean(abs(truth[i]-median(
        truth[j] for j in ids if j not in shafts))
        for shafts in groups.values() for i in shafts)
    return dict(
        inputs=dict(plan_sha256=plan_hash, forecast_sha256=pred_hash,
                    key_sha256=key_hash, targets_sha256=key['target_file_sha256']),
        replication_plan=pred['public_plan'],
        plan_frozen=plan['as_of_utc'],
        coverage=dict(shafts=len(ids), buildings=len(groups), scenes=len(pred['dates']),
                      regions=len({area for area, _ in strata}), strata=strata_description,
                      depth_limits_m=[float(min(truth.values())),float(max(truth.values()))],
                      out_of_grid=sum(not pred['grid_m'][0] <= y <= pred['grid_m'][-1] for y in truth.values()),
                      observed_two_shift_forecasts_available=complete,
                      rotating_recovery_within_3m=rotating_count,
                      open_recovery_within_3m=open_number, scoreable_quality_pass=quality),
        association=dict(
            building_weighted_mae_m={k:float(v) for k,v in mae.items()},
            center_minus_avg_shift_m=float(mae['center']-mae['shifted_average']),
            rank=dict(tick_m=str(Fraction(1,ticks*len(groups))), observed_ticks=int(observed),
                      assignments=assignments, strictly_better=less, tied=equal,
                      equal_or_better=less+equal, strictly_worse=assignments-less-equal,
                      exact_lower_tail=float(exact), simplified_fraction=str(exact)),
            spearman=corr, association_pass_when_exact_replaces_mc=association,
        ),
        scale=dict(center_unweighted_mae_m=float(unweighted),
                   lobo_median_unweighted_mae_m=float(benchmark),
                   lobo_relative_mae_reduction_pct=float(100*(1-unweighted/benchmark)),
                   within_3m=within,
                   passes=association and within*2 >= len(ids) and unweighted <= benchmark*Fraction('.8')),
        distribution=check_distributions(pred['distributions'],pred['grid_m'],truth,groups),
    )


def compare_official(own, path):
    saved, report_hash = load(path)
    assert saved['forecast_sha256'] == own['inputs']['forecast_sha256']
    assert saved['receipt']['key.json'] == own['inputs']['key_sha256']
    assert saved['receipt']['targets.json'] == own['inputs']['targets_sha256']
    field = saved['field']
    a, b, c = (own[k] for k in ('association', 'scale', 'distribution'))
    comparisons = [
        (a['spearman'], field['center']['spearman']),
        (b['center_unweighted_mae_m'], field['center']['mae_m']),
        (b['lobo_median_unweighted_mae_m'], field['baseline']['mae_m']),
        (a['building_weighted_mae_m']['shifted_average'], field['shifted_mean_balanced_mae_m']),
        *((a['building_weighted_mae_m'][k], field[k]['group_balanced_mae_m']) for k in ROLES),
    ]
    for ours, official in zip(('prior', *ROLES, 'shifted_average'), ('prior', *ROLES, 'shifted')):
        x = field['curves']['scores'][official]
        comparisons.extend([(c['crps_m'][ours], x['crps_m']), (c['median_mae_m'][ours],x['median_ae_m'])])
    maximum = max(abs(x-y) for x,y in comparisons)
    assert maximum < 1e-12
    assert b['within_3m'] == field['center']['hits']['3']
    assert own['coverage']['rotating_recovery_within_3m'] == field['software_check']['hits']['3']
    assert own['coverage']['open_recovery_within_3m'] == saved['additional_control']['hits']['3']
    assert own['coverage']['out_of_grid'] == field['out_of_grid']
    assert c['passes'] == field['curves']['beats_both']
    from_score = field['restricted']
    assert a['rank']['assignments'] == from_score['possible_permutations']
    assert from_score['fraction'] == (1+from_score['better']+from_score['tied'])/(1+from_score['draws'])
    p = a['rank']['exact_lower_tail']
    se = math.sqrt(p*(1-p)/from_score['draws'])
    return dict(score_sha256=report_hash, compared_aggregate_values=len(comparisons),
                max_aggregate_difference=maximum, draws=from_score['draws'],
                monte_carlo_add_one=from_score['fraction'],
                fraction_minus_exact=from_score['fraction']-p,
                monte_carlo_standard_error=se,
                recorded_association=field['decision']['association'],
                recorded_scale=field['decision']['useful_metres'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('plan', 'key', 'forecast'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--official', type=Path)
    args = parser.parse_args()
    result = run(args.plan, args.key, args.forecast)
    if args.official is not None:
        result['score_comparison'] = compare_official(result,args.official)
    print(json.dumps(result, indent=2, allow_nan=False))
