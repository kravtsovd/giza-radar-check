"""Upper accuracy and lower rank bounds from simultaneous field-depth intervals.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688952280. Printed correction from Junker X, Figure 50, p. 140.
The only extra code is exact_rank.py from the independent rank check.
"""
import json, math, argparse
from pathlib import Path
from collections import defaultdict
from statistics import median, mean
from fractions import Fraction
import exact_rank as e

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688952280"
SOURCE = "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/junker_giza_10.pdf#page=148"
D = [0, 0.10, 0.25, 0.50, 1, 2, 3, 5]


def evaluate(groups, predictions, truth, allowance):
    x = predictions["center"]
    b = {i: k for k, g in groups.items() for i in g}
    lo = {i: max(Fraction(0), a - allowance[i]) for i, a in truth.items()}
    hi = {i: a + allowance[i] for i, a in truth.items()}
    # the nearest admissible reading is best against every equal-weight rival simultaneously. Never change groups or the order of the survey.
    y = {i: min(max(x[i], lo[i]), hi[i]) for i in truth}
    assert all(abs(y[i] - truth[i]) == abs(x[i] - truth[i]) - abs(x[i] - y[i]) for i in truth)
    for i in truth:
        for j in x:
            if len(groups[b[i]]) != len(groups[b[j]]):
                continue

            def diff(v):
                return abs(x[j] - v) - abs(x[i] - v)

            assert all(diff(y[i]) >= diff(v) for v in (lo[i], hi[i], truth[i]))
    loss = {s: {i: abs(y[i] - p[i]) for i in truth} for s, p in predictions.items()}
    mae = {s: e.building_mean(groups, L) for s, L in loss.items()}
    mae["shifted"] = mean([mae["north"], mae["south"]])
    ticks = math.lcm(*(v.denominator for v in y.values()), *(v.denominator for v in x.values()))
    ticks *= math.lcm(*(len(g) for g in groups.values()))
    score = mae["center"] * ticks * len(groups)
    assert score.denominator == 1 and Fraction(1, ticks * len(groups)) > Fraction("1e-12")
    pools = defaultdict(list)
    for group, pts in groups.items():
        pools[(group[0], len(pts))].append(pts)
    counts = []
    for (s, n), bag in sorted(pools.items()):
        h = e.stratum_hist(bag, x, y, ticks)
        if len(bag) < 6:
            assert h == e.brute_stratum(bag, x, y, ticks)
        elif n == 1:
            assert h == e.half_join_singletons(bag, x, y, ticks)
        counts.append(h)
    better, tied = e.combine(counts, score.numerator)
    total = math.prod(sum(h.values()) for h in counts)
    assert total == 83607552000 and tied > 0
    other = {}
    for i in truth:
        others = [j for j in truth if b[j] != b[i]]
        p, q = median(lo[j] for j in others), median(hi[j] for j in others)
        other[i] = max(hi[i] - p, q - lo[i])
        assert abs(y[i] - median(y[j] for j in others)) <= other[i]
    center = mean(loss["center"].values())
    hits = sum(v <= 3 for v in loss["center"].values())
    return dict(
        greatest_within_3m=hits,
        least_mae_m=float(center),
        median_other_mae_upper_m=float(mean(other.values())),
        weighted_at_nearest_m={s: float(t) for s, t in mae.items()},
        exact_best_fraction=(better + tied) / total,
        better=better,
        tied=tied,
        all=total,
        hit_requirement_impossible=hits * 2 < len(truth),
        median_requirement_impossible=center > Fraction(4, 5) * mean(other.values()),
        restricted_rank_impossible=(better + tied) * 20 >= total,
    )


def trial(forecast, key, original):
    f, stamp = e.load(forecast)
    field, h = e.load(key)
    assert (
        f["register"]["key.json"] == h
        and f["register"]["targets.json"] == field["target_file_sha256"]
    )
    assert len(f["ordered_targets"]) == 23 and set(original["answers"]) == set(field["answers"])
    labels = {"J" + i: v for i, v in original["answers"].items()}
    groups = defaultdict(list)
    for row in f["ordered_targets"]:
        i = row["id"]
        r = labels[i]
        assert (
            r["structure_group"]
            == field["answers"][i[1:]]["structure_group"]
            == row["building_group"][1:]
        )
        assert r["depth_m"] == field["answers"][i[1:]]["depth_m"]
        groups[row["building_group"]].append(i)
    assert len(groups) == 16
    truth = {i: e.fraction(r["depth_m"]) for i, r in labels.items()}
    allowance = {i: e.fraction(r["field_report"]["allowance_m"]) for i, r in labels.items()}
    x = {
        s: {r["id"]: e.fraction(r["predicted_m"]["open"]) for r in f["records"][s]} for s in e.ROLES
    }
    assert all(set(v) == set(truth) and None not in v.values() for v in x.values())
    (one,) = [i for i, r in labels.items() if r["object"] == "S171"]
    assert truth[one] == Fraction("3.60") and allowance[one] == Fraction("0.25")
    changed = {**truth, one: Fraction("3.50")}

    def at(z):
        out = evaluate(groups, x, z, dict.fromkeys(truth, Fraction(0)))
        out["spearman"] = e.spearman([x["center"][i] for i in labels], [z[i] for i in labels])
        out["distribution"] = e.check_distributions(f["distributions"], f["grid_m"], z, groups)
        return out

    return dict(
        forecast_sha256=stamp,
        field_sha256=h,
        registered=at(truth),
        s171_only=at(changed),
        within_allowance=evaluate(groups, x, truth, allowance),
        uniform=[
            dict(radius_m=d, **evaluate(groups, x, truth, dict.fromkeys(truth, e.fraction(d))))
            for d in D
        ],
    )


def run(a):
    original = e.load(a.field)[0]
    out = dict(
        plan=PLAN,
        amendment=SOURCE,
        original=trial(a.first, a.field, original),
        scope="At zero radius and S171 alone the bounds equal the observed values. The median error is bounded from above. Allowances are interpretation budgets, not confidence limits. With multiple labels free, the nearest values give exact optima for three scores, not for the full decision.",
    )
    if a.second:
        out["wall"] = trial(a.second, a.reference, original)
        x, y = [e.load(q)[0] for q in (a.first, a.second)]
        pairs = []
        for r, t in zip(x["records"]["center"], y["records"]["center"], strict=True):
            assert r["id"] == t["id"]
            u, v = r["predicted_m"]["open"], t["predicted_m"]["open"]
            pairs.append(dict(id=r["id"], initial_m=u, wall_m=v, change_m=v - u))
        out["changes"] = dict(
            median_absolute_change_m=median(abs(r["change_m"]) for r in pairs),
            greater_than_3m=sum(abs(r["change_m"]) > 3 for r in pairs),
            pairs=pairs,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("field", "first", "reference", "second", "output"):
        p.add_argument("--" + name, type=Path, required=name not in ("reference", "second"))
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a), allow_nan=False, indent=2) + "\n")
