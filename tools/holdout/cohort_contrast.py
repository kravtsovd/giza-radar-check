#!/usr/bin/env python3
"""Replay the frozen shaft forecasts and perform a conditional full-profile test."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import rankdata

DESIGN_DIGEST = "78600427ba8696e4bbe0dfdb1a561346c5c33312497ae715a5d251c8c617783a"
SITES = ("center", "north", "south")
DATES = ("20240916", "20241004", "20250602")
GRID = .25*np.arange(1, 201)
COHORTS = {"validation": ("validation/original", 80), "holdout": ("holdout/main", 55),
           "supplement": ("holdout/supplement", 28)}
TOL = 1e-12


def read(path):
    with path.open("rb") as file:
        return json.load(file)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verified(folder, seal_name, expected_file):
    digest, filename = (folder / seal_name).read_text().split()
    assert filename == expected_file
    assert sha(folder / filename) == digest
    return digest


def key_read(alias, path, expected):
    assert sha(path) == expected, alias
    data = read(path)["answers"]
    return data, {"source_alias": alias, "sha256": expected, "rows": len(data)}


def key_data(cohort, forecast, args):
    if cohort == "validation":
        requests = [("", "validation key", args.validation_key, forecast["field"]["key.json"])]
    elif cohort == "holdout":
        requests = [(prefix, alias, path, forecast["register"][prefix]["key.json"])
                    for prefix, alias, path in (("A", "field A key", args.fisher_key),
                                                ("B", "field B key", args.central_key))]
    else:
        requests = [("S", "supplement key", args.supplement_key,
                     forecast["register"]["supplement_key.json"])]
    key, receipts = {}, []
    for prefix, alias, path, expected in requests:
        current, receipt = key_read(alias, path, expected)
        receipts.append(receipt)
        key.update({prefix + name: row for name, row in current.items()})
    return key, receipts


def coordinates(row, ordered):
    if ordered is not None:
        return (float(ordered["lat"]), float(ordered["lon"]))
    xy = row["mouth_wgs84"]
    return (float(xy["lat"]), float(xy["lon"]))


def normalize(a):
    maxval = np.max(a, axis=-1, keepdims=True)
    return np.divide(a, maxval, where=maxval > 0., out=np.zeros_like(a))


def peak(row):
    if row.max() <= 0:
        return None
    at = np.flatnonzero(row == row.max())
    return float(GRID[at[(len(at)-1)//2]])


def profile_cube(folder, n):
    cases = ("open", "injected", "primary")
    out = np.empty((len(cases), len(DATES), len(SITES), n, len(GRID)))
    receipts = []
    for day, d in enumerate(DATES):
        name = d + "_profiles.npz"
        digest = verified(folder, d + "_profiles.sha256", name)
        with np.load(folder / name, allow_pickle=False) as data:
            assert "signature" in data
            for j, site in enumerate(SITES):
                for k, case in enumerate(cases):
                    x = data[site + "_" + case]
                    assert x.shape == (n, len(GRID))
                    assert np.isfinite(x).all() and (x >= 0).all()
                    out[k, day, j] = x
            receipts.append({"file": name, "sha256": digest, "rows": n,
                             "npz_fields": len(data.files)})
    return out, receipts


def allclose(a, b):
    np.testing.assert_allclose(a, b, atol=1.e-10, rtol=0.)


def group_indexes(groups):
    return [np.flatnonzero(groups == value) for value in sorted(set(groups))]


def point_summary(peaks, truth, groups):
    pred = np.array([25. if v is None else float(v) for v in peaks])
    valid = np.array([v is not None for v in peaks])
    errors = abs(pred-truth)
    rk = np.stack([rankdata(pred), rankdata(truth)])
    corr = float(np.corrcoef(rk)[0, 1]) if np.all(np.ptp(rk, axis=1) > 0) else None
    return {"mae_m": float(errors.mean()), "forecasts": int(valid.sum()),
            "group_balanced_mae_m": float(np.mean([errors[ix].mean() for ix in group_indexes(groups)])),
            "within_3m": int(np.count_nonzero(valid & (errors <= 3.))), "spearman": corr}


def check_published_point(measured, published):
    assert measured["within_3m"] == published["hits"]["3"]
    assert measured["forecasts"] == published["forecasts"]
    for k in ("mae_m", "group_balanced_mae_m", "spearman"):
        if measured[k] is None:
            assert published[k] is None
        else:
            allclose(measured[k], published[k])


def check_forecast(cube, forecast, score, rows):
    ids = [r["id"] for r in rows]
    peak_curves = np.median(normalize(cube), axis=1)
    truth = np.array([float(r["measured_m"]) for r in rows])
    groups = np.array([r["group"] for r in rows])
    injection = [5.25, 12.25, 19.25, 28.25]
    injected = np.array([injection[i % len(injection)] for i in range(len(rows))])
    reported = score.get("combined", score)
    result = {}
    for j, site in enumerate(SITES):
        records = forecast["records"][site]
        assert [r["id"] for r in records] == ids
        for k, case in enumerate(("open", "injected", "primary")):
            measured = [peak(row) for row in peak_curves[k, j]]
            assert measured == [r["predicted_m"][case] for r in records], (site, case)
            if case == "open":
                assert measured == [r["estimates_m"][site] for r in rows], site
                result[site + "_open"] = point_summary(measured, truth, groups)
                check_published_point(result[site + "_open"], reported[site])
            if case == "injected":
                assert injected.tolist() == [float(r["injected_m"]) for r in records]
                result[site + "_injected_gated"] = point_summary(measured, injected, groups)
                if site == "center":
                    check_published_point(result[site + "_injected_gated"], reported["software_check"])
    allclose(reported["shifted_mean_balanced_mae_m"],
             .5*(result["north_open"]["group_balanced_mae_m"] + result["south_open"]["group_balanced_mae_m"]))
    assert int(np.count_nonzero((truth < GRID[0]) | (truth > GRID[-1]))) == reported["out_of_grid"]
    comparator = [float(np.median(truth[groups != g])) for g in groups]
    result["leave_building_out_median"] = point_summary(comparator, truth, groups)
    check_published_point(result["leave_building_out_median"], reported["baseline"])
    middle = result["center_open"]
    fraction = reported["restricted"]["fraction"]
    allclose(middle["group_balanced_mae_m"], reported["restricted"]["observed_m"])
    association = {
        "restricted_rank": fraction < .05,
        "positive_order": middle["spearman"] is not None and middle["spearman"] > 0.,
        "beats_shifts": middle["group_balanced_mae_m"] < reported["shifted_mean_balanced_mae_m"] - TOL,
    }
    assert association == reported["decision"]["association_checks"]
    scale = {"half_within_3m": 2*middle["within_3m"] >= len(rows),
             "beats_median_by_twenty_percent":
                 middle["mae_m"] <= .8*result["leave_building_out_median"]["mae_m"] + TOL}
    assert scale == reported["decision"]["additional_scale_checks"]
    quality = reported["decision"]["quality"]
    assert quality["controls"] == (result["center_injected_gated"]["within_3m"]*5 >= len(rows)*4)
    result["frozen_decision_checks_verified"] = {"association": association, "useful_metres": scale}
    result["peaks_reconstructed"] = 3 * len(SITES) * len(rows)
    return result, peak_curves[0]


def check_distributions(forecast, rows, curves):
    if "distributions" not in forecast:
        return None
    cases = ("prior", *SITES)
    entries = forecast["distributions"]
    ids = [r["id"] for r in rows]
    assert [r["id"] for r in entries] == ids and forecast["grid_m"] == GRID.tolist()
    prior = np.array(entries[0]["models"]["prior"]["mass"])
    max_error = 0.
    for i, row in enumerate(rows):
        item = entries[i]
        for site, profile in zip(SITES, curves[:, i]):
            allclose(profile, item["open_curves"][site])
        mass = {"prior": prior}
        for s, site in enumerate(SITES):
            other = [k for k in range(len(SITES)) if k != s]
            u = prior*(.10 + curves[s, i])/(.10 + curves[other, i].mean(0))
            mass[site] = u/u.sum()
        for site in cases:
            p = mass[site]
            allclose(p, item["models"][site]["mass"])
            half_distance = np.sum(p*(GRID*np.r_[0., p.cumsum()[:-1]]
                                      - np.r_[0., (GRID*p).cumsum()[:-1]]))
            score = np.sum(p*abs(GRID - row["measured_m"])) - half_distance
            error = abs(score-row["distributions"][site]["crps_m"])
            max_error = max(max_error, float(error))
            allclose(score, row["distributions"][site]["crps_m"])
    return {"frozen_distribution_scores_recomputed": len(cases)*len(entries),
            "largest_absolute_CRPS_difference_m": max_error,
            "uses": "Already frozen prior mass, not retraining a prior on this analysis."}


def load_cohort(cohort, args):
    name, n = COHORTS[cohort]
    folder = args.base / name
    forecast_sha = verified(folder, "forecast.sha256", "forecast.json")
    forecast, score = read(folder/"forecast.json"), read(folder/"score.json")
    assert score.get("forecast_sha256", score.get("forecast")) == forecast_sha
    assert tuple(forecast["dates"]) == DATES
    assert len(forecast["records"]["center"]) == len(score["rows"]) == n
    by_id = {r["id"]: r for r in score["rows"]}
    ids = [r["id"] for r in forecast["records"]["center"]]
    assert len(set(ids)) == n and set(ids) == set(by_id)
    rows = [by_id[k] for k in ids]
    keys, key_receipts = key_data(cohort, forecast, args)
    assert set(keys) == set(ids)
    ordered = forecast.get("ordered_targets")
    if ordered:
        assert [r["id"] for r in ordered] == ids
    xy = []
    for i, row in enumerate(rows):
        k = ids[i]
        truth = keys[k]
        prefix = "" if cohort == "validation" else k[0]
        assert prefix + truth["structure_group"] == row["group"]
        assert (truth["survey_area"].strip() if cohort == "validation" else prefix) == row["area"]
        assert float(truth["depth_m"]) == float(row["measured_m"]) > 0.
        assert math.isfinite(float(row["measured_m"]))
        if ordered:
            assert ordered[i]["building_group"] == row["group"]
        xy.append(coordinates(truth, ordered[i] if ordered else None))
    data, profile_receipts = profile_cube(folder, n)
    parity, open_curves = check_forecast(data, forecast, score, rows)
    return (rows, data[0], np.array(xy),
            {"input_folder_alias": name, "forecast_sha256": forecast_sha,
             "score_sha256": sha(folder/"score.json"), "keys": key_receipts,
             "profile_files": profile_receipts,
             "forecast_row_binding": "Original key digests, exact IDs and groups, and every open/primary/injected forecast were checked with sealed profile arrays in forecast order. The NPZ archives store signatures and arrays, not a duplicate ID column.",
             "forecast_and_score_parity": parity,
             "original_reported_footprint_overlaps":score.get("overlap"),
             "distribution_parity": check_distributions(forecast, rows, open_curves)})


def support_weights(depths):
    weights = np.maximum(0., 1. - abs(GRID[:, None]-depths)/3.)
    return weights / weights.sum(axis=0)


def crossover(matrix):
    return np.diagonal(matrix, axis1=-2, axis2=-1).mean(-1) - matrix.mean((-2, -1))


def small_checks():
    effect = np.array([[2., 0.], [0., 2.]])
    additive = np.array([[4., 5.], [9., 10.]])
    allclose(crossover(effect), 1.)
    allclose(crossover(effect[:, ::-1]), -1.)
    allclose(crossover(additive), 0.)
    allclose(crossover(np.ones((4, 4))), 0.)
    allclose(support_weights(np.array([GRID[0], 11.21, GRID[-1]])).sum(0), np.ones(3))
    return {"known_two_depth_assignment": 1., "swapped_assignment": -1.,
            "additive_and_tied_control": 0., "edge_kernel_weight_is_one": True}


def distance_matrix(coords):
    lat, lon = np.deg2rad(coords).T
    dlat = lat[:, None] - lat
    dlon = lon[:, None] - lon
    h = np.sin(.5*dlat)**2 + np.cos(lat[:, None])*np.cos(lat)*np.sin(.5*dlon)**2
    return 2*6371008.8*np.arcsin(np.sqrt(np.clip(h, 0., 1.)))


def matrices(cohort, rows, profiles, xy):
    building_rows = defaultdict(list)
    for i, row in enumerate(rows):
        building_rows[(cohort, row["area"], row["group"])].append(i)
    truth = np.array([float(row["measured_m"]) for row in rows])
    in_grid = (truth >= GRID[0]) & (truth <= GRID[-1])
    raw = np.log(.10 + normalize(profiles))
    groups = []
    dropped = {}
    for key, original in sorted(building_rows.items()):
        retained = np.array([i for i in original if in_grid[i]], dtype=int)
        depths = truth[retained]
        if len(np.unique(depths)) < 2:
            dropped[key[2]] = "needs two in-grid shafts" if len(depths)<2 else "identical in-grid depths"
            continue
        weights = support_weights(depths)
        scored = np.einsum("dsiz,zj->dsij", raw[:, :, retained], weights)
        differential = scored[:, 0] - .5*(scored[:, 1] + scored[:, 2])
        pair_distances = distance_matrix(xy[retained])
        candidates = []
        for i, j in zip(*np.triu_indices(len(depths), k=1)):
            if depths[i] != depths[j]:
                labels = tuple(sorted([rows[retained[i]]["id"], rows[retained[j]]["id"]]))
                candidates.append((float(pair_distances[i, j]), labels, i, j))
        separation, labels, i, j = min(candidates)
        pair = differential[:, [i, j]][:, :, [i, j]]
        groups.append({"key": key, "n": len(retained), "depth_span_m": float(np.ptp(depths)),
                       "matrix": differential.mean(0), "site_score": crossover(scored),
                       "primary_by_date": crossover(differential),
                       "nearest_pair": {"separation_m": separation, "ids": labels,
                                        "contrast": float(crossover(pair).mean())}})
    coverage = {"original_shafts": len(rows), "original_buildings": len(building_rows),
                "outside_grid_shafts": int((~in_grid).sum()),
                "outside_grid_ids": [rows[i]["id"] for i in np.flatnonzero(~in_grid)],
                "uninformative_buildings": dropped, "informative_buildings": len(groups),
                "informative_shafts": sum(g["n"] for g in groups)}
    return groups, coverage


def descriptive(groups):
    if not groups:
        return None
    date_values = np.stack([g["primary_by_date"] for g in groups])
    sites = np.stack([g["site_score"] for g in groups]).mean((0, 1))
    interactions = date_values.mean(1)
    obs = float(interactions.mean())
    nearest = [g["nearest_pair"]["contrast"] for g in groups]
    separations = [g["nearest_pair"]["separation_m"] for g in groups]
    return {"buildings": len(groups), "shafts": sum(g["n"] for g in groups),
            "mean_log_support_interaction": obs, "geometric_support_ratio": math.exp(obs),
            "median_within_building_depth_span_m": float(np.median([g["depth_span_m"] for g in groups])),
            "mean_within_building_log_support_by_date": dict(zip(DATES, date_values.mean(0).tolist())),
            "mean_within_building_log_support_by_position": dict(zip(SITES, sites.tolist())),
            "center_minus_north": float(sites[0]-sites[1]),
            "center_minus_south": float(sites[0]-sites[2]),
            "sign_counts_among_buildings":
                {"positive": int((interactions > TOL).sum()), "tied": int((abs(interactions) <= TOL).sum()),
                 "negative": int((interactions < -TOL).sum())},
            "shortest_distinct_depth_pair_per_building":
                {"mean_log_support_interaction": float(np.mean(nearest)),
                 "positive_pairs": int(np.count_nonzero(np.array(nearest) > TOL)),
                 "pair_separations_min_median_max_m":
                     np.quantile(separations, [0., .5, 1.]).tolist()}}


def randomization(groups):
    count = 99999
    rng = np.random.Generator(np.random.PCG64(841225))
    shuffled = np.zeros(count)
    observed = 0.
    possible = 1
    theoretical_variance = 0.
    for g in groups:
        a, n = g["matrix"], g["n"]
        ix = np.broadcast_to(np.arange(n), (count, n))
        draws = rng.permuted(ix, axis=1)
        shuffled += a[np.arange(n), draws].mean(1) - a.mean()
        observed += float(crossover(a))
        centered = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
        theoretical_variance += np.sum(centered**2)/(n*n*(n-1))
        possible *= math.factorial(n)
    sh = shuffled/len(groups)
    obs = observed/len(groups)
    reference_tail = int(np.count_nonzero(sh >= obs-TOL))
    p = (reference_tail+1)/(count+1)
    return {"draws": count, "possible_indexed_assignments": possible, "observed": obs,
            "draws_equal_or_higher": reference_tail, "fraction_add_one": p,
            "monte_carlo_standard_error": math.sqrt(p*(1-p)/(count+1)),
            "null_mean": float(sh.mean()), "null_sd_sampled": float(sh.std()),
            "null_sd_from_matrix": math.sqrt(theoretical_variance)/len(groups),
            "null_quantiles_2p5_50_97p5": np.quantile(sh, [.025, .5, .975]).tolist()}


def bootstrap(groups):
    rng = np.random.Generator(np.random.PCG64(841226))
    strata = defaultdict(list)
    for g in groups:
        strata[g["key"][0]].append(float(crossover(g["matrix"])))
    draws = np.zeros(9999)
    for cohort in sorted(strata):
        v = np.asarray(strata[cohort])
        draws += v[rng.integers(0, len(v), size=(len(draws), len(v)))].sum(1)
    return np.quantile(draws/len(groups), [.025, .975]).tolist()


def group_table(groups):
    return [{"cohort": g["key"][0], "area": g["key"][1], "building": g["key"][2],
             "shaft_count": g["n"], "depth_span_m": g["depth_span_m"],
             "contrast": float(crossover(g["matrix"])), "nearest_pair": g["nearest_pair"],
             "contrasts_by_acquisition": dict(zip(DATES, g["primary_by_date"].tolist()))} for g in groups]


def run(args):
    assert sha(args.design) == DESIGN_DIGEST
    self_check = small_checks()
    panels, receipts, eligibility = {}, {}, {}
    for cohort in COHORTS:
        rows, profiles, xy, receipts[cohort] = load_cohort(cohort, args)
        panels[cohort], eligibility[cohort] = matrices(cohort, rows, profiles, xy)
    groups = sorted(panels["validation"] + panels["holdout"], key=lambda g: g["key"])
    inference = randomization(groups)
    pooled = descriptive(groups)
    by_cohort = {key: descriptive(val) for key, val in panels.items()}
    group_values = [float(crossover(g["matrix"])) for g in groups]
    leaves = [(sum(group_values)-x)/(len(groups)-1) for x in group_values]
    allclose(inference["observed"], pooled["mean_log_support_interaction"])
    checks = {
        "one_sided_reference_fraction_le_0p05": inference["fraction_add_one"] <= .05,
        "positive_at_center_without_geographic_subtraction":
            pooled["mean_within_building_log_support_by_position"]["center"] > 0.,
        "center_beats_both_geographic_controls":
            pooled["center_minus_north"] > 0. and pooled["center_minus_south"] > 0.,
        "positive_in_both_main_cohorts":
            all(by_cohort[k] is not None and by_cohort[k]["mean_log_support_interaction"] > 0.
                for k in ("validation", "holdout")),
        "positive_in_all_three_acquisitions":
            all(v > 0. for v in pooled["mean_within_building_log_support_by_date"].values()),
        "positive_after_dropping_each_building": min(leaves) > 0.,
    }
    citations = {
        "first_blind_protocol": "https://github.com/kravtsovd/giza-radar-check/issues/1",
        "validation_protocol_and_release": "https://github.com/kravtsovd/giza-radar-check/issues/2",
        "validation_forecast_seal": "https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7661663642",
        "validation_later_field_correction": "https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7663808383",
        "holdout_protocol_and_release": "https://github.com/kravtsovd/giza-radar-check/issues/25",
        "holdout_frozen_code_hashes": "https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7669945165",
        "holdout_release_comment": "https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7676601452",
        "holdout_later_field_correction": "https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7677133104",
        "related_distinct_optical_plan": "https://github.com/kravtsovd/giza-radar-check/issues/25#issuecomment-7684504353",
        "public_pinned_predictor": "https://github.com/kravtsovd/giza-radar-check/blob/262c2b419605d3ec7849e32fb3b4437e76465fd1/tools/blind/predict.py#L29-L62",
        "public_pinned_fit": "https://github.com/kravtsovd/giza-radar-check/blob/262c2b419605d3ec7849e32fb3b4437e76465fd1/tools/osiris/focus.py#L71-L102",
        "public_pinned_validation_judge": "https://github.com/kravtsovd/giza-radar-check/blob/262c2b419605d3ec7849e32fb3b4437e76465fd1/tools/validation/judge.py#L87-L147",
        "code_refs": {
            "methods": "tools/blind/predict.py:19-62,100-110",
            "gates": "tools/osiris/focus.py:71-102",
            "validation_decision": "tools/validation/judge.py:45-105,123-147",
            "prior_and_curve_reweighting": "tools/holdout/core.py:51-85",
            "holdout_decision": "tools/holdout/score.py:14-24,88-157",
            "earlier_curve_label_rank_diagnostic": "tools/blind/diagnostics.py:65-93"}
    }
    evidence = {
        "title": "Retrospective within-building open-profile assignment check",
        "design_sha256": DESIGN_DIGEST, "code_sha256": sha(Path(__file__)), "sources": citations,
        "inputs": receipts, "arithmetic_positive_and_null_controls": self_check, "eligibility": eligibility,
        "original_replay_audit": {
            "status": "All reconstructed peaks and all tested summary fields match the frozen records.",
            "replay_scope": "This replays scores against original keys and forecast rows without changing enrollment. It recovers the original effect thresholds and uses the saved restricted-peak reference fraction when checking the old verdict. The new 99,999-draw reference is computed independently.",
            "structural_sensitivity_gap":
                "For trials 2 and 3, the acceptance threshold for a software control counts planted detections from b0.3_p5. The actual target endpoint uses open. Independent code inspection confirms that open keeps the maximum positive fit without the ellipse ratio or contiguous-position gate, while b0.3_p5 requires axis ratio >0.3 and five adjacent positions. The artificial circular wave is added after tracking. No injected-open array exists in the frozen derived files. This is a genuine mismatch in what the readiness check proves. It does not change the sealed arithmetic or turn an unsuccessful forecast into a positive one.",
            "gate_counterexample":
                "At a planted depth an ellipse ratio of 0.95 and fit score 0.90 on five adjacent positions lets it pass b0.3_p5. A different depth with fit 0.99 and ratio 0.02 can beat it in open and be discarded by b0.3_p5. Repeating these values over the center positions and enough contiguous depth bins preserves that difference under averaging and smoothing. This is a counterexample about the two rules, not an observation from the archives.",
            "related_diagnostics_gap":
                "The stored permuted_time and without_shared_profile branches are also gated constructions. A shuffle result from them is not a matched null for the original open peak.",
            "after_tracking_details":
                "Velocity-like complex displacements are corrected first and then a circular phasor is added, with amplitude three times local RMS and prescribed target depths (5.25, 12.25, 19.25 and 28.25 m). This exercises the fitting stage given ideal input. Even a matched injected-open replay would not test phase history image formation, coarse/fine registration or surface coupling."
        },
        "pooled_primary": pooled, "reference": inference,
        "cohort_stratified_building_bootstrap_95pct_descriptive": bootstrap(groups),
        "cohorts": by_cohort, "one_building_removed_range": [min(leaves), max(leaves)],
        "predeclared_positive_decision": checks,
        "decision": "positive conditional association" if all(checks.values()) else "no robust positive evidence in the prespecified test",
        "scope": [
            "This is a new retrospective score of old sealed data. Test design was saved locally before this analyst loaded any numeric profiles, forecasts or keys. Shared project knowledge of prior test outcomes existed.",
            "Exact match to the frozen forecasts establishes row and arithmetic consistency. It does not establish that an archaeological depth or mouth registration is correct.",
            "Public field audits documented wrong original mouth picks or enrollment and depth issues. This analysis retains the original roster and numbers. It does not adjudicate the later corrected campaigns.",
            "Within-building label shuffles preserve depth distribution, number of shafts and buildings, and reuse an identical assignment across dates and locations. Exchangeability is conditional and unproven. Building and local spatial autocorrelation can affect the descriptive reference and the bootstrap.",
            "The 40 m shifts are empirically comparable positions, not verified empty shafts and not independent radar observations. The sealed holdout footprint audit has zero corresponding center-versus-offset rectangle hits at its stated widths, with nonzero overlaps involving other shafts. Within-building assignment cancels common curve shape; it cannot remove shaft-specific surface covariates correlated with depth.",
            "The separate optical weaker-signal protocol uses rank by shuffled labels within source. Here the test asks a distinct question about label assignment inside the same building and requires a common direction across original dates, with no optical data accessed.",
            "True acoustic or electromagnetic depth is not inferred. A negative result assesses only local, directionally positive information on the original meter scale under this score. The 28 mixed-reference rows are descriptive and cannot rescue the primary decision."
        ],
        "buildings": group_table(groups+panels["supplement"])
    }
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=Path(__file__).with_name("cohort_design.json"))
    for name in ("validation-key", "fisher-key", "central-key", "supplement-key"):
        parser.add_argument("--"+name, type=Path, required=True)
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2, allow_nan=False))

