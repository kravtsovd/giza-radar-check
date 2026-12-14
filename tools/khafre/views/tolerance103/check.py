#!/usr/bin/env python3
"""Check finite-detector Khafre tolerances independently of the analysis code.

Inputs are the printed count transcription and the four saved analysis outputs.
Uses fixed L3_2.2 templates. SciPy optimizes the tolerance in linear response
coordinates using SLSQP. For the exterior fit, QR and a bounded least-squares
objective replace the released active-set solver.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import LinearConstraint, minimize, root


def mat(a, b):
    return np.einsum("ij,j...->i...", a, b, optimize=False)


def read_inputs(data_root):
    files = {kind: data_root / f"{kind}5.json"
             for kind in ("transport", "mask", "limit", "tolerance")}
    reports = {kind: json.loads(file.read_text()) for kind, file in files.items()}
    table = data_root / "directions.csv"
    sha = hashlib.sha256(table.read_bytes()).hexdigest()
    assert sha == reports["transport"]["inputs"]["csv"]
    assert sha == reports["tolerance"]["inputs"]["table"]
    transport_sha = hashlib.sha256(files["transport"].read_bytes()).hexdigest()
    for kind in ("mask", "limit", "tolerance"):
        assert reports[kind]["inputs"]["predictions"] == transport_sha
    with table.open(newline="") as file:
        records = {(int(r["row"]), int(r["col"])): r for r in csv.DictReader(file)}
    pairs = reports["transport"]["index"]
    assert pairs == reports["mask"]["index"] == reports["limit"]["index"]
    selected = [records[tuple(i)] for i in pairs]
    baseline = np.array([float(r["predicted"]) for r in selected])
    counts = np.array([float(r["observed"]) for r in selected])
    row, col = np.asarray(pairs).T
    theta, phi = np.deg2rad(46.5 + 3 * row), np.deg2rad(46.5 + 3 * col)
    n = np.cos(theta)
    e = -np.sin(theta) * np.cos(phi)
    z = np.sin(theta) * np.sin(phi)
    assert len(n) == 432 and min(z) >= np.cos(np.deg2rad(35))
    return reports, pairs, baseline, counts, n, e, z


def threshold(baseline, counts, fraction, axes, caps, statistic, noise=0, reference=None):
    """Solve for the smallest common relative correction by bisection."""
    def loss(y, mu, denominator):
        if statistic == "pearson":
            return (mu - y) ** 2 / denominator
        return 2 * (mu - y - y * np.log(mu / y))

    if reference is None:
        reference = np.maximum(
            loss(counts + noise, baseline - noise, baseline - noise),
            loss(counts - noise, baseline + noise, baseline + noise),
        ).sum()
    basis = np.column_stack((np.ones_like(baseline), *axes))
    rate_lo = (baseline - noise) * (1 + fraction)
    rate_hi = (baseline + noise) * (1 + fraction)
    data_lo = counts - noise
    data_hi = counts + noise

    # Response a plus b_j times each axis. Cap each b_j/a separately.
    # SLSQP sees a convex problem in these coordinates, unlike (a, b_j/a).
    bounds = [(0.20, 3.0)] + [(None, None)] * len(axes)
    inequalities = []
    for j, cap in enumerate(caps):
        for sign in (1, -1):
            row = np.zeros(basis.shape[1])
            row[0], row[j + 1] = cap, sign
            inequalities.append(row)
    constraints = [LinearConstraint(np.asarray(inequalities), 0, np.inf)] if axes else []
    norm = counts.size
    worst_position = sum(cap * abs(axis).max() for cap, axis in zip(caps, axes))
    assert worst_position < 1
    low_total = 0.2 * (1 + worst_position) * 1.45 * rate_hi.sum()
    high_total = 3.0 * (1 - worst_position) * 0.55 * rate_lo.sum()
    assert low_total < data_lo.sum() and high_total > data_hi.sum()
    outside = min(loss(data_lo.sum(), low_total, (baseline + noise).sum()),
                  loss(data_hi.sum(), high_total, (baseline + noise).sum()))
    assert outside > reference

    def solve(tau, start):
        low, high = (1 - tau) * rate_lo, (1 + tau) * rate_hi

        def objective(beta):
            center = mat(basis, beta)
            lower, upper = center * low, center * high
            high_model = lower > data_hi
            low_model = upper < data_lo
            y = np.where(high_model, data_hi, data_lo)
            prediction = np.where(high_model, lower, np.where(low_model, upper, y))
            endpoint = np.where(high_model, low, high)
            err = prediction - y
            denominator = baseline + noise if statistic == "pearson" else prediction
            gradient = mat(basis.T, 2 * err * endpoint / denominator)
            return loss(y, prediction, baseline + noise).sum() / norm, gradient / norm

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Values in x were outside bounds during a minimize step",
                                    RuntimeWarning, module=r"scipy\.optimize\._slsqp_py")
            run = minimize(objective, start, jac=True, method="SLSQP", bounds=bounds,
                           constraints=constraints, options={"ftol": 1e-13, "maxiter": 80})
        coeff = run.x
        selected = [0]
        transform = np.eye(basis.shape[1])
        for index, cap in enumerate(caps, start=1):
            if abs(abs(coeff[index]) / coeff[0] - cap) < 1e-6:
                transform[index, 0] = np.copysign(cap, coeff[index])
            else:
                selected.append(index)
        transform = transform[:, selected]
        polished = root(lambda beta: mat(transform.T, objective(mat(transform, beta))[1]),
                        coeff[selected], tol=1e-11)
        trial = mat(transform, polished.x)
        if (polished.success and bounds[0][0] <= trial[0] <= bounds[0][1]
                and (np.abs(trial[1:]) <= trial[0] * np.asarray(caps) + 1e-9).all()):
            coeff = trial
        value, grad = objective(coeff)
        value *= norm
        grad *= norm
        # Use the supporting plane for a global certificate inside the cone.
        slope = grad[0] - sum(cap * abs(g) for cap, g in zip(caps, grad[1:]))
        certified = min(outside, value - grad @ coeff + min(0.20 * slope, 3.0 * slope))
        assert np.max(np.abs(coeff[1:]) - coeff[0] * np.asarray(caps), initial=-1.0) < 1e-7
        assert run.success or value - certified < 0.003, (run.message, value, certified)
        return value, certified, coeff

    lo, hi = 0.0, 0.45
    start = np.array([1.0] + [0.0] * len(axes))
    if solve(lo, start)[0] <= reference:
        hi = lo
    while hi - lo > 1e-7:
        mid = (lo + hi) / 2
        value, certified, start = solve(mid, start)
        if value <= reference:
            hi = mid
        elif certified > reference:
            lo = mid
        else:
            lo, hi = mid - 1e-6, mid + 1e-6
            break
    value, _, coeff = solve(hi, start)
    assert value <= reference + 2e-3
    if lo > 0:
        lower, certified, _ = solve(lo, coeff)
        assert min(lower, certified) >= reference - 2e-3, (statistic, noise, lo, lower, certified, reference)
    acceptance = mat(basis, coeff)
    rate = acceptance * (1 + fraction)
    return {"bracket": [lo, hi], "reference": float(reference), "score": float(value),
            "calibration_scale_and_slopes": [float(coeff[0]), *(coeff[1:] / coeff[0]).tolist()],
            "range_relative_to_uncalibrated_signal": [float(acceptance.min() * (1 - hi)),
                                                      float(acceptance.max() * (1 + hi))],
            "range_candidate_before_local_adjustment_relative_to_published_B":
                [float(rate.min()), float(rate.max())]}


def held_out(pairs, baseline, counts, fraction, n, e):
    occupied = {tuple(pair) for pair, f in zip(pairs, fraction) if f > 0.01}
    hidden = np.array([
        any((r + dy, c + dx) in occupied for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        for r, c in pairs
    ])
    training = ~hidden
    denominator = np.sqrt(baseline)
    residual = (counts - baseline) / denominator
    signal = denominator * fraction
    design = denominator[:, None] * np.column_stack((np.ones_like(n), n, e, e * e, n * e, n * n))
    probe = {}
    for label, width in (("north", 2), ("quad", 6)):
        X = design[:, :width]
        fit = np.linalg.lstsq(X[training], np.column_stack((residual, signal))[training], rcond=None)[0]
        experiment, template = (np.column_stack((residual, signal)) - mat(X, fit))[hidden].T
        gain = float(template @ (2 * experiment - template))
        jac = np.zeros_like(residual)
        jac[hidden] = template
        jac[training] = -np.linalg.lstsq(
            X[training].T, mat(X[hidden].T, template), rcond=None
        )[0]
        need = max(0.0, -gain / 2)
        probe[label] = {"training": int(training.sum()), "test": int(hidden.sum()),
                        "condition": float(np.linalg.cond(X[training])), "gain": gain,
                        "minimum_max_fraction_hidden": float(need / (denominator[hidden] @ abs(template))),
                        "minimum_max_fraction_global": float(need / (denominator @ abs(jac)))}

    Q, R = np.linalg.qr(design[training])
    all_predictions = np.linalg.solve(R.T, design.T).T
    fraction_constraint = all_predictions / denominator[:, None]
    capped = []
    for cap in (0.0, 0.05, 0.10, 0.15, 0.25, 0.50, 0.75, None):
        loss = []
        for r in (residual - signal, residual):
            target = mat(Q.T, r[training])
            if cap is None:
                coeff = target
            elif cap == 0:
                coeff = np.zeros_like(target)
            else:
                opt = minimize(lambda x: (np.sum((x - target) ** 2), 2 * (x - target)),
                               np.zeros_like(target), jac=True, method="SLSQP",
                               constraints=[LinearConstraint(fraction_constraint, -cap, cap)],
                               options={"ftol": 1e-10, "maxiter": 100})
                assert opt.success, opt.message
                coeff = opt.x
                assert abs(mat(fraction_constraint, coeff)).max() <= cap + 1e-7
            loss.append(float(np.sum((r[hidden] - mat(all_predictions[hidden], coeff)) ** 2)))
        capped.append({"cap": cap, "loss_signal": loss[0], "loss_null": loss[1],
                       "gain": loss[1] - loss[0]})
    return np.flatnonzero(hidden), probe, capped


def trigger_aperture_effect(slope, bottom_width_ft, shift_m, extra_gap_m=0.0):
    """A straight-track overlap in one axis, in the as-built nominal layout."""
    offset = shift_m / 0.3048
    gap = extra_gap_m / 0.3048
    left = np.maximum.reduce([np.full(slope.shape, offset - bottom_width_ft / 2),
                              -3 - (4 + gap) * slope, -3 - (5 + gap) * slope])
    right = np.minimum.reduce([np.full(slope.shape, offset + bottom_width_ft / 2),
                               3 - (4 + gap) * slope, 3 - (5 + gap) * slope])
    assert np.min(right - left) > 0
    return right - left


def finite_aperture_scenarios(B, N, fraction, n, e, z):
    scenarios = []
    for axis, name, width in ((e, "east", 9), (n, "north", 6)):
        slope = axis / z
        nominal = trigger_aperture_effect(slope, width, 0.0)
        for shift in (-0.10, 0.10):
            change = trigger_aperture_effect(slope, width, shift) / nominal
            row = threshold(B, N, (1 + fraction) * change - 1, (n,), (0.15,), "poisson")
            scenarios.append({"axis": name, "bottom_shift_m": shift,
                              "range_aperture_multiplier": [float(change.min()), float(change.max())],
                              "required_residual_tolerance": row["bracket"]})
    for gap in (0.10, 0.20):
        ratios = [
            trigger_aperture_effect(axis / z, width, 0.0)
            / trigger_aperture_effect(axis / z, width, 0.0, gap)
            for axis, width in ((e, 9), (n, 6))
        ]
        change = ratios[0] * ratios[1]
        r = threshold(B, N, (1 + fraction) * change - 1, (n,), (0.15,), "poisson")
        scenarios.append({"reference_excess_trigger_gap_m": gap,
                          "range_aperture_multiplier": [float(change.min()), float(change.max())],
                          "required_residual_tolerance": r["bracket"]})
    return scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    reports, pairs, B, N, n, e, z = read_inputs(args.data_root)
    result = {}
    lookup = {"pearson": "squared", "poisson": "poisson"}
    for row in reports["transport"]["maps"]["trigger"]["rows"]:
        registration = row["box"]
        if registration not in {"casing_base", "lower_mouth_tip"}:
            continue
        f = np.array(row["scores"]["L3_2.2"]["fraction_by_bin"])
        tag = f"trigger/{registration}"
        history = reports["tolerance"]["results"][f"{tag}/L3_2.2"]
        checked = {}
        for stat in ("pearson", "poisson"):
            for noise, label in ((0, "original"), (1, "optimistic")):
                report = threshold(B, N, f, (n,), (0.15,), stat, noise)
                reference = history[f"{lookup[stat]}/north/{label}"]
                low, high = report["bracket"]
                assert reference["lo"] - 3e-6 <= low <= high <= reference["hi"] + 3e-6
                assert abs(report["reference"] - reference["target"]) < 1e-7
                checked[f"{stat}/north/{label}"] = report
        for name, axes, caps in [
            ("north_extended", (n,), (0.30,)),
            ("two_signed_slopes", (n, e), (0.15, 0.15)),
            ("north_and_zenith", (n, 1 - z * z), (0.15, 0.30)),
        ]:
            checked[name] = threshold(B, N, f, axes, caps, "poisson")
        null_with_same_model = threshold(B, N, np.zeros_like(f), (n,), (0.15,), "poisson")
        checked["null_minimum_to_tie_raw"] = null_with_same_model
        # Zero independent error with arbitrary per-bin acceptance is possible
        # by multiplying the candidate and the null by different efficiencies.
        exact = N / (B * (1 + f))
        checked["exact_candidate_multiplier_min_max"] = [float(exact.min()), float(exact.max())]
        tested, masks, caps = held_out(pairs, B, N, f, n, e)
        mask_reference = reports["mask"]["tests"][tag]
        assert tested.tolist() == mask_reference["cells"]
        for key, values in masks.items():
            expected = next(x for x in mask_reference["tests"]["L3_2.2"] if x["kind"] == key)
            assert abs(values["gain"] - expected["data"]["gain"]) < 1e-5
        if registration == "casing_base":
            ladder = reports["limit"]["results"]["trigger"]["L3_2.2"][0]["ladder"]
            assert np.allclose([x["gain"] for x in caps], [x["gain"] for x in ladder], atol=1e-4)
        result[registration] = {"tolerance": checked, "mask": masks, "capped_quad": caps,
                                "physical_trigger_scenarios": finite_aperture_scenarios(B, N, f, n, e, z)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
