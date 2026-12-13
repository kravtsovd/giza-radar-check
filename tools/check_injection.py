"""Recount the two X50 registration checks from saved JSON only."""

from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "tools/osiris"
LAB = ROOT / "data/evidence/osiris"
CASES = ("c1139", "c2139", "noise139", "raw139", "raw111")
GAPS = {"G": 2.0, "F": 88.57}
STARTS = 402
THRESHOLD = 322
CENTERS = list(range(-850, 851, 50))
SHIFTS = [0, -0.1, 0.1, -1, 1]
INJECTION = "https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7662592434"
GAIN = "https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7663501175"
GATES = ("positive", "ellipse")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def close(got, expected):
    assert math.isclose(got, expected, abs_tol=1e-9, rel_tol=1e-9), (got, expected)


def bits(gate):
    flags = [bool(byte & (128 >> shift)) for byte in bytes.fromhex(gate["bits"]) for shift in range(8)]
    assert len(flags) == 408 and not any(flags[STARTS:])
    flags = flags[:STARTS]
    assert sum(flags) == gate["recovered"]
    assert gate["passes"] == (sum(flags) >= THRESHOLD)
    assert sum(flags) <= gate["valid"] <= STARTS
    return flags


def coefficient(trial):
    return [complex(cos, -sin) for cos, sin in trial["fit"]["xy_cos_sin_m"]]


def norm(values):
    return math.sqrt(sum(abs(x)**2 for x in values))


def pull(trial):
    return {
        "recovered": [sum(bits(trial["center"][gate])) for gate in GATES],
        "modes": [trial["center"][gate]["mode_label"] for gate in GATES],
        "exact_label": trial["center"]["at_label_pass"],
        "exact_score_median": trial["center"]["at_label_score"][2],
        "exact_ratio_median": trial["center"]["at_label_ratio"][2],
        "ten_positions": trial.get("ten_in_a_row"),
    }


def recheck_trials(result):
    qa = {tag: result["banks"][tag]["qa"] for tag in GAPS}
    for tag, gap in GAPS.items():
        current = qa[tag]
        inputs = current["inputs"]
        first = inputs["first"]
        close(first[1] - first[0], gap)
        close(sum(first) / 2, -850 - (850 - 1) / 2)
        for name in ("zero_modulation", "calibration_baseline"):
            assert current[name]["shift"] == current[name]["context"] == 0
        assert current["zero_modulation"]["identical"]
        assert current["max_direct_look_error"] < 1e-8
        for name, expected in [("circle", [402, 402]), ("one_axis", [402, 0])]:
            ideal = current["ideal"][name]
            assert [sum(bits(ideal[gate])) for gate in GATES] == expected
        phase = current["phase_plan"]
        close(phase["lag_px"], phase["label"] * inputs["processing_Hz"] * inputs["delta"] / current["scale"])
        close(phase["motion_Hz"], phase["lag_px"] / (inputs["processing_Hz"] * inputs["true_dt"]))
        close(phase["motion_mm"], 1000 * phase["beta"] * 299792458 / inputs["carrier_Hz"] / (4 * math.pi))

    assert all(set(bank["trials"]) == set(result["paired"]) for bank in result["banks"].values())
    all_trials = {}
    for name, saved in result["paired"].items():
        trials = {tag: result["banks"][tag]["trials"][name] for tag in GAPS}
        # Recompute free-search recoveries and joint counts from the packed masks.
        counts = {}
        for gate in GATES:
            masks = [bits(row["response"]["center"][gate]) for row in trials.values()]
            counts[gate] = [sum(mask) for mask in masks]
            assert saved[gate]["counts"] == counts[gate]
            assert saved[gate]["common_starts"] == sum(g and f for g, f in zip(*masks))
            assert saved[gate]["passes"] == (min(counts[gate]) >= THRESHOLD)

        for tag, trial in trials.items():
            pull(trial["raw"])
            if "fixed_reference_response" in trial:
                pull(trial["fixed_reference_response"])
            assert trial["max_direct_look_error"] < 1e-8
        inputs = qa["G"]["inputs"]
        lag_seconds = trials["G"]["label"] * inputs["delta"] / qa["G"]["scale"]
        theory = math.sin(math.pi * GAPS["F"] * lag_seconds) / math.sin(math.pi * GAPS["G"] * lag_seconds)
        close(saved["ideal_ratio"], theory)
        g, f = [coefficient(row) for row in trials.values()]
        if norm(g) > 1e-18:
            close(saved["measured_ratio"], norm(f) / norm(g))
            close(saved["residual_relative_to_observed"], norm([y - theory * x for x, y in zip(g, f)]) / norm(f))
            for x, y, phase in zip(g, f, saved["component_relative_phases_rad"]):
                relative = y * x.conjugate()
                close(phase, math.atan2(relative.imag, relative.real))
        else:
            assert saved["measured_ratio"] is None

        all_trials[name] = {
            "positive": counts["positive"],
            "ellipse": counts["ellipse"],
            "common": [saved[gate]["common_starts"] for gate in GATES],
            "ideal_ratio": theory,
            "measured_ratio": saved["measured_ratio"],
            "ratio_residual": saved["residual_relative_to_observed"],
            "response": [pull(row["response"]) for row in trials.values()],
            "raw": [pull(row["raw"]) for row in trials.values()],
            "tone_energy_fraction": [1 - row["fit"]["residual_norm_fraction"]**2 for row in trials.values()],
        }
    matches = {}
    for tag, current in qa.items():
        trials = result["banks"][tag]["trials"]
        for source in ("patch", "whole", "pt_10"):
            full = trials[source]["add_fraction"]
            for suffix in ("_single", "_even", "_skew"):
                for got, expect in zip(trials[source + suffix]["add_fraction"], full):
                    close(got, expect)
        for kind, twin in current["twins"].items():
            assert max(twin["spectrum_error"]) < 1e-8
            rows = twin["differences"]
            shift = sum(max(abs(a[i] - b[i]) for i in (0, 1)) > 1e-8 for _, _, a, b in rows)
            context = sum(max(abs(a[i] - b[i]) for i in (3, 4)) > 1e-8 for _, _, a, b in rows)
            assert shift == twin["shift"] and context == twin["context"]
            assert twin["mask_changes"] == 0
            matches[tag + "_" + kind] = twin
        p, q = coefficient(trials["patch"]), coefficient(trials["quarter"])
        relative = norm([y + 1j*x for x, y in zip(p, q)]) / norm(p)
        close(current["phase_turn"]["relative_error"], relative)
    return all_trials, matches


def central_differences(rows, step):
    left = SHIFTS.index(-step)
    right = SHIFTS.index(step)
    return [(series[right] - series[left]) / (2 * step) for series in rows]


def recheck_gain(result, prior):
    assert result["centers_Hz"] == CENTERS and result["shifts_px"] == SHIFTS
    records = []
    for tag, bank in result["banks"].items():
        qa = prior["banks"][tag]["qa"]
        assert bank["inputs"] == qa["inputs"]
        sample = bank["samples"]
        assert len(sample) == len(CENTERS)
        for step in (0.1, 1.0):
            step_key = str(step)
            for fit in ("self_field", "self_chip", "pair_field", "pair_chip", "open_fit"):
                if fit == "open_fit":
                    az = central_differences([row[fit]["shift"] for row in sample], step)
                    errors = []
                else:
                    ref, mode = fit.split("_")
                    groups = [row[ref][mode] for row in sample]
                    az = central_differences([[values[0] for values in group["rows"]] for group in groups], step)
                    rg = central_differences([[values[1] for values in group["rows"]] for group in groups], step)
                    errors = [abs(value - group["predicted"][0]) for value, group in zip(az, groups)]
                    for group in groups:
                        for component in range(2):
                            close(group["predicted"][component], group["context"][component] + group["residual"][component])
                    if fit == "pair_field":
                        for got, expect in zip(zip(az, rg), qa["calibration"][step_key]["slopes"]):
                            close(got[0], expect[0])
                            close(got[1], expect[1])
                    if mode == "chip":
                        for group in groups:
                            close(group["predicted"][0], 1)
                            close(group["predicted"][1], 0)

                saved = bank["stats"][fit][step_key]
                accurate = sum(0.8 <= value <= 1.2 for value in az)
                assert saved["accuracy_count"] == accurate
                assert saved["accuracy_gate"] == (accurate >= 28)
                close(saved["gain"][2], median(az))
                if errors:
                    close(saved["absolute_error"][2], median(errors))
                    assert saved["median_error_gate"] == (median(errors) < 0.002)
                records.append({
                    "gap": tag, "fit": fit, "step": step,
                    "median": median(az), "accuracy": accurate,
                    "median_error": median(errors) if errors else None,
                    "range": [min(az), max(az)],
                })
        for n, saved in bank["stats"]["aperture"].items():
            close(saved["gain"][2], median(row["sizes"][n]["self_context"][0] for row in sample))
            close(saved["seam"][2], median(row["sizes"][n]["seam_share"] for row in sample))
    return records


def main():
    # recompute bit counts from all starts and compare to the original publication.
    assert __debug__
    output = {}
    plan = load(CODE / "injection_plan.json")
    assert plan["registry"] == INJECTION
    settings = plan["settings"]
    assert settings["look_bins"] == 850 and settings["steps"] == 1701
    assert settings["gaps_Hz"] == list(GAPS.values())
    assert settings["starts"] == STARTS and settings["window"] == 1300 and settings["threshold"] == THRESHOLD
    for name in CASES:
        ipath = LAB / "injection" / (name + ".json")
        gpath = LAB / "gain" / (name + ".json")
        injection, gain = load(ipath), load(gpath)
        assert injection["plan"] == INJECTION and gain["registration"] == GAIN
        assert (injection["case"], injection["site"]) == (gain["case"], gain["site"])
        assert gain["injection"] == digest(ipath)
        assert gain["script"] == digest(CODE / "gain_test.py")
        assert all(digest(CODE / file) == checksum for file, checksum in injection["source"].items())
        trials, twins = recheck_trials(injection)
        output[name] = {
            "trials": trials, "twins": twins, "gain": recheck_gain(gain, injection),
            "direct_error": max(bank["qa"]["max_direct_look_error"] for bank in injection["banks"].values()),
            "unmodulated": {tag: pull(bank["qa"]["unmodulated"]) for tag, bank in injection["banks"].items()},
        }
    all_trials = [(name, trial, row) for name, case in output.items() for trial, row in case["trials"].items()]
    matches = [row for case in output.values() for row in case["twins"].values()]
    entries = [row for case in output.values() for row in case["gain"]]
    aggregate = {
        "paired_trials": len(all_trials),
        "pass_positive": sum(min(row["positive"]) >= THRESHOLD for _, _, row in all_trials),
        "pass_ellipse": sum(min(row["ellipse"]) >= THRESHOLD for _, _, row in all_trials),
        "largest_per_bank": {g: list(max((row[g][k], name, trial, tag) for name, trial, row in all_trials for k, tag in enumerate(GAPS))) for g in GATES},
        "field_pair_01_worst_median_error": max(row["median_error"] for row in entries if row["fit"] == "pair_field" and row["step"] == 0.1),
        "field_self_01_worst_median_error": max(row["median_error"] for row in entries if row["fit"] == "self_field" and row["step"] == 0.1),
        "direct_max_error": max(case["direct_error"] for case in output.values()),
        "static_max_spectral_error": max(max(row["spectrum_error"]) for row in matches),
        "static_pairs": sum(row["pairs"] for row in matches),
        "static_shift_disagreements": sum(row["shift"] for row in matches),
        "static_context_disagreements": sum(row["context"] for row in matches),
        "static_mask_changes": sum(row["mask_changes"] for row in matches),
        "static_disagreement_max_px": max(row["max_shift_px"] for row in matches),
    }
    assert aggregate==load(ROOT/'data/injection_totals.json')
    print(json.dumps(aggregate,indent=2))


if __name__ == "__main__":
    main()


