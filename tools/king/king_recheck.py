"""Re-score King's Chamber tracks, or measure fresh tracks in public native SLCs."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy import fft, linalg, optimize

HERE = Path(__file__).resolve().parent
HEIGHT = 43.0
LAMBDA = 0.48
N = 33
DIRECTIONS = {"king": (1, 1), "reflect_e": (-1, 1), "reflect_n": (1, -1),
              "reflect_both": (-1, -1)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path.name}: SHA-256 mismatch ({actual})")


def frozen_manifest():
    for line in (HERE / "king_protocol.sha256").read_text().splitlines():
        expected, name = line.split()
        verify(HERE / name, expected)
    # The public replay has the same tracks and portable reader modules.
    inputs = read(HERE / "king_inputs.json")
    inputs["evidence_sha256"] = read(HERE / "public_replay.json")
    return inputs


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def centered(values):
    return values - values.mean(axis=0)


def complex_shift(track, spacing):
    metres = track * spacing
    return metres[..., 0] + 1j * metres[..., 1]


def reference_residual(signal, refs):
    common = np.median(refs.real, axis=1) + 1j * np.median(refs.imag, axis=1)
    return signal - common[:, None], refs - common[:, None]


def factor(refs, shrink):
    refs = centered(refs)
    if shrink == 1:
        return None
    cov = np.einsum("tr,ur->tu", refs, refs.conj()) / refs.shape[1]
    diagonal = np.trace(cov).real / len(cov)
    return linalg.cholesky((1 - shrink) * cov + shrink * diagonal * np.eye(len(cov)),
                           lower=True)


def whiten(x, chol):
    return x if chol is None else linalg.solve_triangular(chol, x, lower=True)


def score(y, atom, chol):
    a = whiten(centered(atom), chol)
    b = whiten(centered(y), chol)
    return abs(np.sum(a.conj() * b, axis=0)) ** 2 / (
        np.sum(abs(a) ** 2, axis=0) * np.sum(abs(b) ** 2, axis=0))


def describe(values):
    return {"target": float(values[0]), "beaten": int(np.sum(values[0] > values[1:])),
            "best_neighbor": float(values[1:].max()), "median_neighbor": float(np.median(values[1:])),
            "neighbor_medians_8_16_24_32m": np.median(values[1:].reshape(4, 8), axis=1).tolist(),
            "positions": values.tolist()}


def rank_set(y, atom, power, refs, shrink=.25, subtract=True):
    corrected, residual_refs = reference_residual(y, refs)
    obs = corrected if subtract else y
    focus = describe(score(obs, atom, factor(residual_refs, shrink)))
    motion = describe(np.sqrt(np.mean(abs(obs) ** 2, axis=0)))
    brightness = describe(power)
    n = focus["beaten"]
    return {"focus": focus, "rms": motion, "power": brightness,
            "gate": n >= 31 and n > max(motion["beaten"], brightness["beaten"])}


def distances(points, refs):
    separation = np.linalg.norm(points[:, None, :] - refs[None, :, :], axis=2).min(axis=1)
    return {"center": float(separation[0]), "min_neighbors": float(separation[1:].min()),
            "neighbor_minima": separation[1:].tolist()}


def split_fit(y, refs, times, atom, folds, dwell):
    corrected, noise = reference_residual(y, refs)
    x = (times - dwell / 2) / dwell
    base = np.stack((np.ones_like(x), x), axis=1)
    coefficients = []
    losses = []
    for train, test in (folds, folds[::-1]):
        chol = factor(noise[train], .25)
        yw = whiten(corrected[train], chol)
        xw = whiten(base[train], chol)
        aw = whiten(atom[train], chol)
        bg_only = np.linalg.lstsq(xw, yw, rcond=None)[0]
        joint = [np.linalg.lstsq(np.column_stack((xw, aa)), yy, rcond=None)[0]
                 for aa, yy in zip(aw.T, yw.T)]
        bg, tone = np.asarray(joint).T[:2], np.asarray(joint).T[2]
        base_loss = np.sum(abs(corrected[test] - np.einsum("ti,in->tn", base[test], bg_only)) ** 2, axis=0)
        joint_loss = np.sum(abs(corrected[test] - np.einsum("ti,in->tn", base[test], bg) - atom[test] * tone) ** 2,
                            axis=0)
        coefficients.append(tone)
        losses.append((base_loss, joint_loss))
    phase = np.degrees(np.angle(coefficients[1] * coefficients[0].conj()))
    gain = [1 - full / simple for simple, full in losses]
    passed = (abs(phase) <= 45) & (gain[0] > 0) & (gain[1] > 0)
    return {"gain_forward": describe(gain[0]), "gain_reverse": describe(gain[1]),
            "phase_deg": phase.tolist(),
            "tone_magnitude_m": np.abs(coefficients).tolist(),
            "late_over_early_amplitude": (abs(coefficients[1]) / abs(coefficients[0])).tolist(),
            "affine_sse_m2": [v[0].tolist() for v in losses],
            "affine_tone_sse_m2": [v[1].tolist() for v in losses],
            "target_diagnostic": bool(passed[0]), "neighbor_diagnostic_count": int(passed[1:].sum())}


def support_check(dwell, looks, look_pairs, folds, width):
    grid = np.linspace(0, 1, 24577)
    t = looks / dwell

    def window(centers):
        scaled = (grid[None, :] - centers[:, None]) / (width / 2)
        return np.where(abs(scaled) <= 1, .54 + .46 * np.cos(np.pi * scaled), 0)

    a, b = t[look_pairs].T
    windows = [window((a + b) / 2), window(b) - window(a)]
    out = {}
    left, right = folds
    for name, window_bank in zip(("midpoint_hamming", "signed_pair_difference"), windows):
        window_bank /= np.linalg.norm(window_bank, axis=1)[:, None]
        # Accelerate can raise stale floating-point flags after finite GEMM.
        with np.errstate(all="ignore"):
            cross = window_bank[left] @ window_bank[right].T
        if not np.isfinite(cross).all() or abs(cross).max() > 1 + 1e-10:
            raise ValueError("Invalid aperture-window cosine")
        out[name] = {"mean_cosine": float(cross.mean()),
                     "rms_cosine": float(np.sqrt(np.mean(cross**2)))}
    bounds = [(float(a[f].min() - width/2), float(b[f].max() + width/2)) for f in folds]
    span = max(0., min(v[1] for v in bounds) - max(v[0] for v in bounds))
    return {**out, "support_per_fold_dwell_fraction": bounds, "intersection_dwell_fraction": span,
            "shared_fraction_per_fold": [span / (hi - lo) for lo, hi in bounds]}


def phase_splits(y, refs, times, k, dwell, f0, folds):
    return {"geometry": split_fit(y, refs, times, np.exp(1j * k), folds, dwell),
            "same_hz": split_fit(y, refs, times, np.exp(2j * np.pi * f0 * times[:, None])
                                 * np.ones_like(k), folds, dwell)}


def hz(k, times):
    return float((k[-1, 0] - k[0, 0]) / (2 * np.pi * (times[-1] - times[0])))


def array_checks(replay, dates):
    results = {}
    f0 = None
    for day, manifest in dates.items():
        path = replay / f"{day}.npz"
        verify(path, manifest["npz_sha256"])
        with np.load(path, allow_pickle=False) as d:
            s = complex_shift(d["adjacent_shift"], d["spacing"])
            y, refs = s[:, :N], s[:, -32:]
            t, looks = d["adjacent_times"], d["look_times"]
            k = d["adjacent_along"][:, :N] * HEIGHT / LAMBDA
            coords = d["east_north"]
            power = d["power"][:N]
        dwell = 2 * (looks[-1] - looks[0])
        frequency = hz(k, t)
        if f0 is None:
            f0 = frequency
        variants = {
            "locked": (.25, refs, True), "ordinary": (1., refs, True),
            "shrink_50": (.50, refs, True), "shrink_75": (.75, refs, True),
            "even_angles": (.25, refs[:, ::2], True),
            "odd_angles": (.25, refs[:, 1::2], True),
            "no_median_fixed_covariance": (.25, refs, False),
        }
        scores = {name: rank_set(y, np.exp(1j*k), power, r, shrink, med)
                  for name, (shrink, r, med) in variants.items()}
        splits = {}
        pairs = np.column_stack((np.arange(192), np.arange(1, 193)))
        for name, folds in (("half", (slice(0, 96), slice(96, 192))),
                            ("gapped", (slice(0, 48), slice(144, 192)))):
            splits[name] = {**phase_splits(y, refs, t, k, dwell, f0, folds),
                            "nominal_overlap": support_check(dwell, looks, pairs, folds, .5)}
        _, ref_error = reference_residual(y, refs)
        eigen_power = linalg.svdvals(centered(ref_error)) ** 2
        exact_tone = .0001 * (1 + 1j)
        common = (np.median(refs.real, axis=1) + 1j * np.median(refs.imag, axis=1))[:, None]
        injection = common + .0002 * (1 - 1j) + t[:, None] / dwell * .0001 + exact_tone * np.exp(1j*k)
        check = split_fit(injection, refs, t, np.exp(1j*k),
                          (slice(0, 96), slice(96, 192)), dwell)
        assert check["target_diagnostic"]
        assert np.allclose(check["tone_magnitude_m"], abs(exact_tone), rtol=1e-9)
        assert np.max(np.abs(check["phase_deg"])) < 1e-8
        results[day] = {"dwell_s": dwell, "geometry_hz": frequency, "transfer_hz": f0,
                        "phase_span_rad": float(np.ptp(k[:, 0])),
                        "scores": scores, "splits": splits,
                        "reference_distance_m": distances(coords[:N], coords[-32:]),
                        "covariance_first_mode_energy_fraction": float(eigen_power[0]/eigen_power.sum()),
                        "covariance_effective_rank": float(eigen_power.sum()**2 / sum(eigen_power**2)),
                        "exact_injection": check}
    return results


def native_measure(measure, model, times, blocks, group=None, width=.5):
    _, spacing, coarse, fine, look, power = model
    if group is not None:
        coarse = tuple(v[group] for v in coarse)
        fine = tuple(v[group] for v in fine)
        power = power[group]
    rows = []
    for block in blocks:
        previous = None
        for t in times[block]:
            image = look(t) if width == .5 else look(t, width)
            state = fft.fft2(image[coarse], axes=(1, 2), workers=2), image[fine]
            if previous is not None:
                earlier, last = previous
                shift, quality, integer, _ = measure.pair(last, image, state[0], fine)
                rows.append(((earlier + t) / 2, shift, quality, integer))
            previous = t, state
    mid, shifts, quality, coarse_pixels = map(np.asarray, zip(*rows))
    info = {"median_registration_correlation": float(np.median(quality)),
            "max_absolute_coarse_px": int(np.abs(coarse_pixels).max())}
    return mid, complex_shift(shifts, spacing), power, info


def expanded_model(scene, iceye, points, measure):
    rc = scene.rpc(points)
    guard = np.array([148, 660] if iceye else [660, 148])
    lo = np.floor(rc.min(axis=0)).astype(int) - guard
    hi = np.ceil(rc.max(axis=0)).astype(int) + guard
    shape = tuple(fft.next_fast_len(int(v)) for v in hi - lo)
    image = scene.read(lo, shape)
    indices = np.floor(rc).astype(int) + 1 - lo
    if iceye:
        image = np.ascontiguousarray(image.T)
        indices = indices[:, ::-1]
    taper_az = measure.signal.windows.tukey(image.shape[0], .075)[:, None]
    if iceye:
        spectrum = fft.fft(image * taper_az.astype("f"), axis=0, workers=2)
        f = fft.fftfreq(image.shape[0])[:, None]
        times = np.where(abs(f) <= scene.fraction / 2, scene.T * (.5 + f / scene.fraction), np.nan)
        spacing = scene.spacing[::-1]
    else:
        taper_rg = measure.signal.windows.tukey(image.shape[1], .12)[None, :]
        spectrum = fft.fft2(image * (taper_az * taper_rg).astype("f"), workers=2)
        times, _, _ = measure.core.support(scene, shape)
        spacing = np.array([scene.g["col_sample_spacing"], scene.g["row_sample_spacing"]])
    times = np.nan_to_num(times, nan=-scene.T*2)

    def patches(rows, cols):
        return (indices[:, 0, None, None] + np.arange(-rows, rows)[None, :, None],
                indices[:, 1, None, None] + np.arange(-cols, cols)[None, None, :])

    def look(t, width=.5):
        relative = (times - t) / (scene.T * width / 2)
        weight = np.where(abs(relative) <= 1, .54 + .46 * np.cos(np.pi * relative), 0).astype("f")
        if iceye:
            return fft.ifft(spectrum * weight, axis=0, workers=2)
        return fft.ifft2(spectrum * weight, workers=2)

    fine = patches(12, 16)
    return rc, spacing, patches(64, 64), fine, look, np.median(abs(image[fine]) ** 2, axis=(1, 2))


def projection(scene, measure, king, model, iceye):
    core, geo = measure.core, measure.geo
    ground, raised = map(lambda z: geo.geographic(king[None], geo.PAVEMENT + z), (0., HEIGHT))
    bottom, top = scene.rpc(np.vstack((ground, raised)))

    def at_pavement(en):
        return scene.rpc(geo.geographic(en[None], geo.PAVEMENT))[0]

    mid = core.orbit(scene, [scene.T / 2])[0]
    xyz, up = core.ecef(ground)
    elevated, _ = core.ecef(raised)
    sight = mid - xyz[0]
    unit = sight / np.linalg.norm(sight)
    cos_inc = unit @ up[0]
    incidence = np.arccos(cos_inc)
    lat, lon = np.deg2rad(ground[0, :2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.cross(up[0], east)
    projected = HEIGHT * cos_inc / np.sin(incidence)**2 * (np.stack((east, north)) @ unit)
    inverse = optimize.root(lambda en: at_pavement(en) - top, king + projected,
                            options={"xtol": 1e-8})
    closure = float(np.linalg.norm(at_pavement(inverse.x) - top))
    if closure > 1e-5:
        raise RuntimeError(f"RPC inverse closure {closure} px")
    slip = inverse.x - king
    delta_pixel = top - bottom
    space = model[1]
    delta_az_rg = delta_pixel[::-1] if iceye else delta_pixel
    pixel_range_m = float(delta_az_rg[1] * space[1])
    orbit_range_m = float(np.linalg.norm(mid - elevated[0]) - np.linalg.norm(sight))
    return {
        "pavement_native_row_col": bottom.tolist(), "plus43_native_row_col": top.tolist(),
        "delta_native_row_col": delta_pixel.tolist(),
        "delta_az_range_grid_m": (delta_az_rg * space).tolist(),
        "native_range_increases_with_slant_range": bool(np.sign(pixel_range_m) == np.sign(orbit_range_m)),
        "rpc_pavement_equivalent_shift_en_m": slip.tolist(),
        "rpc_pavement_equivalent_length_m": float(np.linalg.norm(slip)),
        "los_first_order_shift_en_m": projected.tolist(),
        "rpc_minus_los_shift_en_m": (slip - projected).tolist(),
        "rpc_inverse_closure_px": closure, "local_incidence_deg": float(np.degrees(incidence)),
        "orbit_slant_range_delta_m": orbit_range_m,
    }


def overlap(rc, en, indexes, iceye):
    a = indexes[0]
    out = {}
    for name, b in zip(tuple(DIRECTIONS)[1:], indexes[1:]):
        # Compare the center footprints and count control footprints touching King.
        azrg = rc[:, ::-1] if iceye else rc
        d = np.abs(np.floor(azrg[a[0]]) - np.floor(azrg[b]))
        fraction = np.prod(np.maximum(0, 1 - d / [24, 32]), axis=1)
        dd = np.abs(np.floor(azrg[a, None]) - np.floor(azrg[b])[None, :])
        intersects = np.prod(np.maximum(0, 1 - dd / [24, 32]), axis=2) > 0
        out[name] = {"plan_separation_m": float(np.linalg.norm(en[a[0]] - en[b[0]])),
                     "mirror_center_overlap_fraction": float(fraction[0]),
                     "mirror_translations_overlapping_king_center": int(np.count_nonzero(fraction[1:])),
                     "shared_footprint_pairs_out_of_1089": int(np.count_nonzero(intersects))}
    return out


def slc_checks(day, manifest, evidence, data_dir, f0, npz):
    for row in manifest["slc_files"]:
        verify(data_dir / row["relative_path"], row["sha256"])
    sys.path.insert(0, str(evidence))
    measure = importlib.import_module("measure")
    geo, core = measure.geo, measure.core
    image, = [data_dir / row["relative_path"] for row in manifest["slc_files"]
              if row["relative_path"].endswith(".tif")]
    iceye = day == "20250602"
    scene = measure.ice.Iceye(image.parent) if iceye else core.Scene(image)
    king = np.array(geo.SITES["King"][:2])
    translations = np.vstack(([0, 0], geo.ring((8,16,24,32),8)))
    ring48, ring64 = (geo.ring((radius,), 32) for radius in (48, 64))
    long_times = np.linspace(.25, .75, 193) * scene.T

    try:
        # Archived projection coordinates preserve the exact FFT crop, while
        # measurements use King's patches and the reference ring only.
        with np.load(npz, allow_pickle=False) as archived:
            archived_rc_coordinates = archived["lat_lon_hae"]
            archived_signal = complex_shift(archived["adjacent_shift"], archived["spacing"])
        orig_indices = np.r_[0:N, len(archived_rc_coordinates)-32:len(archived_rc_coordinates)]
        original_model = measure.model_inputs(scene, iceye, archived_rc_coordinates)
        t, v, power, exact_info = native_measure(measure, original_model, long_times,
                                                (slice(None),), orig_indices)
        original_atom = np.exp(1j * core.steering(scene, t, archived_rc_coordinates[:N]) * HEIGHT / LAMBDA)
        exact = rank_set(v[:, :N], original_atom, power[:N], v[:, N:])
        exact_info["max_abs_track_delta_vs_archived_m"] = float(np.max(np.abs(v - archived_signal[:, orig_indices])))
        del original_model, v

        centers = [king * direction for direction in DIRECTIONS.values()]
        candidates = np.vstack([translations + center for center in centers])
        plan = np.vstack((candidates, ring48, ring64))
        stride = len(plan)
        group = [np.arange(N) + i*N for i in range(len(centers))]
        points = np.vstack([geo.geographic(plan, geo.PAVEMENT + height) for height in (0., HEIGHT)])
        model = expanded_model(scene, iceye, points, measure)
        projection_summary = projection(scene, measure, king, model, iceye)
        t, full, power, full_info = native_measure(measure, model, long_times, (slice(None),))
        model_k = core.steering(scene, t, points) * HEIGHT / LAMBDA
        short_times = np.r_[np.linspace(3/16, 5/16, 49), np.linspace(11/16, 13/16, 49)] * scene.T
        t_short, short, _, short_info = native_measure(measure, model, short_times,
                                                       (slice(0, 49), slice(49, 98)), width=.25)
        short_k = core.steering(scene, t_short, points) * HEIGHT / LAMBDA
        levels = {}
        for level, name in enumerate(("pavement", "plus43")):
            origin = level * stride
            i48 = np.arange(stride - 64, stride - 32) + origin
            i64 = i48 + 32
            locations = {}
            for idx, label in zip(group, DIRECTIONS):
                ids = idx + origin
                atom = np.exp(1j * model_k[:, ids])
                locations[label] = {
                    "ring48": rank_set(full[:, ids], atom, power[ids], full[:, i48]),
                    "ring64": rank_set(full[:, ids], atom, power[ids], full[:, i64]),
                    "ring48_pavement": rank_set(full[:, ids], atom, power[ids],
                                                full[:, i48 - origin]),
                    "disjoint": phase_splits(short[:, ids], short[:, i48], t_short,
                                             short_k[:, ids], scene.T, f0,
                                             (slice(0, 48), slice(48, 96))),
                }
            levels[name] = {
                "locations": locations,
                "mirror_patch_overlap": overlap(model[0], np.vstack((plan, plan)),
                                                 [i + origin for i in group], iceye),
            }
        return {"dwell_s": scene.T, "transfer_hz": f0, "projection": projection_summary,
                "exact_crop_pavement": {"scores": exact, **exact_info},
                "full_look_measurement": full_info, "disjoint_measurement": short_info,
                "disjoint_support_dwell_fraction": [[1/16, 7/16], [9/16, 15/16]],
                "levels": levels}
    finally:
        scene.f.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE.parent / "replay", help="Public tools/replay directory")
    parser.add_argument("--data", type=Path, help="Root of the three public native SLCs and metadata")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("mode", choices=("npz", "slc", "both"))
    options = parser.parse_args()
    manifest = frozen_manifest()
    evidence = options.evidence.resolve()
    replay = evidence
    options.out.mkdir(parents=True, exist_ok=True)
    numeric = options.out / "king_npz.json"
    if options.mode in ("npz", "both"):
        for name, expected in manifest["evidence_sha256"].items():
            verify(evidence / name, expected)
        receipt = array_checks(replay, manifest["dates"])
        write(numeric, receipt)
    if options.mode in ("slc", "both"):
        if options.data is None:
            parser.error("slc and both require --data")
        for name, expected in manifest["evidence_sha256"].items():
            verify(evidence / name, expected)
        day0 = next(iter(manifest["dates"]))
        first = replay / f"{day0}.npz"
        verify(first, manifest["dates"][day0]["npz_sha256"])
        with np.load(first, allow_pickle=False) as d:
            f0 = hz(d["adjacent_along"][:, :1] * HEIGHT / LAMBDA, d["adjacent_times"])
        for day, identity in manifest["dates"].items():
            print(f"Measuring {day}", flush=True)
            npz = replay / f"{day}.npz"
            verify(npz, identity["npz_sha256"])
            row = slc_checks(day, identity, evidence, options.data, f0, npz)
            write(options.out / f"king_slc_{day}.json", row)
            print(f"Saved {day}", flush=True)


if __name__ == "__main__":
    main()
