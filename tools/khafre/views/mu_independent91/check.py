"""Independent fixed-orientation check of the Khafre conditional projection.

Specification: https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831
Inputs are the original middle-landmark estimate, entrance tie and historical
count transcription. This script does not import the code under review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root
from scipy.special import erf


ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "geometry": ROOT / "five_geom89" / "estimates.json",
    "tie": ROOT / "room_tie90" / "results.json",
    "counts": ROOT.parents[2] / "data/evidence/khafre/muons" / "directions.csv",
}
DETECTOR = np.array([15.5, 4.0, 0.0])
TAN35 = np.tan(np.deg2rad(35.0))
EDGES = 45.0 + 3.0 * np.arange(31)


def count_inputs():
    observed = np.zeros((30, 30))
    expected = np.zeros((30, 30))
    control = np.zeros((30, 30))
    with SOURCES["counts"].open(newline="") as stream:
        for row in csv.DictReader(stream):
            i, j = int(row["row"]), int(row["col"])
            observed[i, j] = int(row["observed"])
            expected[i, j] = int(row["predicted"])
            if 14 <= i <= 16 and 5 <= j <= 9:
                control[i, j] = int(row["chamber_illustration"]) - int(row["printed_deviation"])
    return observed, expected, control


def drawing_volume(tie_name):
    geom = json.loads(SOURCES["geometry"].read_text())["results_by_assumed_rise_m"]["137"]
    target = next(row["estimates_m"] for row in geom["zed_estimates"] if row["landmark"] == 5)
    tie = json.loads(SOURCES["tie"].read_text())["results_by_assumed_rise_m"]["137"]
    translate = tie["if_tip_is_true_lower_entrance_shift_en_z_m"] if tie_name == "tip" else [0, 0, 0]
    # At 270 degrees local +x points South and +y points East.
    center = np.array([target["y"], -target["x"], target["base_z"]]) + translate
    scale = 20.0 / (target["roof_z"] - target["base_z"])
    width = scale * np.array([target["footprint_y"], target["footprint_x"]])
    low, high = center[:2] - width / 2.0, center[:2] + width / 2.0
    story_centers = center[2] + 4.0 * (np.arange(5) + 0.5)
    air_layers = [(float(z - 1.4), float(z + 1.4)) for z in story_centers]
    return low, high, center[2], center[2] + 20.0, air_layers


def sky_angles(q, phase=0.5):
    step = 3.0 / q
    degree = EDGES[0] + (np.arange(30 * q) + phase) * step
    polar, azimuth = np.meshgrid(np.deg2rad(degree), np.deg2rad(degree), indexing="ij")
    # Use a frame in which angular azimuth zero means west and the polar axis points north.
    west = np.sin(polar) * np.cos(azimuth)
    up = np.sin(polar) * np.sin(azimuth)
    north = np.cos(polar)
    direction = np.stack([-west, north, up], axis=-1)
    return degree, direction, np.sin(polar)


def path_segments(direction, rect, detector, side=215.3, top=136.4, face=53 + 10 / 60):
    # Intersect four planar sides in normalized slant length. Trace each air box individually.
    batter = 1 / np.tan(np.deg2rad(face))
    normals = np.array([[1, 0, batter], [-1, 0, batter], [0, 1, batter], [0, -1, batter], [0, 0, 1]])
    limits = np.array([side / 2] * 4 + [top])
    diverge = np.einsum("...j,kj->...k", direction, normals)
    plane_dist = limits - normals @ detector
    to_plane = np.full_like(diverge, np.inf)
    np.divide(plane_dist, diverge, out=to_plane, where=diverge > 0)
    through = np.min(to_plane, axis=-1)
    trough, crest, _, _, air_layers = rect
    deficit = np.zeros_like(through)
    for a, b in air_layers:
        lo, hi = np.r_[trough, a], np.r_[crest, b]
        # No midpoint direction falls at exactly 90 degrees at the default phase.
        if np.any(np.abs(direction) < 1e-14):
            raise ValueError("This midpoint rule avoids directions parallel to an air-box face")
        start = (lo - detector) / direction
        finish = (hi - detector) / direction
        enter = np.maximum(0, np.max(np.minimum(start, finish), axis=-1))
        leave = np.minimum(through, np.min(np.maximum(start, finish), axis=-1))
        deficit += np.maximum(0, leave - enter)
    return through, deficit


def gaussian_intervals(center, width):
    scaled_edges = (EDGES - center[..., None]) / (np.sqrt(2.0) * width[..., None])
    return np.diff(0.5 * (1.0 + erf(scaled_edges)), axis=-1)


def blur(matrix, degree, polar_sine, q, sigma):
    if not sigma:
        return matrix.reshape(30, q, 30, q).sum(axis=(1, 3))
    row_grid = gaussian_intervals(degree, np.full_like(degree, sigma))
    column_grid = gaussian_intervals(degree[None, :], sigma / polar_sine[:, :1])
    return np.einsum("ki,kl,klj->ij", row_grid, matrix, column_grid, optimize=True)


def poisson_profile(observed, baseline, north):
    # Multiplicative normalization and gradient keep rates positive in both models.
    design = np.column_stack([np.ones_like(north), north])

    def model(params):
        return baseline * np.exp(design @ params)

    fit = root(lambda p: design.T @ (model(p) - observed), [0.0, 0.0],
               jac=lambda p: design.T @ (model(p)[:, None] * design))
    if not fit.success and np.linalg.norm(fit.fun) > 1e-7:
        raise RuntimeError(fit.message)
    rate = model(fit.x)
    return float(2.0 * np.sum(rate - observed + observed * np.log(observed / rate)))


def score(fractions, bins, sky, interior=False):
    observed, expected, control = bins
    take = sky[..., 2] >= np.cos(np.deg2rad(35.0))
    if interior:
        es, ns = np.meshgrid(np.sin(np.deg2rad(EDGES)), np.sin(np.deg2rad(EDGES)))
        corners = es * ns
        take &= np.minimum.reduce([corners[:-1, :-1], corners[1:, :-1], corners[:-1, 1:], corners[1:, 1:]]) >= np.cos(np.deg2rad(35.0))
    b, r = expected[take], observed[take] - expected[take]
    weights = np.sqrt(b)
    t, s = fractions[take] * weights, r / weights
    design = np.column_stack([weights, weights * sky[..., 1][take]])

    def perpendicular(x):
        fit = np.linalg.solve(design.T @ design, design.T @ x)
        return x - design @ fit

    rr, tt, tc = map(perpendicular, [s, t, control[take]])
    e, cross = tt @ tt, rr @ tt
    selected = fractions[take] > 0.05
    nothing = poisson_profile(observed[take], b, sky[..., 1][take])
    full = poisson_profile(observed[take], b * (1 + fractions[take]), sky[..., 1][take])
    return {
        "bins": int(take.sum()),
        "norm": float(np.sqrt(e)),
        "control_norm": float(np.linalg.norm(tc)),
        "norm_ratio": float(np.sqrt(e) / np.linalg.norm(tc)),
        "amplitude": float(cross / e),
        "gain": float(2.0 * cross - e),
        "poisson_deviance_gain": nothing - full,
        "expected_excess": float(b @ fractions[take]),
        "peak_fraction": float(fractions[take].max()),
        "bins_over_5_percent": int(selected.sum()),
        "excess_in_bins_over_5_percent": float(b[selected] @ fractions[take][selected]),
        "observed_minus_baseline_in_bins_over_5_percent": int(r[selected].sum()),
    }


def cone_volume(rect, detector):
    # Get the cone cross-sectional area against a rectangle by integrating chord lengths.
    low, high, floor, roof, air_layers = rect
    x1, y1 = low - detector[:2]
    x2, y2 = high - detector[:2]

    def cross_section(z):
        radius = max(0.0, z - detector[2]) * TAN35
        left, right = max(x1, -radius), min(x2, radius)
        if left >= right:
            return 0.0

        def chord(x):
            bound = np.sqrt(max(0.0, radius**2 - x**2))
            return max(0.0, min(y2, bound) - max(y1, -bound))

        breaks = [s * np.sqrt(radius**2 - y**2) for y in (y1, y2) if abs(y) < radius for s in (-1, 1)]
        return quad(chord, left, right, points=[x for x in breaks if left < x < right], epsabs=1e-7)[0]

    def volume(lo, hi):
        return quad(cross_section, lo, hi, epsabs=2e-4, limit=100)[0]

    full = (roof - floor) * np.prod(high - low)
    in_cone = volume(floor, roof)
    visible_air = sum(volume(a, b) for a, b in air_layers)
    return {
        "box_volume_m3": float(full),
        "fraction_visible": float(in_cone / full),
        "minimum_air_m3": float(max(0.0, in_cone - 0.30 * full)),
        "five_layers_air_in_cone_m3": visible_air,
        "fraction_of_air_in_cone": visible_air / (0.70 * full),
    }


def original_scattering_comparison():
    # Independent numerical integration of Gaussian escape from a uniformly filled bin.
    # Primary reference: LRL Note 685, pp. 1-2 and Table I, PDF pp. 49-50 and 54.
    x, wx = np.polynomial.legendre.leggauss(48)
    uq, wq = np.polynomial.legendre.leggauss(192)
    uq, wq = (uq + 1.0) / 2.0, wq / 2.0

    def retention(width, sigma, element_weights):
        q = width / (2.0 * np.sqrt(2.0) * np.atleast_1d(sigma)[:, None])
        acceptance = erf(q * (1.0 - x)) + erf(q * (1.0 + x))
        per_energy = 0.25 * np.sum(acceptance * wx, axis=1)
        return {
            "shared_energy": float(element_weights @ per_energy**2),
            "independent_energies": float((element_weights @ per_energy)**2),
        }

    predictions = []
    for rock, cut, printed in [(30, 4, [0.607, 0.789]), (30, 0, [0.524, 0.708]),
                               (100, 4, [0.555, 0.675]), (100, 0, [0.471, 0.668])]:
        eout = (50000 + 500 * cut) / uq**(1 / 3.1) - 50000
        source = eout + 500 * rock
        sigma = np.rad2deg(2.1 * np.sqrt(1 / eout - 1 / source))
        predictions.append({
            "distance": rock, "rock_threshold": cut, "printed": printed,
            "computed_3deg": retention(3, sigma, wq), "computed_6deg": retention(6, sigma, wq),
        })
    return {
        "note_685": predictions,
        "uniform_bin_2deg_gaussian": [retention(w, 2, np.ones(1)) for w in (3, 6)],
        "uniform_bin_3deg_gaussian": [retention(w, 3, np.ones(1)) for w in (3, 6)],
    }


def forecast(rect, q, bins, detector, sigma_values, phase=0.5, face=53 + 10 / 60, top=136.4,
             side=215.3, power=2.1, aperture=False, strict_cone=False):
    deg, rays, metric = sky_angles(q, phase)
    up = rays[..., 2]
    efficiency = up**2
    if aperture:
        # Geometric acceptance from Lynch Fig. 4, with centered planes and minimum gaps.
        east, north = np.moveaxis(np.abs(rays[..., :2] / up[..., None]), -1, 0)
        e_width = np.maximum(0, np.minimum(6 - east, 7.5 - 5 * east))
        n_width = np.maximum(0, 6 - 5 * north)
        efficiency = efficiency * e_width * n_width / 36.0
    transmission = np.zeros_like(up)
    signal = np.zeros_like(up)
    for point in np.atleast_2d(detector):
        thickness, void = path_segments(rays, rect, point, side=side, top=top, face=face)
        weight = thickness**(-power) * efficiency * metric
        transmission += weight
        signal += weight * np.expm1(-power * np.log1p(-void / thickness))
    if strict_cone:
        signal[up < np.cos(np.deg2rad(35.0))] = 0.0
    _, sky, _ = sky_angles(1)
    out = {}
    for sigma in sigma_values:
        fraction = blur(signal, deg, metric, q, sigma)
        denominator = blur(transmission, deg, metric, q, sigma)
        fraction = np.divide(fraction, denominator, where=denominator > 0, out=np.zeros_like(fraction))
        out[str(sigma)] = score(fraction, bins, sky, interior=strict_cone)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", default=[5, 9, 17], type=int, nargs="+")
    args = parser.parse_args()
    bins = count_inputs()
    cases = {}
    for alignment in ("base", "tip"):
        rect = drawing_volume(alignment)
        low, high, floor, roof, layers = rect
        # Sample the nominal 6 ft square with nine uniform subarea centers.
        # This sensitivity keeps direction-dependent clipping as a separate case.
        offset = 0.6096
        detector_samples = DETECTOR + [(e, n, 0.0) for e in (-offset, 0.0, offset) for n in (-offset, 0.0, offset)]
        cases[alignment] = {
            "box": [low.tolist(), high.tolist(), float(floor), float(roof)],
            "layers": layers,
            "volume": cone_volume(rect, DETECTOR),
            "orders": {q: forecast(rect, q, bins, DETECTOR, (0, 2, 3)) for q in args.orders},
            "negative_height": forecast(rect, max(args.orders), bins, np.array([15.5, 4.0, -2.18]), (2,)),
            "exact_137_triangle": forecast(
                rect, max(args.orders), bins, DETECTOR, (2,), side=215.0, top=137.0,
                face=np.rad2deg(np.arctan2(137.0, 215.0 / 2)),
            ),
            "phase_I_acceptance_approximation": forecast(rect, max(args.orders), bins, DETECTOR, (2,), aperture=True),
            "nine_point_detector_average_q9": forecast(rect, 9, bins, detector_samples, (2,)),
            "inside_cone_sources_and_whole_bins": forecast(rect, max(args.orders), bins, DETECTOR, (2,), strict_cone=True),
            "paper_exponent_2": forecast(rect, max(args.orders), bins, DETECTOR, (2,), power=2.0),
        }
    print(json.dumps({"cases": cases, "original_scattering_comparison": original_scattering_comparison(), "input_sha256": {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in SOURCES.items()
    }}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
