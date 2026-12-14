"""Independent finite-grid check of fixed Khafre dual certificates.

The public specification is issue #37, comment 7686657837. This program
does not optimize certificates and does not import the original implementation.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf


ROOT = Path(__file__).resolve().parent.parent
POWER = 2.1
DET = np.array([15.5, 4.0, 0.0])
EDGE = np.linspace(45.0, 135.0, 31)
COS35 = np.cos(np.deg2rad(35.0))


def json_file(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box(inputs, align):
    data = json_file(inputs.estimates)["results_by_assumed_rise_m"]["137"]["zed_estimates"]
    mid = next(item["estimates_m"] for item in data if item["landmark"] == 5)
    center = np.array([mid["y"], -mid["x"], mid["base_z"]])
    if align == "tip":
        row = json_file(inputs.tie)["results_by_assumed_rise_m"]["137"]
        center += row["if_tip_is_true_lower_entrance_shift_en_z_m"]
    scale = 20.0 / (mid["roof_z"] - mid["base_z"])
    half = np.array([mid["footprint_y"], mid["footprint_x"]]) * (scale / 2)
    return np.r_[center[:2] - half, center[2]], np.r_[center[:2] + half, center[2] + 20]


def unit_sky(main, along):
    polar, azimuth = np.meshgrid(np.deg2rad(main), np.deg2rad(along), indexing="ij")
    return np.stack([-np.sin(polar) * np.cos(azimuth), np.cos(polar), np.sin(polar) * np.sin(azimuth)], axis=-1)


def gaussian_edges(mean, sigma):
    t = (EDGE - mean[..., None]) / (np.sqrt(2) * np.asarray(sigma)[..., None])
    return 0.5 * np.diff(erf(t), axis=-1)


class AngularGrid:
    def __init__(self, q, bins_path, sigma=2.0):
        centers = (EDGE[:-1] + EDGE[1:]) / 2
        nominal = unit_sky(centers, centers)
        self.use = nominal[..., 2] >= COS35
        self.out_dir = nominal[self.use]
        observations = {}
        with bins_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (int(row["row"]), int(row["col"]))
                if key in observations:
                    raise ValueError("Repeated historical angular bin")
                observations[key] = (int(row["observed"]), int(row["predicted"]))
        obs, pred = np.array([observations[tuple(ij)] for ij in np.argwhere(self.use)]).T
        self.sqrtb = np.sqrt(pred)
        self.r = (obs - pred) / self.sqrtb
        delta = 3.0 / q
        degree = EDGE[0] + (np.arange(30 * q) + 0.5) * delta
        self.unit = unit_sky(degree, degree)
        self.sine = np.sin(np.deg2rad(degree))
        polar_left = np.deg2rad(degree - delta / 2)
        polar_right = np.deg2rad(degree + delta / 2)
        self.omega = np.deg2rad(delta) * (np.cos(polar_left) - np.cos(polar_right))
        self.row = gaussian_edges(degree, sigma)
        self.col = gaussian_edges(degree[None, :], sigma / self.sine[:, None])

    def forward(self, value):
        columns = np.sum(value[..., None] * self.col, axis=1)
        return np.einsum("ki,kj->ij", self.row, columns, optimize=False)[self.use]

    def reverse(self, values):
        patch = np.zeros((30, 30))
        patch[self.use] = values
        row_values = np.einsum("ki,ij->kj", self.row, patch, optimize=False)
        return np.sum(self.col * row_values[:, None, :], axis=2)

    def projector(self, nuisance):
        e, n = self.out_dir[:, :2].T
        basis = [np.ones(len(n)), n]
        if nuisance == "quad":
            basis += [e, e**2, n*e, n**2]
        B = self.sqrtb[:, None] * np.column_stack(basis)
        gram = np.einsum("ij,ik->jk", B, B, optimize=False)

        def remove(w):
            coefficients = np.linalg.solve(gram, np.einsum("ij,i->j", B, w, optimize=False))
            return w - np.einsum("ij,j->i", B, coefficients, optimize=False)

        return remove


@dataclass
class Chords:
    mask: np.ndarray
    alpha: np.ndarray
    cap: np.ndarray
    far: np.ndarray
    rock: np.ndarray
    flux: np.ndarray
    baseline: np.ndarray
    box_volume: float

    def length(self, signal):
        return -self.rock * np.expm1(-np.log1p(signal) / POWER)

    def excess(self, length):
        return np.expm1(-POWER * np.log1p(-length / self.rock))

    def volume(self, length):
        return self.alpha * length * (self.far**2 - self.far * length + length**2 / 3)

    def required(self, fill):
        return max(0.0, min(self.box_volume, self.volume(self.cap).sum()) - (1 - fill) * self.box_volume)


def chords(grid, bounds, detector, strict=False, trigger_offset=None):
    low, high = bounds
    dirs = grid.unit
    batter = 1.0 / np.tan(np.deg2rad(53 + 10 / 60))
    normals = np.array([[1, 0, batter], [-1, 0, batter], [0, 1, batter], [0, -1, batter], [0, 0, 1]])
    d = np.einsum("ijk,lk->ijl", dirs, normals, optimize=False)
    edge = np.r_[np.full(4, 215.3 / 2), 136.4] - normals @ detector
    limits = np.divide(edge, d, out=np.full_like(d, np.inf), where=d > 0)
    rock = limits.min(axis=2)
    sides_a = (low - detector) / dirs
    sides_b = (high - detector) / dirs
    begin = np.maximum(0, np.minimum(sides_a, sides_b).max(axis=2))
    end = np.minimum(rock, np.maximum(sides_a, sides_b).min(axis=2))
    good = end > begin
    if strict:
        good &= dirs[..., 2] >= COS35
    flux = dirs[..., 2]**2 * rock**(-POWER) * grid.sine[:, None]
    if trigger_offset is not None:
        # Tag source sub-rays by the centered rectangular trigger model in Lynch Fig. 4.
        # Heights are relative to the nominal 4.5 ft tracking midpoint.
        slopes = dirs[..., :2] / dirs[..., 2, None]
        for height, half_width in ((-4.5, (4.5, 3.0)), (-0.5, (3.0, 3.0)), (0.5, (3.0, 3.0))):
            hit = trigger_offset + height * 0.3048 * slopes
            flux *= np.all(np.abs(hit) <= np.array(half_width) * 0.3048, axis=2)
    return Chords(
        good, np.broadcast_to(grid.omega[:, None], begin.shape)[good],
        (end - begin)[good], end[good], rock[good], flux, grid.forward(flux), float(np.prod(high-low)),
    )


def scalar_dual(geom, c, lam, fill):
    """Lower-bound each convex scalar in fractional-signal coordinates."""
    maximum = geom.excess(geom.cap)

    def slope(F):
        v = geom.length(F)
        derivative = geom.rock / POWER * (1 + F) ** (-1 - 1 / POWER)
        return c - lam * geom.alpha * (geom.far - v)**2 * derivative

    left, right = np.zeros_like(maximum), maximum.copy()
    for _ in range(48):
        middle = (left + right) / 2
        down = slope(middle) < 0
        left, right = np.where(down, middle, left), np.where(down, right, middle)
    exact_end = np.where(slope(maximum) <= 0, maximum, (left + right) / 2)
    approx = np.where(slope(0.0) >= 0, 0.0, exact_end)
    length = geom.length(approx)
    value = c * approx - lam * geom.volume(length)
    tangent = slope(approx)
    discount = np.minimum(-tangent * approx, tangent * (maximum - approx))
    required = geom.required(fill)
    return float(np.sum(value + discount) + lam * required), length, float(required), float(discount.sum())


def feasible_example(grid, geom, length, required, r, project, denominator):
    capacity = geom.volume(length).sum()
    lo, hi = (length, geom.cap) if capacity < required else (np.zeros_like(length), length)
    amount = brentq(lambda step: geom.volume(lo + step * (hi - lo)).sum() - required, 0, 1)
    feasible = lo + np.nextafter(amount, 1.0) * (hi - lo)
    signal = np.zeros(geom.mask.shape)
    signal[geom.mask] = geom.flux[geom.mask] * geom.excess(feasible)
    t = project(grid.sqrtb * grid.forward(signal) / denominator)
    return float(np.sum(t * (t - 2 * r))), float(geom.volume(feasible).sum())


def check(grid, geoms, cert, primal=False):
    project = grid.projector(cert["nuisance"])
    y = np.asarray(cert["y"])
    r = project(grid.r)
    y_projected = project(y)
    denominator = sum(g.baseline for g in geoms)
    gradient = grid.reverse(2 * y_projected * grid.sqrtb / denominator)
    lam = float(cert["lower"]["multiplier"])
    assert lam >= 0
    absolute = -np.sum(y * (y + 2 * r))
    slack, required = 0.0, []
    for g in geoms:
        c = g.flux[g.mask] * gradient[g.mask]
        chunk, length, requirement, discount = scalar_dual(g, c, lam / len(geoms), cert["fraction"])
        absolute += chunk
        required.append(requirement)
        slack += discount
    baseline = float(r @ r)
    norm_y_squared = float(y @ y)
    # Scaling y and lambda together by a nonnegative k scales every scalar
    # infimum and its tangent correction by k. The only quadratic term is -k²|y|².
    linear = float(absolute + norm_y_squared)
    k = max(0.0, linear / (2 * norm_y_squared)) if norm_y_squared > 0 else 0.0
    info = {
        "lower_above_zero": float(max(0.0, absolute) - baseline),
        "rescaled_lower_above_zero": float(k * (linear - k * norm_y_squared) - baseline),
        "certificate_scale": k,
        "rounding_slope_discount": slack,
        "represented_m3": [float(g.volume(g.cap).sum()) for g in geoms],
        "required_m3": required,
        "rays": [int(g.mask.sum()) for g in geoms],
    }
    if primal:
        assert len(geoms) == 1
        info["feasible"], info["example_air_m3"] = feasible_example(
            grid, geoms[0], length, requirement, r, project, denominator
        )
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimates", type=Path, default=ROOT / "five_geom89" / "estimates.json")
    parser.add_argument("--tie", type=Path, default=ROOT / "room_tie90" / "results.json")
    parser.add_argument("--bins", type=Path, default=ROOT.parents[2] / "data/evidence/khafre/muons" / "directions.csv")
    parser.add_argument("--certificates", type=Path, nargs="+",
                        default=[ROOT.parents[2] / "data/evidence/khafre/muons" / f"shapes{q}.json" for q in (5, 9)])
    args = parser.parse_args()
    rows = []
    for fname in args.certificates:
        src = json_file(fname)
        assert sha(args.bins) == src["projection_sha256"]
        q = src["sampling"]
        grid = AngularGrid(q, args.bins)
        for align in ("base", "tip"):
            bounds = box(args, align)
            origin = chords(grid, bounds, DET)
            inside = chords(grid, bounds, DET, strict=True)
            apertures = []
            triggered = []
            for east in (-0.6096, 0, 0.6096):
                for north in (-0.6096, 0, 0.6096):
                    shifted = DET + [east, north, 0]
                    apertures.append(chords(grid, bounds, shifted))
                    triggered.append(chords(grid, bounds, shifted, strict=True, trigger_offset=[east, north]))
            cases = src["rows"][f"137_h20_scaled_base/{align}/2"]
            for cert in cases:
                if cert["fraction"] != 0.70:
                    continue
                point = check(grid, [origin], cert, primal=True)
                assert abs(point["lower_above_zero"] - cert["lower"]["lower_above_zero"]) < 5e-5
                assert abs(point["feasible"] - cert["feasible"]["error_above_zero"]) < 5e-5
                assert point["lower_above_zero"] <= point["feasible"] + 1e-7
                both = check(grid, triggered, cert)
                k = both["certificate_scale"]
                scaled = dict(cert, y=(k * np.asarray(cert["y"])).tolist(), lower={
                    "multiplier": k * cert["lower"]["multiplier"],
                })
                rescored = check(grid, triggered, scaled)
                assert abs(rescored["lower_above_zero"] - both["rescaled_lower_above_zero"]) < 1e-8
                rows.append({
                    "q": q, "alignment": align, "nuisance": cert["nuisance"],
                    "reference_lower": cert["lower"]["lower_above_zero"],
                    "reference_feasible": cert["feasible"]["error_above_zero"],
                    "point": point,
                    "outside_35deg_no_response": check(grid, [inside], cert),
                    "nine_point_aperture": check(grid, apertures, cert),
                    "nine_point_aperture_and_triggers_strict_35deg": both,
                })
    print(json.dumps({
        "input_sha256": {path.name: sha(path) for path in [args.estimates, args.tie, args.bins, *args.certificates]},
        "rows": rows,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
