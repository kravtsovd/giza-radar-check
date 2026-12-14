"""Compare hypothetical missing mass with the published Khafre directional counts.

The drawings do not supply measured cavity geometry. No fit to choose the
hypothesis, discovery probability, confidence region or bound on missing mass.
Design https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831
Additional tests https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686413780
Reference bearings https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686493038
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np
from scipy.special import ndtr
from zed_geometry import APP, PLAN, rounded
from muon_grid import cells, PAPER
from muon_scatter import NOTE, sigma
from alvarez_directions import ray_enu

PROTOCOL = [
    PLAN,
    "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686413780",
    "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686493038",
]
PROP = "https://alvarezphysicsmemos.lbl.gov/physics_pdfs/APM541-550.pdf#page=59"
SIDE = 215.3 / 2
BATTER = 1 / np.tan(np.radians(53 + 10 / 60))
POWER = 2.1
TOP = 136.4
TAGS = ["raw", "scale", "north", "xy", "quad", "rows"]
BASE = [
    "137_movie",
    "137_half_width",
    "137_h20_base",
    "137_h20_scaled_base",
    "137_h20_mid",
    "137_h20_scaled_mid",
    "137_h20_top",
    "137_h20_scaled_top",
]
HISTORIC = ["l30h", "l30h2", "l30a", "l100h"]


# point detector at observed EN, ray tracing uses the paper's polar axis, not two independent tangent angles.
@lru_cache(None)
def rays(q):
    grid = 45 + (np.arange(30 * q) + 0.5) * (3 / q)
    a = np.deg2rad(grid)
    c, s = np.cos(a), np.sin(a)
    up = s[:, None] * s
    e = -s[:, None] * c
    n = np.broadcast_to(c[:, None], up.shape)
    if q % 2:
        i = q // 2
        for r in [1, 10, 29]:
            for col in [2, 12, 28]:
                assert np.allclose(
                    ray_enu(45 + 3 * r + 1.5, 45 + 3 * col + 1.5),
                    [v[r * q + i, col * q + i] for v in (e, n, up)],
                )
    return e / up, n / up, up, s, grid


def path(q, det):
    ex, ny, up, *_ = rays(q)
    z = np.full_like(ex, TOP - det[2])
    for slope, off in zip([ex, ny], det[:2]):
        for s in (1, -1):
            a = BATTER + s * slope
            edge = SIDE - BATTER * det[2] - s * off
            z = np.minimum(z, edge / np.where(a > 0, a, 1.0e-14))
    assert z.min() > 30
    return z


def span(dir, coord, center, width):
    offset = center - coord
    den = np.where(abs(dir) < 1.0e-13, 1.0e-13, dir)
    d = offset / den
    h = width / 2 / abs(den)
    a, b = d - h, d + h
    if (abs(dir) < 1.0e-13).any():
        valid = abs(offset) <= width / 2
        a = np.where(abs(dir) < 1.0e-13, np.where(valid, -1.0e12, 1.0e12), a)
        b = np.where(abs(dir) < 1.0e-13, np.where(valid, 1.0e12, -1.0e12), b)
    return a, b


def band_integral(z, start, end, stories, air):
    if not stories:
        return (z - start) * air
    height = (end - start) / stories
    a = (z - start) / height
    i = np.floor(a)
    pos = np.clip((a - i) - (1 - air) / 2, 0, air)
    return (i * air + pos) * height


def heights(q, det, translation, boxes, phi, stories, air):
    """Trace an exact vertical interval through each extruded box. Last box is middle."""
    ex, ny = rays(q)[:2]
    a = np.radians(phi)[:, None, None]
    co, si = np.cos(a), np.sin(a)
    ux, uy = co * ex + si * ny, -si * ex + co * ny
    ox, oy, oz = np.asarray(det) - translation
    mx, my = ox * co + oy * si, -ox * si + oy * co
    limit = path(q, det)
    tot = np.zeros_like(ux)
    for x, y, b, t, w, d in boxes:
        lo, hi = b - oz, t - oz
        p1, p2 = span(ux, mx, x, w)
        q1, q2 = span(uy, my, y, d)
        near = np.maximum(max(0.0, lo), np.maximum(p1, q1))
        far = np.minimum(np.minimum(limit, hi), np.minimum(p2, q2))
        # Disjoint boxes. Never count imaginary intersections behind the detector.
        assert t > b
        far = np.maximum(near, far)
        v = band_integral(far, lo, hi, stories, air) - band_integral(near, lo, hi, stories, air)
        v = np.where(far > near, v, 0)
        assert v.min() > -1.0e-11 and v.max() < (hi - lo) * air + 1.0e-8
        tot += v
    assert np.max(tot / limit) < 0.99
    return v, tot, limit


# approximate projected-level scattering, integrate kernels to actual output bin edges.
def response(source, sigma_deg):
    boundaries = 45.0 + 3 * np.arange(31)
    scale = np.asarray(sigma_deg)[..., None, None]
    x = boundaries - source[:, None]
    return np.diff(ndtr(x / scale), axis=-1)


@lru_cache(14)
def filters(q, which):
    s, grid = rays(q)[3:]
    if isinstance(which, (float, int)):
        values = np.array([which], float)
        independent = True
    else:
        independent = not which.endswith("2")
        dist = 100 if "100" in which else 30
        cut = 4 if "h" in which else 0
        values = sigma(dist, cut, True, n=16)
    if not values.min() > 0:
        raise ValueError(which)
    y = response(grid, values)
    # At fixed polar angle, length per azimuth radian is sin(theta) on the unit sphere.
    if independent:
        x = np.zeros((len(s), len(grid), 30))
        for v in values:
            x += response(grid, v / s)
        yield_data = [(y.mean(axis=0), x / len(values))]
    else:
        yield_data = [(row / len(values), response(grid, v / s)) for row, v in zip(y, values)]
    return yield_data


def mm(A, B):
    # Accelerate can leave floating flags on a finite dot product. Validate the result, and compare to scalar sums in test().
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        value = np.matmul(A, B)
    assert np.isfinite(value).all()
    return value


def integrate(x, q, which):
    if which == 0:
        return x.reshape(len(x), 30, q, 30, q).sum(axis=(2, 4))
    y = np.zeros((len(x), 30, 30))
    # Column reduction inside each row uses its local polar scale.
    for ht, hw in filters(q, which):
        r = mm(x.transpose(1, 0, 2), hw).transpose(1, 0, 2)
        y += mm(ht.T, r)
    return y


def fractional(v, L, q, which, weighting="flux", p=POWER, hardening=0.0):
    """Power-law transfer of vertical thickness deficits to fractional changes."""
    up, s = rays(q)[2:4]
    if weighting == "flux":
        w = up**2 * ((L + hardening * up) / up) ** (-p) * s[:, None]
    elif weighting == "area":
        w = np.broadcast_to(s[:, None], up.shape)
    else:
        raise ValueError(weighting)
    over = np.expm1(-p * np.log1p(-v / (L + hardening * up)))
    y = integrate(over * w, q, which)
    d = integrate(w[None, :, :], q, which)
    assert (d > 0).all()
    return y / d


def basis(c, kind):
    s = np.sqrt(c["b"])
    e, n = c["e"], c["n"]
    if kind == "raw":
        return np.zeros((len(s), 0))
    if kind == "rows":
        U = (c["row"][:, None] == np.unique(c["row"])).astype(float)
    else:
        X = [np.ones_like(n)]
        if kind != "scale":
            X.append(n)
        if kind in ["xy", "quad"]:
            X.append(e)
        if kind == "quad":
            X.extend([e * e, e * n, n * n])
        U = np.column_stack(X)
    A = s[:, None] * U
    assert np.linalg.matrix_rank(A) == A.shape[1]
    return np.linalg.qr(A)[0]


def residual(x, U):
    return x - mm(mm(x, U), U.T)


def dataset(src, mode="main", alternative=False):
    mat = list(cells(src).values())
    key = {"main": "zen", "interior": "far", "part": "near"}[mode]
    sel = [v for v in mat if v[key] <= 35]
    assert mode != "main" or len(sel) == 432
    x = {
        key: np.array([v[k] for v in sel])
        for key, k in [("b", "b"), ("seen", "n"), ("row", "i"), ("col", "j"), ("zen", "zen")]
    }
    ids = (x["row"], x["col"])
    sq = np.sqrt(x["b"])
    if alternative:
        x["seen"][(x["row"] == 19) & (x["col"] == 17)] = 1591
    x["r"] = (x["seen"] - x["b"]) / sq
    x["t40"] = np.array(
        [
            float(v["changed"] - v["real"]) if 14 <= v["i"] <= 16 and 5 <= v["j"] <= 9 else 0.0
            for v in sel
        ]
    )
    x["idx"] = ids
    e, n, u = rays(1)[:3]
    x["e"] = (e * u)[ids]
    x["n"] = (n * u)[ids]
    x["nuisance"] = {k: basis(x, k) for k in TAGS}
    x["norms"] = {k: float(np.linalg.norm(residual(x["t40"], U))) for k, U in x["nuisance"].items()}
    return x


# report amplitudes relative to the externally specified pattern, never fit away the signal from only the null.
def compare(y, c, indices=TAGS):
    y = y[:, c["row"], c["col"]]
    t = np.sqrt(c["b"]) * y
    z = {}
    for k in indices:
        U = c["nuisance"][k]
        r = residual(c["r"], U)
        s = residual(t, U)
        energy = np.einsum("ij,ij->i", s, s)
        cross = mm(s, r)
        norm = energy**0.5
        identifiable = norm > 1.0e-7
        gain = np.where(identifiable, 2 * cross - energy, 0)
        amp = np.divide(cross, energy, out=np.zeros_like(energy), where=identifiable)
        assert np.array_equal((amp > 0.5), gain > 0)
        z[k] = dict(
            norm=norm, ratio=norm / c["norms"][k], improvement=gain, amp=amp, ok=identifiable
        )
    z["common"] = dict(
        raw_excess=mm(y, c["b"]),
        peak_excess=y.max(1),
        min_excess=y.min(1),
        bins_over_5pct=(y > 0.05).sum(1),
        bins_over_10pct=(y > 0.10).sum(1),
        obsminusmodel=mm(c["seen"] - c["b"], (y > 0.05).T),
        predicted_high=mm(y * (y > 0.05), c["b"]),
    )
    return z


def at(scores, i, which=("north", "quad")):
    def one(z):
        return dict(
            norm=z["norm"][i],
            ratio=z["ratio"][i],
            improvement=z["improvement"][i],
            amp=z["amp"][i] if z["ok"][i] else None,
        )

    return {
        **{k: x[i] for k, x in scores["common"].items()},
        **{key: one(scores[key]) for key in which},
    }


def stats(r, angles, exact=False):
    def summary(x, ok):
        if not ok.any():
            return None
        valid = x[ok]
        return [valid.min(), np.median(valid), valid.max()]

    report = {}
    for name, x in r.items():
        if name == "common":
            continue
        good = x["ok"]
        ref = good & (x["ratio"] >= 1.0)
        row = dict(
            tested=int(good.sum()),
            at_least_control=int(ref.sum()),
            better=int(sum(good & (x["improvement"] > 0))),
            better_if_at_least_control=int((ref & (x["improvement"] > 0)).sum()),
            amplitude=summary(x["amp"], good),
            amplitude_at_least_control=summary(x["amp"], ref),
            ratio=summary(x["ratio"], np.ones(len(good), bool)),
            gain=summary(x["improvement"], good),
        )
        if exact:
            row.update(
                best_gain_angle_deg=angles[np.argmax(np.where(good, x["improvement"], -np.inf))]
                if good.any()
                else None,
                max_amplitude_over_control_angle=angles[np.argmax(np.where(ref, x["amp"], -np.inf))]
                if ref.any()
                else None,
            )
        report[name] = row
    return report


def bundles(v, L, q, widths, which="flux", p=POWER, hardening=0):
    out = {}
    for width in widths:
        out[str(width)] = fractional(v, L, q, width, which, p, hardening)
    return out


def model(
    boxes,
    angles,
    det=APP,
    translation=(0.0, 0.0, 0.0),
    q=3,
    widths=(2,),
    stories=5,
    air=0.7,
    which="flux",
    power=POWER,
    hardening=0.0,
    batch=12,
):
    if len(boxes) > 1:
        delta = (
            np.abs(boxes[:, None, :2] - boxes[None, :, :2])
            - (boxes[:, None, 4:] + boxes[None, :, 4:]) / 2
        )
        assert np.all(np.any(delta >= 0, axis=-1) | np.eye(len(boxes), dtype=bool))
    out = []
    for start in range(0, len(angles), batch):
        phi = angles[start : start + batch]
        v, tot, L = heights(q, det, translation, boxes, phi, stories, air)
        out.append(bundles(np.concatenate((v, tot)), L, q, widths, which, power, hardening))
    results = {}
    for k in out[0]:
        m = [np.split(entry[k], 2) for entry in out]
        results[k] = {
            key: np.concatenate([r[i] for r in m]) for i, key in enumerate(["middle", "five"])
        }
    return results


def align(q, d):
    """Calibration only. The sign here is given by the simulated dense chamber."""
    row, col = d["idx"]
    patch = (row >= 14) & (row <= 16) & (col >= 5) & (col <= 9)
    shape = d["t40"]
    x = d["seen"]
    b = d["b"]
    true = d["r"]
    core = shape[patch]
    variants = []
    for name, (length, depth, height) in [
        ("note", (33 * 0.3048, 17 * 0.3048, 18 * 0.3048)),
        ("survey", (10.47, 5.24, 5.84)),
    ]:
        for north in (0.0, 2.0):
            for anchor in ("center", "floor"):
                z = 40.0 - (height / 2 if anchor == "center" else 0.0)
                unit = np.array([[0.0, north, z, z + height, length, depth]])
                v, _, L = heights(q, APP, (0.0, 0.0, 0.0), unit, np.array([0.0]), 0, 1.0)
                for width in (0, 1, 2, 3, "l30h"):

                    def project(sign):
                        return fractional(v * sign, L, q, width)[0][d["idx"]]

                    y = project(-1.0)
                    deficit = -b * y
                    f = np.sqrt(b * (1 + y))
                    shifted = (x - b * (1 + y)) / f
                    sim = shifted - true
                    ahat = sim[patch] @ core / (core @ core)
                    cos = core @ sim[patch] / (np.linalg.norm(sim[patch]) * np.linalg.norm(core))
                    ctrl = project(1.0) * np.sqrt(b)
                    variants.append(
                        dict(
                            size=name,
                            north=north,
                            anchor=anchor,
                            blur=width,
                            central_15_removed=deficit[patch].sum(),
                            central_15_extra_if_air=(ctrl * np.sqrt(b))[patch].sum(),
                            whole_removed=deficit.sum(),
                            max=shifted.max(),
                            above_3=int((shifted[patch] > 3).sum()),
                            peak_row=int(row[sim.argmax()]),
                            peak_col=int(col[sim.argmax()]),
                            cosine_to_control=cos,
                            amplitude_to_control=ahat,
                            central_values=sim[patch],
                            rms_error=np.mean((sim[patch] - core) ** 2) ** 0.5,
                        )
                    )
    return variants


def setup(d):
    return dict(
        plan=PROTOCOL,
        source=PAPER,
        proposal=PROP,
        scattering=NOTE,
        bins=len(d["r"]),
        measured=int(d["seen"].sum()),
        background=int(d["b"].sum()),
        norms_injection=d["norms"],
        norms_actual={k: np.linalg.norm(residual(d["r"], U)) for k, U in d["nuisance"].items()},
        binned_fit="For each nuisance basis compare squared errors to zero and unit template. Ratio is its Euclidean norm after projection divided by the matching norm of the difference of printed panels. Negative improvement favors zero. All triplets are minimum, median and maximum over tested angles, no probabilities.",
        angle="Local +x measured counterclockwise from east. -x north is 270 degrees. Direction choices are for sensitivity, not independent trials.",
        geometry="North polar axis. 215.3 m square with 53 degrees 10 minutes face angle and 136.4 m truncation. No individual layers of casing, near-detector cavities or compensating material. Depths are vertical from the detector.",
        transfer="Angular midpoints weighted by solid angle, cos(zenith)^2 and total path^(-2.1). Fractional change is smoothed before multiplying by the published fitted counts. Kernels integrated to output angle boundaries. Local spherical metric approximation uses sin(theta) at each source row. A 0-degree kernel is still integrated over the bin.",
    )


def inputs(a):
    m = json.loads(a.coverage.read_text())["movie"]
    t = json.loads(a.tie.read_text())["results_by_assumed_rise_m"]

    def shift(k):
        return t[k.split("_")[0]]["if_tip_is_true_lower_entrance_shift_en_z_m"]

    return {k: (np.asarray(r["layout"]), shift(k)) for k, r in m.items()}


def write(path, v):
    tmp = path.with_suffix(".pending")
    tmp.write_text(
        json.dumps(rounded(v), sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    tmp.replace(path)


def full(a, d):
    A = np.arange(0, 360, a.step, dtype=float)
    assert 270 in A
    rows = {}
    for k, (b, t) in inputs(a).items():
        broad = k in ("137_movie", "137_h20_scaled_base")
        if a.quick and not broad:
            continue
        stamp = time.monotonic()
        y = model(b, A, q=a.q, widths=(0, 2, 3))
        data = {}
        for w, pred in y.items():
            for obj, x in pred.items():
                c = compare(x, d)
                e = stats(c, A, True)
                if w == "2":
                    e["entry_side"] = at(c, list(A).index(270.0))
                    if broad:
                        e["trace"] = [
                            [
                                theta,
                                c["north"]["ratio"][i],
                                c["north"]["amp"][i] if c["north"]["ok"][i] else None,
                                c["north"]["improvement"][i],
                                c["common"]["raw_excess"][i],
                            ]
                            for i, theta in enumerate(A)
                        ]
                data[w + "_" + obj] = e
        rows[k] = data
        print("evaluated", k, round(time.monotonic() - stamp, 2), flush=True)
    res = dict(
        **setup(d),
        subpixels_per_axis=a.q,
        step_deg=a.step,
        trace_columns=["angle", "norm_ratio", "amplitude", "gain_vs_zero", "raw_excess"],
        rows=rows,
    )
    write(a.out / "turns.json", res)


# alternative ties come from the drawing and independent passage geometry. The pale rooms play no role in the fit.
def targeted(a, d):
    rows = {}
    for k, (b, t) in inputs(a).items():
        if a.quick and k not in ("137_movie", "137_h20_scaled_base"):
            continue
        large = k in ("137_movie", "137_h20_scaled_base", "137_h20_base")
        for where, shift in [("base", [0.0, 0.0, 0.0]), ("tip", t)]:
            q = max(5, a.q)
            variants = [
                ("main", {}),
                ("six", dict(stories=6)),
                ("spread", dict(stories=0)),
                ("small", dict(air=0.2)),
                ("east13", dict(det=(13.5, 4.0, 0.0))),
                ("lower", dict(det=(15.5, 4.0, -2.18))),
            ]
            if large:
                variants.extend(
                    [
                        ("area", dict(which="area")),
                        ("fiber", dict(power=2.0, hardening=4.0)),
                        ("small6", dict(air=0.2, stories=6)),
                        ("tenth", dict(air=0.10)),
                        ("east15_6", dict(det=(15.6, 4.0, 0.0))),
                        ("upper", dict(det=(15.5, 4.0, 2.7))),
                    ]
                )
            for name, kwargs in variants:
                widths = (0, 1, 2, 3, *HISTORIC) if name == "main" else (2,)
                angles = np.array([264.0, 270.0, 276.0]) if name == "main" else np.array([270.0])
                y = model(b, angles, translation=shift, widths=widths, q=q, **kwargs)
                for w, items in y.items():
                    for obj, maps in items.items():
                        c = compare(maps, d)
                        o = {}
                        for j, theta in enumerate(angles):
                            o[str(int(theta))] = at(c, j, ("raw", "north", "quad", "rows"))
                        rows["/".join([k, where, name, w, obj])] = o
        print("checked", k, flush=True)
    res = dict(
        **setup(d),
        subpixels_per_axis=q,
        labels="key = case / base or tip alignment / sensitivity / smoothing / middle or all. l30h is the separable 30 m hardened excess of Note 685. Suffix 2 uses common energy. l30a has zero cutoff. l100h places the anomaly further away. Small is 20% air, tenth is 10%. Fiber uses p=2 and adds 4 m equivalent range.",
        rows=rows,
    )
    write(a.out / "bearings.json", res)


def test(a, d):
    for q in [1, 3]:
        unit = inputs(a)["137_movie"][0]
        v, _, _ = heights(q, APP, (0.0, 0.0, 0.0), unit, np.array([0.0, 270.0]), 5, 0.7)
        slow = np.zeros((2, 30, 30))
        for ht, hw in filters(q, 2):
            slow += np.einsum("ti,atp,tpj->aij", ht, v, hw, optimize=False)
        assert np.allclose(slow, integrate(v, q, 2), rtol=1.0e-12, atol=1.0e-12)
        for U in d["nuisance"].values():
            alt = d["r"] - np.einsum("i,ij,kj->k", d["r"], U, U, optimize=False)
            assert np.allclose(residual(d["r"], U), alt, rtol=1.0e-13, atol=1.0e-13)
    a1 = np.array([[0.0, 0.0, 30.0, 50.0, 3.0, 3.0]])
    for stories in [0, 1, 5, 6]:
        v, total, _ = heights(
            1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), a1, np.array([0.0, 90.0]), stories, 0.7
        )
        assert np.allclose(total, v) and np.allclose(total[:, 14:16, 14:16], 14.0)
        assert np.allclose(total[0], total[1], atol=1.0e-13)
    grid = np.array([0.0, 90.0, 180.0, 270.0, 360.0])
    unit = inputs(a)["137_movie"][0]
    for w in (0, 2, "l30h"):
        for row in model(unit, grid, q=a.q, widths=[w])[str(w)].values():
            assert np.allclose(row[0], row[-1], atol=1.0e-13) and row.min() > -1.0e-9
        for q in [1, 3]:
            _, _, up, s, angles = rays(q)
            bary = np.ones((1,) + up.shape)
            r = fractional(bary * 8, 100 * bary[0], q, w)
            assert np.allclose(r, 0.92 ** (-2.1) - 1, atol=1.0e-12)
    print(
        "known vertical chords, 360-degree turns and constant-field transfer verified", flush=True
    )
    write(
        a.out / "forty.json",
        dict(**setup(d), subpixels_per_axis=max(7, a.q), control=align(max(7, a.q), d)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["coverage", "tie", "csv", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--stage", choices=["full", "target", "test", "all"], default="all")
    p.add_argument("--q", type=int, default=3)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d = dataset(a.csv)
    for stage, run in [("test", test), ("target", targeted), ("full", full)]:
        if a.stage in ("all", stage):
            run(a, d)
