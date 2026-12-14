"""Registration and response sensitivity of a 20 m interpretation of a movie.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7687054311
Each test uses the same directional transcription as zed_counts.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
import time
import numpy as np
from scipy.optimize import minimize
import zed_counts as z
import zed_freedom as v
from zed_counts import mm

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7687054311"
SOURCES = [
    PLAN,
    "https://www.osti.gov/servlets/purl/4426923#page=4",
    "https://arxiv.org/pdf/1302.5622#page=19",
    "https://rombergintegrali.org/pdf/legon/Khaefre.pdf#page=8",
    "https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4688s",
]
DEG = np.pi / 180
PRIMARY = [
    "casing_base",
    "lower_mouth_tip",
    "north_face_crossing_plan_with_u0",
    "north_face_crossing_full",
    "central_dark_block_as_belzoni_roof",
]
TAG = "h20_scaled_base"
KIND = ("north", "quad")
FRACTION = 0.7


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(a, grid=False):
    data = json.loads(a.registrations.read_bytes())
    items = json.loads(a.coverage.read_bytes())["movie"]
    yaw = data["modeling_presets"]["surveyed_casing_yaw_deg"]
    for h, r in data["results_by_assumed_rise_m"].items():
        b = np.array(items[h + "_" + TAG]["layout"])[-1:]
        for t in r["registration_rows"]:
            if t["pre_reflect_model_y"]:
                continue
            yield h, t["case"], b, t["model_yaw_deg"], np.array(t["translation_e_n_u_m"]), t[
                "case"
            ] in PRIMARY
        for t in r["orientation_sweep_keeping_survey_crossing_fixed"]:
            dx = t["model_yaw_deg"] - yaw
            if abs(dx) < 0.001:
                continue
            yield h, "yaw_%+d" % round(dx), b, t["model_yaw_deg"], np.array(
                t["translation_e_n_u_m"]
            ), False
        if grid:
            for up in (-1, 0, 2, 4, 6, 9):
                for dist in (0, 2, 4, 6, 8):
                    for phi in range(0, 360, 30 if dist else 360):
                        delta = np.array([dist * np.cos(phi * DEG), dist * np.sin(phi * DEG), up])
                        yield h, "radial_%d_%03d_%+d" % (dist, phi, up), b, yaw, delta, False


# the roll and tilt refer to a drawing. Use only yaw here and keep the correlated translation of each registration.
def section(b, phi, delta, q, det):
    c, s = np.cos(phi * DEG), np.sin(phi * DEG)
    dx, dy, dz = np.array(det) - delta
    ex, ny, up, sn, grid = z.rays(q)
    x, y, lo, hi, w, l = b[0]
    L = z.path(q, det)
    a1, a2 = z.span(c * ex + s * ny, dx * c + dy * s, x, w)
    b1, b2 = z.span(-s * ex + c * ny, -dx * s + dy * c, y, l)
    near = np.maximum(np.maximum(a1, b1), max(0.0, lo - dz))
    far = np.minimum(np.minimum(a2, b2), np.minimum(L, hi - dz))
    length = np.maximum(0, far - near)
    assert np.allclose(length, z.heights(q, det, delta, b, np.array([phi]), 0, 1.0)[0][0])
    delta_angle = DEG * 3 / q
    scale = (delta_angle * 2 * np.sin(delta_angle / 2) * sn[:, None]) / up**3
    flux = up**2 * (L / up) ** (-z.POWER) * sn[:, None]
    return dict(cap=length, hi=far, path=L, scale=scale, flux=flux)


def fixed(a, d):
    out = []
    Y = []
    for h, name, b, phi, delta, test in rows(a, True):
        for wid in [1.0, 0.75, 0.5, 0.25] if test else [1.0]:
            box = b.copy()
            box[:, 4:] *= wid
            for n in (5, 6, 0):
                vv = z.heights(a.q, z.APP, delta, box, np.array([phi]), n, FRACTION)[0]
                m = z.fractional(vv, z.path(a.q, z.APP), a.q, 2)[0]
                Y.append(m)
                out.append(
                    dict(
                        rise=h,
                        name=name,
                        yaw=phi,
                        translation=delta.tolist(),
                        width=wid,
                        stories=n,
                        surveyed=test,
                        grid=name.startswith("radial_"),
                    )
                )
    s = z.compare(np.asarray(Y), d, KIND)
    for i, r in enumerate(out):
        r.update(z.at(s, i, KIND))
    info = {}
    for condition in ("grid", "surveyed", "yaw"):
        for h in ("137", "143.5"):
            for kind in KIND:
                for n in (5, 6, 0):
                    group = [
                        r
                        for r in out
                        if r["rise"] == h
                        and r["stories"] == n
                        and r["width"] == 1.0
                        and (
                            (not r["surveyed"] and not r["grid"])
                            if condition == "yaw"
                            else r[condition]
                        )
                    ]
                    strong = [r for r in group if r[kind]["ratio"] >= 1.0]
                    m = [r for r in group if r[kind]["improvement"] > 0.0]
                    info["/".join((condition, h, kind, str(n)))] = dict(
                        n=len(group),
                        better=len(m),
                        strong=len(strong),
                        better_if_strong=sum(r in strong for r in m),
                        smallest_size=min(r[kind]["ratio"] for r in group),
                        largest_amplitude_strong=max(
                            (r[kind]["amp"] for r in strong), default=None
                        ),
                        best_gain=max(r[kind]["improvement"] for r in group),
                    )
    return dict(
        rows=out,
        summary=info,
        interpretation="The term surveyed identifies a candidate alignment using existing points. No target has a surveyed location. Zero stories means a uniform density reduction.",
    )


# a zero-efficiency subray can hold air but produces no modeled counts. Its capacity is free. Each aperture point gets an independent pattern for the bound.
def prepare(b, phi, delta, q, telescope, level, d):
    ex, ny, up = z.rays(q)[:3]
    samples = (-0.6096, 0.0, 0.6096) if telescope else (0.0,)
    shape = up.shape
    parts = []
    flux_sum = np.zeros_like(up)
    cap_nominal = float((b[0, 3] - b[0, 2]) * b[0, 4] * b[0, 5])
    for ix in samples:
        for iy in samples:
            det = (z.APP[0] + ix, z.APP[1] + iy, level)
            g = section(b, phi, delta, q, det)
            mask = g["cap"] > 0.0
            if telescope:
                mask &= up >= np.cos(35 * DEG)
                for ht, hx in ((-4.5, 4.5), (-0.5, 3.0), (0.5, 3.0)):
                    g["flux"] *= (abs(ix + ex * (ht * 0.3048)) <= hx * 0.3048) & (
                        abs(iy + ny * (ht * 0.3048)) <= 3 * 0.3048
                    )
                mask &= g["flux"] > 0.0
            flux_sum += g["flux"]
            r = {k: w[mask] for k, w in g.items()}
            r["index"] = np.flatnonzero(mask)
            r["sector"] = np.full(len(r["cap"]), len(parts), dtype=np.int32)
            parts.append(r)
    s = {k: np.concatenate([item[k] for item in parts]) for k in parts[0]}
    s["n"] = len(parts)
    s["q"] = q
    s["shape"] = shape
    s["volume"] = cap_nominal
    s["den"] = z.integrate(flux_sum[None, :, :], q, 2)[0][d["idx"]]
    assert s["den"].min() > 0
    vol0 = np.bincount(s["sector"], weights=v.volume(s, s["cap"]), minlength=s["n"])
    s["represented"] = vol0
    s["required"] = np.maximum(0.0, np.minimum(vol0, cap_nominal) - (1 - FRACTION) * cap_nominal)
    return s


def projector(g, d, kind):
    U = d["nuisance"][kind]
    sqrt = np.sqrt(d["b"]) / g["den"]
    q = g["q"]
    ht, hw = z.filters(q, 2)[0]

    def forward(F):
        x = np.bincount(g["index"], weights=g["flux"] * F, minlength=np.prod(g["shape"])).reshape(
            g["shape"]
        )
        y = z.integrate(x[None, :, :], q, 2)[0][d["idx"]] * sqrt
        return z.residual(y, U)

    def backward(y):
        tile = np.zeros((30, 30))
        tile[d["idx"]] = sqrt * z.residual(y, U)
        t = mm(ht, tile)
        values = np.einsum("ij,ikj->ik", t, hw, optimize=False)
        return g["flux"] * values.ravel()[g["index"]]

    return forward, backward, z.residual(d["r"], U)


# dual feasibility, not optimizer success, certifies the lower bound. Negative bounds alone are inconclusive.
def solve(g, d, kind, maxiter, witness=None):
    forward, backward, r = projector(g, d, kind)
    idx = g["sector"]
    n = g["n"]
    cap = g["cap"]
    rho = 25.0 / g["volume"] / np.sqrt(n)
    rc = g["required"]

    def total(x):
        return np.bincount(idx, weights=x, minlength=n)

    def fun(xx, final=False):
        y = xx[: len(r)]
        lam = rho * xx[len(r) :]
        assert (lam >= 0).all()
        c = 2 * backward(y)
        x = v.vertex(g, c, lam[idx], 40 if final else 17)
        vol = total(v.volume(g, x))
        F = v.excess(g, x)
        base = float(np.sum(c * F) - np.sum(y * (2 * r + y)) + lam @ (rc - vol))
        fit = forward(F)
        assert np.isclose(np.sum(c * F), 2 * y @ fit, rtol=5.0e-10, atol=1.0e-8)
        if not final:
            return -base, np.r_[2 * (y + r - fit), (vol - rc) * rho]
        deriv = (
            c * z.POWER / g["path"] * (1 - x / g["path"]) ** (-1 - z.POWER)
            - lam[idx] * g["scale"] * (g["hi"] - x) ** 2
        )
        slope = np.where(c > 0, np.minimum(-x * deriv, (cap - x) * deriv), 0.0)
        assert (slope <= 1.0e-9).all() and (x[c <= 0] == cap[c <= 0]).all()
        lower = max(0.0, base + float(slope.sum())) - float(r @ r)
        lo = np.where((vol < rc)[idx], x, 0.0)
        hi = np.where((vol < rc)[idx], cap, x)
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            less = total(v.volume(g, mid)) < rc
            lo = np.where(less[idx], mid, lo)
            hi = np.where(less[idx], hi, mid)
        assert np.max(abs(total(v.volume(g, hi)) - rc)) < 1.0e-6
        t = forward(v.excess(g, hi))
        example = float(t @ (t - 2 * r))
        assert lower <= example + 1.0e-5
        return dict(
            lower=lower,
            example=example,
            gap=example - lower,
            discount=float(-slope.sum()),
            witness=xx.tolist(),
            factor=rho,
            points=n,
            rays=len(cap),
            box=g["volume"],
            visible=g["represented"].tolist(),
            required=rc.tolist(),
        )

    if witness is not None:
        return fun(np.array(witness), True)
    x0 = np.r_[-r, np.zeros(n)]
    opt = minimize(
        fun,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * len(r) + [(0, None)] * n,
        options={"maxiter": maxiter, "ftol": 1.0e-10, "maxcor": 12, "maxls": 45, "gtol": 1.0e-6},
    )
    return dict(**fun(opt.x, True), iterations=int(opt.nit), convergence=bool(opt.success))


def verify_model(a, d):
    b = np.array(json.loads(a.coverage.read_bytes())["movie"]["137_" + TAG]["layout"])[-1:]
    cache = json.loads(a.check.read_bytes())
    q = cache["sampling"]
    for case, shift in [
        ("base", np.zeros(3)),
        (
            "tip",
            np.array(
                json.loads(a.tie.read_bytes())["results_by_assumed_rise_m"]["137"][
                    "if_tip_is_true_lower_entrance_shift_en_z_m"
                ]
            ),
        ),
    ]:
        g = prepare(b, 270.0, shift, q, False, 0.0, d)
        for key in cache["rows"]["137_" + TAG + "/" + case + "/2"]:
            if key["fraction"] != FRACTION:
                continue
            scale = 25.0 / g["volume"]
            args = key["y"] + [key["lower"]["multiplier"] / scale]
            w = solve(g, d, key["nuisance"], 0, args)
            assert abs(w["lower"] - key["lower"]["lower_above_zero"]) < 1.0e-5
            assert abs(w["example"] - key["feasible"]["error_above_zero"]) < 1.0e-4
            print("matrix-free match", case, key["nuisance"], round(w["lower"], 5))


def variable(a, d):
    all_rows = {}
    previous = json.loads(a.out.read_bytes()) if a.out.exists() else {}
    if previous:
        assert previous["q"] == a.q and previous["inputs"] == pins(a)
        previous = previous["rows"]
        if not a.verify:
            all_rows.update(previous)
    for h, name, b, phi, delta, test in rows(a):
        if not test:
            continue
        for width in a.widths:
            box = b.copy()
            box[:, 4:] *= width
            for label, finite, level in [
                ("point", False, 0.0),
                ("trigger", True, 0.0),
                ("lower", True, -2.18),
            ]:
                if label not in a.aperture:
                    continue
                key = "/".join([h, name, format(width, "g"), label])
                start = time.monotonic()
                summary = {}
                if key in previous and not a.verify:
                    all_rows[key] = previous[key]
                    continue
                if a.pick and key not in a.pick:
                    continue
                if a.verify and key not in previous:
                    continue
                g = prepare(box, phi, delta, a.q, finite, level, d)
                for kind in KIND:
                    witness = previous[key][kind]["witness"] if a.verify else None
                    w = solve(g, d, kind, a.iters, witness)
                    if a.verify:
                        for k in ["example", "lower", "gap"]:
                            assert abs(w[k] - previous[key][kind][k]) < 1.0e-5
                    summary[kind] = w
                if summary:
                    all_rows[key] = summary
                    print(
                        key,
                        [(round(w["lower"], 3), round(w["gap"], 4)) for w in summary.values()],
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                    if not a.verify:
                        save(a, dict(rows=all_rows))
    if a.verify:
        assert len(all_rows) == len(previous) and len(all_rows) > 0
        print("verified", len(all_rows))


def pins(a):
    return {k: digest(getattr(a, k)) for k in ("coverage", "registrations", "csv", "tie", "check")}


def save(a, result):
    h = dict(
        plan=PLAN,
        sources=SOURCES,
        inputs=pins(a),
        q=a.q,
        stage=a.mode,
        fixed_interpretation="Zero air versus the specific material deficits. Positive improvement favors the proposed signal.",
        free_interpretation="A positive lower number rules out an improvement at the sampled angles for equi-weighted detector patches with separate arbitrary allocations. Their example is a point in that relaxed set. It is not required to be a single volume in physical space. Negative lower bounds alone do not suffice.",
    )
    v.store(a.out, {**h, **result})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("coverage", "registrations", "csv", "check", "tie", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--mode", choices=["fixed", "free", "control"], default="fixed")
    p.add_argument("--aperture", nargs="+", default=["point", "trigger", "lower"])
    p.add_argument("--q", type=int, default=3)
    p.add_argument("--iters", type=int, default=180)
    p.add_argument("--widths", nargs="+", type=float, default=[1.0])
    p.add_argument("--pick", nargs="+")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    d = z.dataset(a.csv)
    if a.mode == "control":
        verify_model(a, d)
    elif a.mode == "fixed":
        save(a, z.rounded(fixed(a, d)))
    else:
        variable(a, d)
