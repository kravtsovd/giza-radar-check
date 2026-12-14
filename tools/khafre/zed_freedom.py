"""Can any arrangement of a prescribed air volume improve the directional fit?
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686657837

Each quadrature ray represents an independent solid-angle element. The test is
conditional on the finite projection matrix. It cannot certify the true geology.
"""
from __future__ import annotations
from pathlib import Path
import json, hashlib, argparse, time
import numpy as np
from scipy.optimize import minimize
import zed_counts as z
from zed_geometry import APP, rounded
from zed_counts import mm

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686657837"
TAG = "137_h20_scaled_base"


# allow air anywhere along each ray, including impossible disconnected rooms. At the same signal, upper air holds most volume.
def geometry(b, translation, q, det=APP):
    x, y, z0, z1, wx, wy = b[-1]
    e, n, u, s, grid = z.rays(q)
    PATH = z.path(q, det)
    # The entrance hypothesis has +x to the south and +y to the east.
    ox, oy, oz = np.asarray(det) - translation
    a, c = z.span(-n, -oy, x, wx)
    g, h = z.span(e, ox, y, wy)
    near = np.maximum(max(z0 - oz, 0.0), np.maximum(a, g))
    far = np.minimum(z1 - oz, np.minimum(c, np.minimum(h, PATH)))
    i, j = np.nonzero(far > near)
    assert len(i) > 0
    cell = np.radians(3 / q)
    solid = 2 * s[i] * np.sin(cell / 2) * cell
    scale = solid / u[i, j] ** 3
    cap = far[i, j] - near[i, j]
    assert np.allclose(
        cap, z.heights(q, det, translation, b[-1:], np.array([270]), 0, 1.0)[0][0, i, j]
    )
    return dict(
        i=i,
        j=j,
        q=q,
        path=PATH[i, j],
        full=PATH,
        hi=far[i, j],
        cap=cap,
        scale=scale,
        volume=float((z1 - z0) * wx * wy),
        det=det,
    )


def transfer(g, d, w):
    q = g["q"]
    i, j = g["i"], g["j"]
    r, c = d["idx"]
    L = g["full"]
    _, _, u, s, _ = z.rays(q)
    flux = u**2 * (L / u) ** (-z.POWER) * s[:, None]
    den = z.integrate(flux[None, :, :], q, w)[0, r, c]
    if w == 0:
        P = np.asarray((r[:, None] == i // q) & (c[:, None] == j // q), float)
    else:
        P = np.zeros((len(r), len(i)))
        for pan, az in z.filters(q, w):
            for start in range(0, len(r), 40):
                sl = slice(start, start + 40)
                P[sl] += pan[i, r[sl, None]] * az[i, j, c[sl, None]]
    P *= flux[i, j]
    P /= den[:, None]
    # Check against the separate row/column integration of the full drawing.
    a = np.zeros_like(u)
    a[i, j] = g["cap"]
    full = z.fractional(a[None, :, :], L, q, w)[0, r, c]
    assert np.allclose(mm(P, excess(g, g["cap"])), full, atol=1.0e-12, rtol=1.0e-11)
    return np.sqrt(d["b"])[:, None] * P


def excess(g, v):
    return np.expm1(-z.POWER * np.log1p(-v / g["path"]))


def volume(g, v):
    hi = g["hi"]
    return g["scale"] * v * (hi * hi - v * (hi - v / 3))


def vertex(g, c, lam, iters):
    """Minimize c*excess(l) - lam*volume(l) for every vertical interval."""
    L, hi, cap, dp = g["path"], g["hi"], g["cap"], g["scale"]
    p = z.POWER
    # Derivative divided by the positive factor (1-l/L)**(-p-1).
    cc = c * p / L
    r = lam * dp
    lo = cc >= r * hi**2
    up = cc <= r * (hi - cap) ** 2 * (1 - cap / L) ** (p + 1)
    interior = ~(lo | up)
    v = np.where(up, cap, 0.0)
    if interior.any():
        A = cc[interior]
        B = r[interior]
        H = hi[interior]
        M = L[interior]
        x = np.zeros_like(A)
        y = cap[interior]
        for _ in range(iters):
            w = (x + y) / 2.0
            right = A < B * (H - w) ** 2 * (1 - w / M) ** (p + 1)
            x = np.where(right, w, x)
            y = np.where(right, y, w)
        v[interior] = (x + y) * 0.5
    return v


def primal(g, S, r, v, required):
    """Choose maximal-radius segments and enforce the chosen volume exactly."""
    cap = g["cap"]
    total = volume(g, v).sum()
    if total < required:
        u = cap
        low = v
    else:
        u = v
        low = np.zeros_like(v)
    for _ in range(40):
        y = (u + low) * 0.5
        if volume(g, y).sum() < required:
            low = y
        else:
            u = y
    part = mm(S, excess(g, u))
    gain = float(np.sum(part * (part - 2 * r)))
    return dict(
        error_above_zero=gain,
        visible_volume=volume(g, u).sum(),
        norm=np.linalg.norm(part),
        allocation_sha256=hashlib.sha256(u.astype("<f8").tobytes()).hexdigest(),
    )


def lower(g, r, S, y, lam, required, recheck=True):
    # For each ray use the lower tangent at the numerical minimizer. For c<=0 the endpoint is the exact minimizer by monotonicity.
    assert lam >= 0
    c = 2 * mm(y, S)
    v = vertex(g, c, lam, 40 if recheck else 18)
    vol = volume(g, v)
    f = excess(g, v)
    val = float(np.sum(c * f) - np.sum(y * (y + 2 * r)) + lam * (required - vol.sum()))
    if not recheck:
        return val, v, f, vol
    H, L, dp, cap = g["hi"], g["path"], g["scale"], g["cap"]
    slope = c * z.POWER / L * (1 - v / L) ** (-z.POWER - 1) - lam * dp * (H - v) ** 2
    discount = np.where(c > 0, np.minimum(-slope * v, slope * (cap - v)), 0)
    assert (discount <= 1.0e-11).all() and (v[c <= 0] == cap[c <= 0]).all()
    # The squared error itself cannot be negative.
    return (
        dict(
            lower_above_zero=max(0.0, val + float(discount.sum())) - float(r @ r),
            tangent_discount=-float(discount.sum()),
            unshifted_dual=val,
            dual_volume=vol.sum(),
            multiplier=lam,
        ),
        v,
    )


def challenge(g, A, d, kind, f, maxiter):
    # relative to the no-air fit, ||P(t-r)||^2 - ||Pr||^2. The certificate is weak duality. Convergence only affects tightness.
    U = d["nuisance"][kind]
    S = A - mm(U, mm(U.T, A))
    r = z.residual(d["r"], U)
    full = volume(g, g["cap"]).sum()
    # Treat any unobserved sector as free air. Never round the required air upward when quadrature overfills a box.
    required = max(0.0, min(g["volume"], full) - (1 - f) * g["volume"])
    # A negative capacity gap means we can already fit this much air outside.
    factor = max(0.00001, 25.0 / g["volume"])

    def obj(x):
        y = x[:-1]
        lam = x[-1] * factor
        val, v, F, vol = lower(g, r, S, y, lam, required, False)
        return -val, np.r_[2 * (r + y - mm(S, F)), (vol.sum() - required) * factor]

    x0 = np.r_[-r, 0.0]
    opt = minimize(
        obj,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * len(r) + [(0.0, None)],
        options={"maxiter": maxiter, "maxcor": 12, "gtol": 1.0e-6, "ftol": 1.0e-12, "maxls": 50},
    )
    y = opt.x[:-1]
    lam = opt.x[-1] * factor
    cert, v = lower(g, r, S, y, lam, required)
    ex = primal(g, S, r, v, required)
    gap = ex["error_above_zero"] - cert["lower_above_zero"]
    assert gap >= -1.0e-6
    return dict(
        fraction=f,
        nuisance=kind,
        box=g["volume"],
        represented=full,
        required=required,
        rays=len(g["i"]),
        lower=cert,
        feasible=ex,
        gap=gap,
        iterations=int(opt.nit),
        optimizer_success=bool(opt.success),
        y=y.tolist(),
    )


def blocks(a):
    d = z.dataset(a.csv)
    items = z.inputs(a)
    rows = {}
    for name in (TAG, "137_movie"):
        if a.primary and name != TAG:
            continue
        b, t = items[name]
        for case, delta in [("tip", t), ("base", np.zeros(3))]:
            g = geometry(b, delta, a.q)
            for w in a.widths:
                if w not in z.HISTORIC:
                    w = int(w)
                A = transfer(g, d, w)
                key = name + "/" + case + "/" + str(w)
                here = []
                stamp = time.monotonic()
                for kind in a.nuisance:
                    for f in a.fill:
                        r = challenge(g, A, d, kind, f, a.iter)
                        here.append(r)
                        print(
                            key,
                            kind,
                            f,
                            round(r["lower"]["lower_above_zero"], 3),
                            round(r["gap"], 3),
                            r["iterations"],
                            round(time.monotonic() - stamp, 2),
                            flush=True,
                        )
                rows[key] = here
                del A
    out = dict(
        plan=PLAN,
        criterion="A positive lower bound on excess squared error favors zero even with arbitrary positions of air. A negative feasible value gives a feasible counterexample to that result within this discretization. Unit-contrast hypothesis. No significance or continuous coverage guarantee.",
        derivation="If t is the predicted excess scaled by sqrt(background), residual r and t both projected off the nuisance basis, loss difference = |t-r|^2-|r|^2. Test a vector y using |t-r|^2 >= 2 y.(t-r) - |y|^2. Subtract lambda*(capacity-required) for lambda >= 0. Minimize each resulting scalar function in the vertical air length. For fixed length, maximum volume occupies the outermost interval. The derivative is monotone for positive coefficient. Its tangent bounds numerical error. For nonpositive coefficient use the full interval.",
        sampling=a.q,
        projection_sha256=hashlib.sha256(a.csv.read_bytes()).hexdigest(),
        rows=rows,
    )
    store(a.out, out)


def store(path, out):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def verify(a, src):
    d = z.dataset(a.csv)
    cases = z.inputs(a)
    count = 0
    assert src["projection_sha256"] == hashlib.sha256(a.csv.read_bytes()).hexdigest()
    for key, group in src["rows"].items():
        name, case, w = key.split("/")
        b, t = cases[name]
        g = geometry(b, t if case == "tip" else np.zeros(3), src["sampling"])
        A = transfer(g, d, w if w in z.HISTORIC else int(w))
        for item in group:
            U = d["nuisance"][item["nuisance"]]
            r = z.residual(d["r"], U)
            S = A - mm(U, mm(U.T, A))
            required = max(
                0,
                min(g["volume"], volume(g, g["cap"]).sum()) - (1 - item["fraction"]) * g["volume"],
            )
            small = item["lower"]
            y = np.asarray(item["y"])
            bound, v = lower(g, r, S, y, small["multiplier"], required)
            assert np.isclose(
                bound["lower_above_zero"], small["lower_above_zero"], rtol=1.0e-9, atol=1.0e-7
            )
            trial = primal(g, S, r, v, required)
            assert np.isclose(
                trial["error_above_zero"],
                item["feasible"]["error_above_zero"],
                rtol=1.0e-7,
                atol=1.0e-5,
            )
            assert np.isclose(required, item["required"])
            count += 1
    print(count, "bounds checked without optimizer")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["coverage", "tie", "csv", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--q", type=int, default=3)
    p.add_argument("--widths", nargs="+", default=["2", "0", "3", "l30h"])
    p.add_argument("--nuisance", nargs="+", default=["north", "quad"])
    p.add_argument("--fill", nargs="+", type=float, default=[0.7, 0.2, 0.1])
    p.add_argument("--iter", type=int, default=250)
    p.add_argument("--primary", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        verify(a, json.loads(a.out.read_bytes()))
    else:
        blocks(a)
