"""Allow arbitrary air lengths using measured surface muons.
Plan https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7687839264
Subdivide the physical length on each ray. No convexity or smoothness
of published bins is needed. All endpoints are evaluated in double precision.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import zed_registration as reg
import zed_transport as law
import zed_counts as z
import zed_freedom as v

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7687839264"


def actual(g, d, bg, receipt):
    fwd, bwd, r = reg.projector(g, d, bg)
    sector = g["sector"]
    n = g["n"]
    rc = g["required"]
    vec = np.array(receipt["witness"])
    y = vec[:-n]
    lam = vec[-n:] * receipt["factor"]
    assert len(y) == len(r) and np.all(lam >= 0)
    np.testing.assert_allclose(rc, receipt["required"], atol=1e-8, rtol=0)

    def vol(x):
        return np.bincount(sector, weights=v.volume(g, x), minlength=n)

    # Same admissible air lengths as the earlier upper witness. The empirical flux is evaluated later.
    x = v.vertex(g, 2 * bwd(y), lam[sector], 40)
    use = vol(x)[sector] < rc[sector]
    lo, hi = np.where(use, x, 0.0), np.where(use, g["cap"], x)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        below = vol(mid)[sector] < rc[sector]
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    assert abs(vol(hi) - rc).max() < 1e-6
    w = fwd(v.excess(g, hi))
    assert abs(float(w @ (w - 2 * r)) - receipt["example"]) < 1e-5
    return y, lam, hi


def response(geom, d, q, rho, tables):
    if rho is None:
        return geom, None, 0.0
    g = geom.copy()
    u = z.rays(q)[2]
    g["flux"] = g["flux"].copy()
    wt = np.zeros_like(u)
    outside = np.zeros_like(u)
    record = np.zeros_like(g["cap"])
    for j, (det, area, mask) in enumerate(law.detector(q, True)):
        e = law.energy(z.path(q, det), u, rho, tables)
        f, bad = law.measured(e, u, tables[2])
        base = f * area
        wt += base
        outside += base * bad
        ii = g["sector"] == j
        kk = g["index"][ii]
        assert np.all(mask.ravel()[kk])
        np.testing.assert_allclose(g["path"][ii], z.path(q, det).ravel()[kk], rtol=0, atol=1e-10)
        g["flux"][ii] = base.ravel()[kk]
        record[ii] = f.ravel()[kk]
    den, bad = z.integrate(np.array([wt, outside]), q, 2)
    g["den"] = den[d["idx"]]
    fraction = float(d["b"] @ (bad[d["idx"]] / g["den"]) / d["b"].sum())
    cos = u.ravel()[g["index"]]
    mass = 100 * rho / cos
    rock, iron, measured = tables
    added = law.threshold(law.threshold(law.IRONT * law.IRONRHO * 100 / cos, iron[::-1]), rock)
    return g, (cos, mass, added, rock, measured, record), fraction


def change(g, stuff, w, x):
    L = g["path"][w, None]
    if stuff is None:
        return np.expm1(-z.POWER * np.log1p(-x / L)), np.zeros_like(x, dtype=bool)
    cos, mass, added, rock, measured, record = stuff
    e = law.MASS + law.threshold(mass[w, None] * (L - x) + added[w, None], rock[::-1])
    f, bad = law.measured(e, np.broadcast_to(cos[w, None], e.shape), measured)
    return f / record[w, None] - 1, bad


def evaluate(g, stuff, d, old, n, ref):
    # scale both trial multipliers with the same nonnegative k. Only the linear coefficient needs a fresh sum.
    trial = {}
    cap = g["cap"]
    divs = [k for k in [8, 32, 128, 512, 2048] if k <= n]
    assert divs[-1] == n
    for bg, (y, lam, air) in old.items():
        fwd, bwd, r = reg.projector(g, d, bg)
        trial[bg] = dict(
            y=y,
            lam=lam,
            r=r,
            co=2 * bwd(y),
            per=lam[g["sector"]],
            fwd=fwd,
            slope=np.full(len(divs), float(lam @ g["required"] - 2 * (y @ r))),
            used=air,
            change=np.zeros_like(cap),
            optimizer=np.zeros_like(cap),
        )
    extrapolated = np.zeros_like(cap, dtype=bool)
    highest = np.zeros_like(cap)
    pen = 0.0
    for i in range(0, len(cap), max(128, 160000 // n)):
        w = slice(i, min(i + max(128, 160000 // n), len(cap)))
        x = cap[w, None] * (np.arange(n + 1) / n)[None, :]
        F, bad = change(g, stuff, w, x)
        assert abs(F[:, 0]).max() < 2.0e-12 and np.diff(F, axis=1).min() >= -2e-12
        extrapolated[w] = bad.any(axis=1)
        highest[w] = F[:, -1]
        F[:, 0] = 0.0
        V = g["scale"][w, None] * x * (g["hi"][w, None] ** 2 - x * (g["hi"][w, None] - x / 3))
        assert (np.diff(V, axis=1) >= -1.0e-11).all()
        for entry in trial.values():
            c = entry["co"][w, None]
            m = entry["per"][w, None]
            for j, k in enumerate(divs):
                step = n // k
                lft = F[:, :-1:step]
                rgt = F[:, step::step]
                floor = c * np.where(c >= 0, lft, rgt) - m * V[:, step::step]
                entry["slope"][j] += float(floor.min(axis=1).sum())
            entry["change"][w] = change(g, stuff, w, entry["used"][w, None])[0][:, 0]
            pen = max(pen, float(abs(c).max()))
    details = {}
    for bg, rw in trial.items():
        r = rw["r"]
        A = float(rw["y"] @ rw["y"])
        lam = rw["lam"]
        data = []
        assert A > 0 and np.all(np.diff(rw["slope"]) >= -1e-6)
        t = rw["fwd"](rw["change"])
        chi = float(t @ (t - 2 * r))
        for k, b in zip(divs, rw["slope"]):
            # Scaling y and lambda together also scales every separable interval floor.
            mult = max(0.0, float(b / (2 * A)))
            floor = float(mult * (b - A * mult) - r @ r)
            raw = float(b - A - r @ r)
            assert floor <= chi + 1.0e-5
            if stuff is None:
                assert raw <= ref[bg]["lower"] + 1.0e-5 and abs(chi - ref[bg]["example"]) < 1.0e-5
            data.append(dict(n=k, scale=mult, unscaled=raw, bound=floor))
        details[bg] = dict(
            bounds=data,
            feasible=chi,
            best=data[-1]["bound"],
            gap=chi - data[-1]["bound"],
            proof=("worse" if data[-1]["bound"] > 0 else "better feasible" if chi < 0 else "open"),
        )

    def sum_weight(x):
        work = np.bincount(
            g["index"], weights=g["flux"] * x, minlength=np.prod(g["shape"])
        ).reshape(g["shape"])
        return float(d["b"] @ (z.integrate(work[None], g["q"], 2)[0][d["idx"]] / g["den"]))

    return dict(
        angular_rays=len(cap),
        rays_extrapolated=int(extrapolated.sum()),
        max_contrast_share=sum_weight(highest * extrapolated) / sum_weight(highest),
        backgrounds=details,
    )


def run(a):
    d = z.dataset(a.csv)
    tables = law.load_tables(a.tables, False)
    book = json.loads(a.prior.read_bytes())
    assert book["q"] == a.q and book["plan"] == reg.PLAN
    for k in ["coverage", "csv", "registrations"]:
        assert reg.digest(getattr(a, k)) == book["inputs"][k]
    out = {}
    for h, name, b, phi, delta, test in reg.rows(a):
        if h != "137" or not test or (a.pick and name not in a.pick):
            continue
        ref = book["rows"]["/".join([h, name, "1", "trigger"])]
        geom = reg.prepare(b, phi, delta, a.q, True, 0.0, d)
        plane = {bg: actual(geom, d, bg, ref[bg]) for bg in reg.KIND}
        for rho in (None, *a.rho):
            g, env, xf = response(geom, d, a.q, rho, tables)
            val = evaluate(g, env, d, plane, a.n, ref)
            key = name + "/" + ("power" if rho is None else str(rho))
            row = dict(baseline_outside=xf, **val)
            out[key] = row
            print(
                key,
                *(
                    [round(w["best"], 3), round(w["feasible"], 3), w["proof"]]
                    for w in row["backgrounds"].values()
                ),
                flush=True
            )
    assert out
    result = dict(
        plan=PLAN,
        parent=reg.PLAN,
        previous=law.PLAN,
        prior=reg.digest(a.prior),
        inputs={s: reg.digest(a.tables / s) for s in [*law.DATA, *law.FILES]},
        q=a.q,
        n=a.n,
        densities=a.rho,
        rows=out,
        meaning="Positive bound excludes better fit. A negative feasible loss demonstrates only an improvement in a relaxation with an independent shape per detector point. Rounding is numerical and coarse-grid volumes are approximate. The exponent 2.1 retains cos squared only as a numerical check. The L3 branch uses the 98 momentum bins without that factor. Extrapolated rays have some endpoint outside nominal L3 coverage. Max contrast share weights those rays by predicted extra counts with the entire box empty, not the 70 percent allocation.",
        formula="Per ray and interval left to right take c F(left) for c>0 else c F(right). Subtract lambda V(right) and minimize over intervals. Add lambda dot required volume minus twice y dot r to form B. Optimize k B - k^2 (y dot y) - r dot r for k>=0, which includes k=1.",
    )
    if a.verify:
        old = json.loads(a.out.read_bytes())
        assert (
            set(old["rows"]) == set(out)
            and old["prior"] == result["prior"]
            and old["inputs"] == result["inputs"]
        )
        for k, r in out.items():
            for s in reg.KIND:
                new = r["backgrounds"][s]
                prev = old["rows"][k]["backgrounds"][s]
                assert new["proof"] == prev["proof"]
                np.testing.assert_allclose(
                    [v["bound"] for v in new["bounds"]],
                    [v["bound"] for v in prev["bounds"]],
                    atol=1e-6,
                    rtol=1.0e-10,
                )
                assert abs(new["feasible"] - prev["feasible"]) < 1.0e-6
        print("verified", len(out))
    else:
        v.store(a.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["coverage", "csv", "registrations", "tables", "out", "prior"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--q", type=int, default=5)
    p.add_argument("--rho", type=float, nargs="+", default=[2.2, 1.7, 2.6])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--pick", nargs="+")
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
