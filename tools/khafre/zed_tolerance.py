"""Best possible agreement with independently bounded directional errors.
Protocol https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688252397
Source https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf
"""
from pathlib import Path
import json, argparse
import numpy as np
from scipy.optimize import minimize
import zed_counts as z, zed_mask as m

RULE = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688252397"


def terms(y, x, w, loss):
    if loss == "squared":
        return (y - x) ** 2 / w
    return 2 * ((x - y) - y * np.log1p((x - y) / y))


def cutoff(d, s, loss, mode, noise=0, add=False):
    n, B, N = d["n"], d["b"].astype(float), d["seen"].astype(float)
    if add:
        N += s * B
    assert min(s) > -0.5
    if noise:
        target = float(
            np.maximum(
                terms(N + noise, B - noise, B - noise, loss),
                terms(N - noise, B + noise, B + noise, loss),
            ).sum()
        )
    else:
        target = float(terms(N, B, B, loss).sum())
    lo0 = (B - noise) * (1 + s)
    hi0 = (B + noise) * (1 + s)
    nlo = N - noise
    nhi = N + noise
    w = B + noise
    # the one-count stress uses an optimistic superset, not a claim that every printed cell is uncertain. It maximizes allowed baseline loss then minimizes candidate loss separately.
    assert mode in ["fixed", "scale", "north"]
    c = 0.15 if mode == "north" else 0.0
    left, right = 0.20, 3.0
    maxerr = 0.45
    # Outside this scale domain even the most favorable sum violates Cauchy-Schwarz or the Poisson log-sum inequality for any bound <= maxerr.
    low_total = (1 + c * max(abs(n))) * left * (1 + maxerr) * hi0.sum()
    high_total = (1 - c * max(abs(n))) * right * (1 - maxerr) * lo0.sum()
    assert low_total < nlo.sum() and high_total > nhi.sum()
    cap = min(
        terms(nlo.sum(), low_total, w.sum(), loss), terms(nhi.sum(), high_total, w.sum(), loss)
    )
    assert target < cap

    def solve(tol, xstart):
        low = (1 - tol) * lo0
        high = (1 + tol) * hi0

        def obj(x, detail=False):
            a, q = x
            C = a * (1 + q * n)
            floor = low * C
            ceiling = high * C
            # When the two allowed ranges overlap the residual vanishes. Otherwise the nearest endpoints minimize both objectives.
            use_low = floor > nhi
            use_high = ceiling < nlo
            y = np.where(use_low, nhi, nlo)
            xhat = np.where(use_low, floor, np.where(use_high, ceiling, y))
            rate = np.where(use_low, low, high)
            if loss == "squared":
                v = float(((xhat - y) ** 2 / w).sum())
                g = 2 * (xhat - y) * rate / w
            else:
                v = float(terms(y, xhat, w, loss).sum())
                g = 2 * (xhat - y) * rate / xhat
            da = float(g.sum())
            db = float(g @ n)
            if detail:
                if mode == "fixed":
                    gap = 0.0
                else:
                    # Tangent in (a,b=a*q) bounds the optimum over the four vertices of the truncated cone, including any possible boundary solution.
                    slope = da - abs(db) * c
                    gap = max(0.0, a * da + a * q * db - min(left * slope, right * slope))
                assert v >= -1e-8
                return v, gap, int(use_low.sum()), int(use_high.sum())
            return v, np.asarray([da + q * db, a * db])

        x = np.array([1.0, 0.0])
        if mode != "fixed":
            opt = minimize(
                obj,
                np.asarray(xstart),
                method="L-BFGS-B",
                jac=True,
                bounds=[(left, right), (-c, c)],
                options=dict(ftol=2.0e-15, gtol=1.0e-9, maxiter=100, maxls=50),
            )
            x = opt.x
        v, gap, p, r = obj(x, True)
        # The interior computation is a numerical certificate. Out-of-domain candidates are bounded separately by cap.
        lower = float(min(cap, v - gap))
        return dict(epsilon=tol, upper=v, lower=lower, gap=gap, scale=x.tolist(), over=p, under=r)

    base = solve(0.0, [1.0, 0.0])
    result = dict(
        mode=mode,
        statistic=loss,
        rounded=int(noise),
        target=target,
        at_zero=base,
        outside=float(cap),
    )
    if base["upper"] <= target + 1e-9:
        result.update(lo=0.0, hi=0.0)
        return result
    assert base["lower"] > target
    lo = base
    hi = solve(maxerr, [1.0, 0.0])
    if hi["lower"] > target:
        result.update(lo=maxerr, hi=None, lower_end=hi)
        return result
    assert hi["upper"] <= target
    for _ in range(30):
        if hi["epsilon"] - lo["epsilon"] < 2e-6:
            break
        trial = (hi["epsilon"] + lo["epsilon"]) / 2
        z = solve(trial, lo["scale"])
        if z["upper"] <= target:
            hi = z
        elif z["lower"] > target:
            lo = z
        else:
            # Preserve the bracket even if roundoff straddles the root.
            l = solve(trial - 9e-7, z["scale"])
            h = solve(trial + 9e-7, z["scale"])
            assert l["lower"] > target and h["upper"] <= target, (l, h, target)
            lo = l
            hi = h
            break
    assert hi["epsilon"] - lo["epsilon"] < 2.1e-6
    assert hi["upper"] <= target < lo["lower"]
    result.update(lo=lo["epsilon"], hi=hi["epsilon"], lower_end=lo, upper_end=hi)
    return result


def testone(d, alt, s):
    result = {}
    for kind in ("squared", "poisson"):
        for fit in ("fixed", "scale", "north"):
            for label, data, noise, add in [
                ("original", d, 0, False),
                ("alternative", alt, 0, False),
                ("optimistic", d, 1, False),
                ("added", d, 0, True),
            ]:
                u = cutoff(data, s, kind, fit, noise, add)
                result[kind + "/" + fit + "/" + label] = u
                if add:
                    assert u["hi"] == 0.0
    return result


def run(a):
    d = z.dataset(a.csv)
    alt = z.dataset(a.csv, alternative=True)
    src = json.loads(a.src.read_bytes())
    assert np.array_equal(np.column_stack(d["idx"]), src["index"])
    assert m.sha(a.csv) == src["inputs"]["csv"]
    tests = {}
    for det, model in src["maps"].items():
        for row in model["rows"]:
            for law in m.LAWS:
                case = "/".join((det, row["box"], law))
                if a.short and case != "trigger/casing_base/L3_2.2":
                    continue
                s = np.array(row["scores"][law]["fraction_by_bin"])
                results = testone(d, alt, s)
                tests[case] = results
                print(
                    case,
                    *[
                        round(results["squared/" + mode + "/original"]["lo"], 6)
                        for mode in ("fixed", "scale", "north")
                    ],
                    flush=True
                )
    tests["control"] = testone(d, alt, d["t40"] / np.sqrt(d["b"]))
    return dict(
        plan=RULE,
        q=src["q"],
        inputs=dict(table=m.sha(a.csv), predictions=m.sha(a.src)),
        units="lo and hi bracket the smallest fractional error allowing loss at or below target. at_zero is the fit without any local correction. Fitted scale and slope q give a times (1+q*north). The numerical gap uses a supporting hyperplane in scale and scale times q. The outer scale bound follows from total rates.",
        caveat="Each direction has its own multiplicative adjustment. The original rate is B(1+s). The tolerance limits absolute fractional changes to this rate after scale and gradient. Optimistic permits independent one-count errors with the most favorable benchmark and lowest attainable discrepancy separately. It only gives a lower bound on the required tolerance. Alternative changes one disputed printed digit. The control adds the published panel difference times sqrt(B).",
        results=tests,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["csv", "src", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--short", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    j = run(a)
    if a.verify:
        r = json.loads(a.out.read_bytes())
        assert r["inputs"] == j["inputs"] and r["plan"] == j["plan"]
        assert set(r["results"]) == set(j["results"])
        for label, rows in j["results"].items():
            for key, t in rows.items():
                old = r["results"][label][key]
                assert np.isclose(old["target"], t["target"]) and abs(old["lo"] - t["lo"]) < 2.1e-6
                if old["hi"] is not None:
                    assert abs(old["hi"] - t["hi"]) < 2.1e-6
                if "lower_end" in old:
                    assert old["lower_end"]["lower"] > old["target"]
                if "upper_end" in old:
                    assert old["upper_end"]["upper"] <= old["target"]
        print("Verified numerical brackets", len(j["results"]))
    else:
        a.out.write_text(json.dumps(j, separators=(",", ":"), allow_nan=False) + "\n")
