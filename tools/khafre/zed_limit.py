"""Exterior polynomial extrapolation and dose of calibration error.
Plan https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688218676
Data: Alvarez et al., https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf
"""
import json, argparse, hashlib
import numpy as np
from pathlib import Path
import zed_counts as z
import zed_mask as m

RULE = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688218676"
CAPS = [0, 0.05, 0.10, 0.15, 0.25, 0.50, 0.75, None]


def length(x):
    return float(x @ x)


def design(d, h, kind="quad"):
    e, n, b = d["e"], d["n"], d["b"]
    sd = np.sqrt(b)
    column = np.stack([np.ones_like(n), n, e, e * e, e * n, n * n], axis=1)[
        :, : dict(quad=6, north=2)[kind]
    ]
    M = sd[:, None] * column
    assert np.linalg.matrix_rank(M[~h]) == M.shape[1]
    U, D, V = np.linalg.svd(M[~h], full_matrices=False)
    # impose the bound on the predicted fractional change, invariant to polynomial units. Coordinates are orthonormal only on the fitted bins.
    C = m.dot(column, V.T / D)
    A = sd[:, None] * C
    np.testing.assert_allclose(A[~h], U, atol=1e-11)
    constraints = np.concatenate((C, -C))
    return dict(h=h, train=U, pred=A[h], A=A, C=C, G=constraints, M=M, sd=sd)


def project(G, t, limit):
    """Project t onto Gx <= limit. Check primal feasibility and a dual bound for every returned fit."""
    if limit == 0:
        return np.zeros_like(t), 0, 0.0
    if limit is None or m.dot(G, t).max() <= limit:
        return t, 0, 0.0
    x = np.zeros_like(t)
    active = []
    for _ in range(200):
        if active:
            A = G[active]
            assert np.linalg.matrix_rank(A) == len(active)
            target = (
                t + np.linalg.lstsq(A, np.full(len(active), limit) - m.dot(A, t), rcond=None)[0]
            )
        else:
            target = t
        delta = target - x
        z = m.dot(G, delta)
        cand = np.flatnonzero(z > 1e-11)
        if active:
            cand = cand[~np.isin(cand, active)]
        if len(cand):
            step = np.maximum(0.0, (limit - m.dot(G[cand], x)) / z[cand])
            which = int(np.argmin(step))
            if step[which] < 1.0 - 1e-10 and float(z[cand[which]] * (1.0 - step[which])) > 1.0e-11:
                x = x + step[which] * delta
                active.append(int(cand[which]))
                assert m.dot(G, x).max() <= limit + 2e-9
                continue
        x = target
        assert m.dot(G, x).max() <= limit + 2e-9
        if not active:
            return x, 0, 0.0
        lam = np.linalg.lstsq(A.T, t - x, rcond=None)[0]
        if lam.min() < -1.0e-8:
            del active[int(lam.argmin())]
            continue
        lam = np.maximum(lam, 0.0)
        grad = m.dot(A.T, lam)
        dual = 2 * float(grad @ t) - length(grad) - 2 * limit * float(lam.sum())
        gap = length(x - t) - dual
        assert abs(gap) < 1.0e-6 and np.max(abs(x - t + grad)) < 1.0e-7, (gap, lam, x, t)
        return x, len(active), gap
    raise RuntimeError("No verified constrained optimum")


def loo(d, h, r, s):
    U, P = d["train"], d["pred"]
    R = np.stack([r, s], axis=1)
    estimates = m.dot(U.T, R[~h])
    e = R[~h] - m.dot(U, estimates)
    test = R[h] - m.dot(P, estimates)
    v = estimates[:, 0]
    power = length(test[:, 1])
    sens = m.dot(P.T, test[:, 1])
    factor = float(np.sqrt(1 + length(sens) / power))
    se = np.sqrt((d["C"] ** 2).sum(1))
    leverage = (U**2).sum(1)
    rows = []
    for k, idx in enumerate(np.flatnonzero(~h)):
        keep = ~h.copy()
        keep[idx] = False
        beta = estimates - U[k, :, None] * e[k] / (1 - leverage[k])
        fresh = np.linalg.lstsq(d["M"][keep], R[keep], rcond=None)[0]
        ts = R[h] - m.dot(d["M"][h], fresh)
        np.testing.assert_allclose(ts, R[h] - m.dot(P, beta), atol=1.0e-9, rtol=1.0e-9)
        a, b = ts.T
        gain = length(a) - length(a - b)
        rows.append(
            dict(
                position=int(idx),
                leverage=float(leverage[k]),
                gain=gain,
                amp=float(a @ b) / length(b),
            )
        )
    return dict(
        amplification=factor,
        peak_fractional_standard_error=float(se[h].max()),
        median_fractional_standard_error=float(np.median(se[h])),
        biggest_leverage=float(leverage.max()),
        wins=sum(y["gain"] > 0 for y in rows),
        deletions=rows,
    )


def compare(d, r, s, cap):
    h = d["h"]
    t = m.dot(d["train"].T, np.stack([r - s, r, r + s], axis=1)[~h])
    fits = []
    err = []
    metadata = []
    for i in range(3):
        a, n, g = project(d["G"], t[:, i], cap)
        y = m.dot(d["A"], a)
        fits.append(y)
        f = y / d["sd"]
        e = r + (i - 1) * s - y
        err.append(length(e[h]))
        metadata.append(
            dict(
                n=n,
                gap=g,
                lo=float(f.min()),
                hi=float(f.max()),
                negative=int((f <= -1.0).sum()),
                outside=length(e[~h]),
            )
        )
    # On injected data under H1, r+s-s equals r. Its exterior fit and interior loss must equal the original null.
    return dict(
        bound=cap,
        loss_signal=err[0],
        loss_null=err[1],
        loss_injected_null=err[2],
        gain=err[1] - err[0],
        per_cell=(err[1] - err[0]) / h.sum().item(),
        gain_injected=err[2] - err[1],
        fits=metadata,
        win=bool(err[1] > err[0]),
        control=bool(err[2] > err[1]),
    )


def test(d, h, src, rot):
    def rotate(a):
        board = np.zeros((30, 30), dtype=a.dtype)
        board[d["idx"]] = a
        return np.rot90(board, rot)[d["idx"]]

    h = rotate(h)
    s = rotate(src) * np.sqrt(d["b"])
    r = d["r"]
    x = design(d, h)
    raw = length(r[h])
    line = compare(design(d, h, "north"), r, s, None)
    table = [compare(x, r, s, c) for c in CAPS]
    out = dict(
        turn=rot, training=int((~h).sum()), hidden=int(h.sum()), raw=raw, line=line, ladder=table
    )
    assert abs(table[0]["loss_null"] - raw) < 1.0e-8
    assert all(
        max(b["outside"] - a["outside"] for a, b in zip(s1["fits"], s2["fits"])) < 1.0e-6
        for s1, s2 in zip(table, table[1:])
    )
    if not rot:
        dx = loo(x, h, r, s)
        capped = table[CAPS.index(0.15)]
        out["loo"] = dx
        out["stable"] = bool(
            table[-1]["win"]
            and dx["wins"] == len(dx["deletions"])
            and capped["win"]
            and capped["control"]
            and capped["loss_signal"] < raw
        )
        out["unconstrained_better_than_north_null"] = bool(
            line["loss_null"] > table[-1]["loss_signal"]
        )
    return out


def run(src, ref, csv):
    d = z.dataset(csv)
    j = json.loads(src.read_bytes())
    k = json.loads(ref.read_bytes())
    assert k["inputs"]["table"] == m.sha(csv) and k["inputs"]["predictions"] == m.sha(src)
    assert k["q"] == j["q"]
    output = {}
    for det, model in j["maps"].items():
        name = det + "/casing_base"
        scores = next(a for a in model["rows"] if a["box"] == "casing_base")["scores"]
        h = np.zeros(len(d["b"]), dtype=bool)
        h[k["tests"][name]["cells"]] = True
        block = {}
        for law in m.LAWS if k["q"] == 5 else ["L3_2.2"]:
            v = np.array(scores[law]["fraction_by_bin"])
            cases = [test(d, h, v, i) for i in range(4)]
            sample = cases[0]
            earlier = k["tests"][name]["tests"][law][-1]
            assert np.isclose(earlier["data"]["gain"], sample["ladder"][-1]["gain"], atol=1.0e-6)
            assert np.isclose(
                earlier["added"]["gain"], sample["ladder"][-1]["gain_injected"], atol=1.0e-6
            )
            print(
                name,
                law,
                "delete",
                sample["loo"]["wins"],
                "of",
                sample["training"],
                "gains",
                *[round(y["gain"]) for y in sample["ladder"]],
                sample["stable"]
            )
            block[law] = cases
        output[det] = block
    return dict(
        plan=RULE,
        index=k["index"],
        inputs=dict(table=m.sha(csv), predictions=m.sha(src), mask=m.sha(ref)),
        q=k["q"],
        units="Loss is the sum of squared differences divided by printed predictions in the hidden bins. A positive gain favors the signal. The turn is a quarter turn on array indices. Cap is maximum allowed absolute fractional correction in all 432 directions. Last cap is unlimited. The three fits correspond to data minus signal, data and data plus signal. Identical masks under both hypotheses.",
        diagnostic="Prediction standard error is conditional on unit independent variance in standardized exterior residuals. It describes design sensitivity. Amplification gives the ratio of full-grid and inside-only L2 sensitivity in the projected direction. Position indexes the 432 bins, starting at zero. No probability assigned.",
        results=output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["csv", "src", "mask", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = run(a.src, a.mask, a.csv)
    if a.verify:

        def compare_values(x, y):
            if isinstance(x, dict):
                assert set(x) == set(y)
                for k, v in x.items():
                    compare_values(v, y[k])
            elif isinstance(x, list):
                for i, j in zip(x, y, strict=True):
                    compare_values(i, j)
            elif isinstance(x, float):
                assert np.isclose(x, y, rtol=1.0e-7, atol=1.0e-6), (x, y)
            else:
                assert x == y

        compare_values(result, json.loads(a.out.read_bytes()))
    else:
        a.out.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
