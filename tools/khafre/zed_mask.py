"""Fit additional background only outside projected excesses on a printed muon grid.
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688080641
Sources and bin definitions in muon_read.py, zed_counts.py and zed_transport.py.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation
import zed_counts as z

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688080641"
LAWS = ["L3_2.2", "L3_1.7", "L3_2.6", "range_2.10_cos2"]
KINDS = ["raw", "north", "quad"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def mask(d, selected):
    board = np.zeros((30, 30), dtype=bool)
    board[d["idx"]] = selected
    border = binary_dilation(board, np.ones((3, 3), bool))[d["idx"]]
    assert border[selected].all()
    return border


def dot(a, b):
    return np.einsum("ij,j...->i...", a, b, optimize=False)


def score(d, m, s, kind):
    e, n, b, r = d["e"], d["n"], d["b"], d["r"]
    sd = np.sqrt(b)
    A = (
        sd[:, None]
        * np.stack([np.ones_like(n), n, e, e * e, n * e, n * n], axis=1)[
            :, : {"raw": 0, "north": 2, "quad": 6}[kind]
        ]
    )
    off = ~m
    p = A.shape[1]
    rank = int(np.linalg.matrix_rank(A[off])) if p and off.any() else 0
    cond = float(np.linalg.cond(A[off])) if rank == p and p else None
    flag = rank < p or off.sum() < 3 * p or (cond is not None and cond > 100)
    result = dict(
        kind=kind,
        parameters=p,
        test=int(m.sum()),
        train=int(off.sum()),
        rank=rank,
        condition=cond,
        flagged=bool(flag),
    )
    if rank < p:
        return result
    # no fitting on a test bin. Exterior subtraction acts on both columns, and must commute with injecting the shape into the original table.
    if p:
        U, w, Vt = np.linalg.svd(A[off], full_matrices=False)
        pinv = dot(Vt.T / w, U.T)
        np.testing.assert_allclose(
            dot(pinv, r[off]), np.linalg.lstsq(A[off], r[off], rcond=None)[0], atol=1.0e-10
        )
    else:
        pinv = np.zeros((0, off.sum()))
    observe = lambda u: (u - dot(A, dot(pinv, u[off])))[m]
    h = observe(s)
    test = observe(r)
    added = (d["seen"] + s * sd - b) / sd
    shifted = observe(added)
    np.testing.assert_allclose(shifted - test, h, atol=1.0e-10, rtol=1.0e-10)
    if p:
        np.testing.assert_allclose(dot(pinv, A[off]), np.eye(p), atol=1.0e-10)
        np.testing.assert_allclose(observe(A), np.zeros((m.sum(), p)), atol=1.0e-10)

    def background(x):
        weights = dot(pinv, x[off])
        expected = b + sd * (dot(A, weights))
        return dict(
            beta=weights.tolist(),
            minimum=float(expected.min()),
            nonpositive=int((expected <= 0).sum()),
            min_scale=float((expected / b).min()),
            max_scale=float((expected / b).max()),
        )

    result.update(
        baseline=background(r), injected=background(added), signal_subtracted=background(r - s)
    )
    power = float(h @ h)
    before = float(np.linalg.norm(s[m]))
    if power < 1.0e-18 or before < 1.0e-9:
        result["degenerate"] = True
        return result
    norm = power**0.5

    def contrast(x):
        gain = float(x @ x - (x - h) @ (x - h))
        a = float(x @ h) / power
        assert np.isclose(gain, (2 * a - 1) * power, rtol=1.0e-10, atol=1.0e-8)
        return dict(gain=gain, coefficient=a, win=gain > 0)

    orig = contrast(test)
    inj = contrast(shifted)
    assert np.isclose(inj["coefficient"] - orig["coefficient"], 1.0)
    # For additive bias restricted to the hidden region, Cauchy-Schwarz gives the exact shortest shift. A bias in any bin can also act through the exterior fit.
    gap = max(0.0, -orig["gain"] / 2)
    jac = np.zeros(len(m))
    jac[m] = h
    jac[off] = -dot(pinv.T, dot(A[m].T, h))
    assert np.isclose(r @ jac, test @ h, atol=1.0e-9)
    target = gap / norm
    global_target = gap / np.linalg.norm(jac)
    if gap:
        np.testing.assert_allclose(contrast(test + (gap / power) * h)["gain"], 0, atol=1.0e-7)
        np.testing.assert_allclose(
            contrast(observe(r + gap * jac / (jac @ jac)))["gain"], 0, atol=1.0e-7
        )
    result.update(
        data=orig,
        added=inj,
        unadjusted=before,
        norm=norm,
        retained=norm / before,
        recovered=bool(norm >= 0.8 * before and inj["win"]),
        rms_min_relative_hidden=target / float(np.sqrt(b[m].sum())),
        residual_norm=float(np.linalg.norm(test)),
        minimum_hidden_l2=target,
        minimum_global_l2=float(global_target),
        minimum_max_fraction_hidden=gap / float(sd[m] @ abs(h)),
        minimum_max_fraction_global=gap / float(sd @ abs(jac)),
        total_signal=float(s @ sd),
        masked_signal=float(s[m] @ sd[m]),
        postfit_signal=float(h @ sd[m]),
    )
    return result


def analyze(csv, src):
    d = z.dataset(csv)
    maps = json.loads(src.read_bytes())
    assert np.array_equal(np.column_stack(d["idx"]), maps["index"])
    assert maps["inputs"]["csv"] == sha(csv)
    results = {}
    rows = []
    for det, layout in maps["maps"].items():
        for w in layout["rows"]:
            tag = det + "/" + w["box"]
            y = w["scores"]
            first = np.array(y[LAWS[0]]["fraction_by_bin"]) > 0.01
            m = mask(d, first)
            entry = dict(core=int(first.sum()), cells=np.flatnonzero(m).tolist(), tests={})
            for law in LAWS:
                v = np.array(y[law]["fraction_by_bin"])
                assert np.isclose(v @ d["b"], y[law]["raw_excess"], rtol=1.0e-5)
                table = [score(d, m, v * np.sqrt(d["b"]), k) for k in KINDS]
                entry["tests"][law] = table
                rows.extend([(tag, law, a) for a in table])
            results[tag] = entry
    patch = (d["row"] >= 14) & (d["row"] <= 16) & (d["col"] >= 5) & (d["col"] <= 9)
    m = mask(d, patch)
    assert patch.sum() == 15 and m.sum() == 35
    control = [score(d, m, d["t40"], k) for k in KINDS]
    bins = [a for _, _, a in rows]
    valid = [a for a in bins if "data" in a and not a["flagged"]]
    wins = [
        [k, v, a["kind"]] for k, v, a in rows if not a["flagged"] and a.get("data", {}).get("win")
    ]

    def span(key):
        w = [a[key] for a in valid if a[key] is not None]
        return [min(w), max(w)] if w else []

    summary = dict(
        total=len(rows),
        identifiable=sum("data" in a for a in bins),
        flagged=sum(a["flagged"] for a in bins),
        valid=len(valid),
        wins=wins,
        recovered=sum(a["recovered"] for a in valid),
        nonpositive={
            t: sum(a[t]["nonpositive"] > 0 for a in bins if t in a)
            for t in ["baseline", "injected", "signal_subtracted"]
        },
        spans={
            k: span(k)
            for k in [
                "train",
                "test",
                "condition",
                "retained",
                "norm",
                "minimum_hidden_l2",
                "minimum_global_l2",
                "minimum_max_fraction_hidden",
                "minimum_max_fraction_global",
            ]
        },
    )
    print(maps["q"], summary)
    assert len(rows) == 120
    return dict(
        rule=PLAN,
        q=maps["q"],
        inputs=dict(table=sha(csv), predictions=sha(src)),
        index=maps["index"],
        method="Tests use zero-based positions in index. Fixed 1% mask from L3_2.2 and 8-connected one-bin border within aperture. Projection subtracts an exterior least-squares fit in units sqrt(B) from data and change separately. No correction, north with intercept, or quadratic. The 40 m control adds the rounded change in the two printed panels.",
        correction="Minimum hidden and global L2 give the size of additive residual error sufficient to tie with zero change. The latter may influence training bins too. Minimum max fraction uses elementwise errors bounded by a common fraction of B with arbitrary signs. No claim of a physical mechanism or sampling uncertainty.",
        summary=summary,
        control=control,
        tests=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["csv", "map", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = analyze(a.csv, a.map)

    def clean(v):
        if isinstance(v, dict):
            return {k: clean(w) for k, w in v.items()}
        if isinstance(v, list):
            return [clean(w) for w in v]
        if isinstance(v, float):
            return round(v, 8)
        return v

    if a.verify:
        assert clean(r) == json.loads(a.out.read_bytes())
    else:
        a.out.write_text(json.dumps(clean(r), allow_nan=False, separators=(",", ":")) + "\n")
