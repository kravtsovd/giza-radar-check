"""Independent rectangle ranks on the extended line, after the run mask.
https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687694686
Inputs are the original-pitch maps in line_extent.py. No reference refit.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import line_extent as l
import flank_test as a

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687694686"
PAIRS = ("1", "2", "3", "12", "13", "23", "123")
EPS = 1.0e-14


# use raw slices rather than the separate means in line_extent. Scores at each competing shift include all matching shifts as rivals.
def grid(m, boxes):
    p = np.arange(-min(i for i, *_ in boxes), len(m) - max(k for _, k, *_ in boxes))
    z = np.arange(-100, 101) * 0.5
    z = z[
        (abs(z) >= 3) & (z + min(b[2] for b in boxes) >= 1) & (z + max(b[3] for b in boxes) <= 50)
    ]
    z = np.r_[0.0, z]

    def value(i, j, lo, hi):
        # Integer ticks on the 5 cm grid. Include both endpoints.
        x = int(np.ceil(20 * lo - 1e-8)) - 2
        y = int(np.floor(20 * hi + 1e-8)) - 1
        assert x >= 0 and -1e-8 <= l.Z[x] - lo < 0.05 and -1e-8 <= hi - l.Z[y - 1] < 0.05
        return m[i : j + 1, x:y].mean(dtype=float)

    s = np.array([[value(i + t, j + t, b, c) for t in p] for i, j, b, c in boxes])
    t = np.array([[value(i, j, b + f, c + f) for f in z] for i, j, b, c in boxes])
    np.testing.assert_allclose(s[:, p == 0].ravel(), t[:, 0], rtol=0, atol=EPS)
    return {"place": (p, s), "depth": (z, t)}


def ranks(x):
    return (x[None, :] >= x[:, None] - EPS).sum(1) - 1


def review(x, v, old, field):
    j = np.flatnonzero(x == 0).item()
    best = np.flatnonzero(v[0] >= v[0].max() - EPS)
    n = len(x) - 1
    result = {}
    frac = np.array([ranks(row) / n for row in v]).mean(0)
    for label in (*PAIRS, "balanced"):
        s = -frac if label == "balanced" else v[[int(k) - 1 for k in label]].mean(0)
        r = ranks(s)
        win = s >= s.max() - EPS
        if label == "123":
            assert int(r[j]) == old[field]["at_least"] and n == old[field]["others"]
            assert x[win].tolist() == old[field]["offsets"]
        result[label] = dict(
            rivals=int(r[j]),
            n=n,
            pass5=bool(20 * r[j] <= n),
            best=x[win].tolist(),
            at_zero=float(s[j]),
            best_value=float(s.max()),
            by_top=dict(
                min=int(r[best].min()),
                max=int(r[best].max()),
                pass_all=bool(20 * r[best].max() <= n),
                pass_any=bool(20 * r[best].min() <= n),
            ),
        )
    return result


def shapes(m, old):
    out = {}
    for k in "ABC":
        g = grid(m, l.LEVELS[k])
        np.testing.assert_allclose(g["depth"][1][:, 0], old[k]["levels"], rtol=0, atol=EPS)
        c = {kind: review(x, v, old[k], kind) for kind, (x, v) in g.items()}
        c["both"] = {
            key: [
                j
                for j in ("2", "3", "23", "balanced")
                if all(
                    (c[side][j]["pass5"] if key == "fixed" else c[side][j]["by_top"][key])
                    for side in ("place", "depth")
                )
            ]
            for key in ("fixed", "pass_all", "pass_any")
        }
        out[k] = c
    return out


def strips(m, record):
    rows = np.arange(len(m))[:, None]
    z = l.Z[None, :]
    allz = (z >= 1) & (z <= 50)
    keep = ~((rows >= 137) & (rows <= 143) & (z >= 9.4) & (z <= 11.9))
    masks = {
        "full": allz,
        "shallow": allz & (z < 15),
        "middle": (z >= 15) & (z < 30),
        "deep": allz & (z >= 30),
        "retained": allz & (z >= 15),
        "without_top": allz & keep,
    }
    out = {}
    for k, mask in masks.items():
        x = np.where(mask, m, 0.0).sum(1, dtype=float)
        scores = np.lib.stride_tricks.sliding_window_view(x, 29).sum(1)
        if k == "full":
            np.testing.assert_allclose(scores, record["profile"], rtol=1.0e-10, atol=1.0e-10)
        s = np.arange(len(scores))
        site = scores[120]
        dis = abs(s - 120) >= 29
        r = int((scores[dis] >= site - EPS).sum())
        win = np.flatnonzero(scores >= scores.max() - EPS)
        out[k] = dict(
            mass=float(site),
            rivals=int(ranks(scores)[120]),
            best=win.tolist(),
            maximum=float(scores.max()),
            disjoint=r,
            disjoint_max=float(scores[dis].max()),
            broad=bool(r == 0 and np.any(abs(win - 120) <= 14)),
        )
    np.testing.assert_allclose(
        out["full"]["mass"], sum(out[k]["mass"] for k in ["shallow", "middle", "deep"])
    )
    return out


def analyze(root):
    event = root / "line_extent.json"
    book = json.loads(event.read_bytes())
    out = {}
    for key, entry in book["variants"]["same"].items():
        stem = a.key("raw", l.R, entry["layout"], entry["algorithm"])
        cached = l.read(root / (stem + "_same.npz"))
        for run, r in entry["gates"].items():
            m = cached["b0.3_p" + run]
            old = r["extended"]
            out[key + "_" + run] = dict(
                hash=a.sha(m), strips=strips(m, old), levels=shapes(m, old["shapes"])
            )
    candidates = ("sign_5", "sign_10", "r66_5", "r66_10")

    def success(x, key):
        return [
            s
            for s in "ABC"
            if all(set(("2", "3")) <= set(x[k]["levels"][s]["both"][key]) for k in candidates)
        ]

    return dict(
        plan=PLAN,
        parent=l.PLAN,
        depth_grid="0.1 + 0.05*j metres. The 29-position comparison starts at 1 m.",
        rank_note="balanced uses minus the mean fraction of other offsets tying or beating each single level. pass_any and pass_all refer to tied maximizers of level 1, for one axis at a time. The dual-axis pass_any tally is marginal per level. Use the full lists before inferring joint success.",
        maps=out,
        lower={k: success(out, k) for k in ("fixed", "pass_all", "pass_any")},
        broad={
            b: all(out[k]["strips"][b]["broad"] for k in candidates)
            for b in out[candidates[0]]["strips"]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = analyze(args.out)
    dst = args.out / "level_transfer.json"
    if args.verify:
        assert report == json.loads(dst.read_bytes())
        print("verified", len(report["maps"]))
    else:
        a.write(dst, report)
    print(report["lower"], report["broad"])
