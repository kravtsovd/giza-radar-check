"""Evaluate a frozen list of distance predictions against SEG-Y locations.
https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688036156
Only this step reads geometry. Inputs https://doi.org/10.25928/960y-8w55
"""
from pathlib import Path
import numpy as np
import json, argparse, struct
from scipy.stats import spearmanr
from predict import METHODS, PLAN, LINES, KNOWN, OFFSETS, digest


def geometry(path):
    raw = path.read_bytes()
    p = 3600
    coords = {}
    while p < len(raw):

        def unpack(fmt, offset):
            return struct.unpack_from(">" + fmt, raw, p + offset)

        k = unpack("i", 12)[0]
        h, v = unpack("hh", 68)

        def scale(x, c):
            return x * (c or 1) if c >= 0 else x / abs(c)

        sx, sy, gx, gy = unpack("iiii", 72)
        rz, sz = unpack("ii", 40)
        assert unpack("h", 88)[0] in (0, 1)
        dx, dy, dz = scale(gx - sx, v), scale(gy - sy, v), scale(rz - sz, h)
        coords[k] = (dx, dy, dz)
        p += 240 + 4 * unpack("H", 114)[0]
    assert p == len(raw)
    return coords


def summarize(rows):
    real = np.array([q["distance"] for q in rows])
    result = {"n": len(real)}
    if not len(real):
        return result
    result["span"] = [float(real.min()), float(real.max())]
    result["models"] = {}
    for k in [*METHODS, "constant", "archive"]:
        forecast = np.array([r["m"][k] for r in rows])
        err = forecast - real
        cor = (
            float(spearmanr(forecast, real).statistic)
            if np.ptp(forecast) > 0 and np.ptp(real) > 0
            else None
        )
        result["models"][k] = dict(
            rho=cor,
            mae=float(abs(err).mean()),
            bias=float(err.mean()),
            median=float(np.median(abs(err))),
            within=int((abs(err) <= 5.0).sum()),
            worst=float(abs(err).max()),
        )
    m = result["models"]
    p = m["pilot"]
    result["pass"] = bool(
        p["within"] * 4 >= len(real) * 3
        and all(p["mae"] < m[k]["mae"] for k in ("reverse", "phase_removed", "constant"))
    )
    return result


def run(root, picks, expected):
    assert digest(picks) == expected
    pred = json.loads(picks.read_bytes())
    assert pred["plan"] == PLAN and pred["calibration"]["known"] == KNOWN
    coeff = pred["calibration"]
    output = {}
    for line in LINES:
        book = pred["lines"][line]
        path = root / book["source"]
        assert digest(path) == book["raw"]
        loc = geometry(path)
        rows = []
        known = []
        for q in book["rows"]:
            k = q["channel"]
            xyz = loc[k]
            d = float(np.sqrt(np.sum(np.square(xyz))))
            values = dict(
                channel=k,
                xyz=list(xyz),
                distance=d,
                m={
                    **q["m"],
                    "archive": q["archive_peak"] * coeff["slope_m_ms"] + coeff["intercept_m"],
                    "constant": coeff["constant"],
                },
            )
            if line == "SL-2aS" and k in KNOWN:
                known.append(values)
            else:
                rows.append(values)
        if known:
            np.testing.assert_allclose([r["distance"] for r in known[:3]], OFFSETS)
        arch = book["rows"]
        summary = {}
        for s in ("r_125ms", "r_2s"):
            v = [q[s] for q in arch if q[s] != None]
            summary[s] = dict(
                n=len(v), minimum=min(v) if v else None, above99=sum(k >= 0.99 for k in v)
            )
        summary["same"] = sum(q["lag_ms"]["pilot"] == q["archive_peak"] for q in arch)
        summary["n"] = len(arch)
        summary["zero"] = sum(q["raw_zero"] or q["archive_zero"] for q in arch)
        res = dict(
            processing=summary,
            training_seen=known,
            all=summarize(rows),
            near=summarize([v for v in rows if v["distance"] <= 25]),
            far=summarize([v for v in rows if v["distance"] > 25]),
            rows=rows,
        )
        output[line] = res
        r = res["all"]
        print(
            line,
            r["n"],
            r["pass"],
            summary["same"],
            summary["zero"],
            [(k, round(s["mae"], 3), s["within"]) for k, s in r["models"].items()],
        )
    return dict(
        plan=PLAN,
        seal=expected,
        lines=output,
        transfer=all(output[k]["all"]["pass"] for k in LINES[1:]),
        scope="Offsets are 3D distances in metres from header differences. Correlation peaks are not certified arrivals. No per-line fitting. Null or repeated traces are retained. No inference to Egypt.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("picks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(a.root, a.picks, a.expected)
    if a.verify:
        assert r == json.loads(a.out.read_bytes())
        print("verified", r["transfer"])
    else:
        a.out.write_text(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
