"""Use the relative phase of two opposite harmonic pairs.
Plan https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688317884
Inputs and source blocks as in independent_split.py. No refocus, no additional candidate search.
"""
import numpy as np
import json, argparse
from pathlib import Path
import independent_split as split
from independent_split import point, peak, geo, bp, loc, load

RULE = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688317884"


def close(z):
    # multiplying one pair by the conjugate of the other cancels a constant echo phase and any phase linear in row. It does not cancel quadratic focus.
    prod = z[0] * z[3] * (z[1] * z[2]).conjugate()
    if abs(prod) == 0:
        return None
    value = prod.real / abs(prod)
    alt = np.cos(np.angle(z) @ np.array([-1.0, 1.0, 1.0, -1.0]))
    np.testing.assert_allclose(alt, value, atol=1.0e-10)
    return float(value)


def sign(x):
    return "unknown" if x is None or x == 0 else ("phase" if x < 0 else "amplitude")


def vote(a):
    for k in ["phase", "amplitude"]:
        if a.count(k) >= 2:
            return k
    return "unknown"


def one(img, y, band, fc, path):
    ans = peak.choose(img, y)["two"]
    assert ans["offset"] == band["offset"] and ans["wins"] == band["wins"]
    d = ans["offset"]
    indices = y + np.array([-2, -1, 1, 2]) * d
    assert min(indices) >= 0 and max(indices) < len(img)
    z = img[indices, 17].astype(np.complex128)
    phi = (2 * np.pi * fc / geo.C) * (path[indices] - path[y])
    w = z * np.exp(-1j * phi)
    u, v = close(z), close(w)
    np.testing.assert_allclose(close(w * np.exp(1j * (0.237 + indices * 0.003))), v, atol=1.0e-8)
    return dict(
        spacing=d,
        power_pair=ans["power"],
        raw=u,
        focus=v,
        label=sign(v),
        uncorrected=sign(u),
        path_phase=phi.tolist(),
        absolute=np.abs(z).tolist(),
        angles=np.angle(z).tolist(),
    )


def phase_path(g, gr, x):
    c = len(g["p"]) // 2
    pos = gr["x"][x] * gr["u"] + gr["y"][: gr["rows"], None] * g["az"]
    path = sum(np.linalg.norm(h[c] - pos, axis=1) for h in (g["p"], g["q"]))
    assert len(path) == gr["rows"] and np.isfinite(path).all()
    return path


def run_one(a, ref, row, g, gr, base, pinfo, info):
    y, x = row["rc"]
    stem, site = row["block"], row["id"]
    assert ref["id"] == site and ref["block"] == stem
    src = a.work / (stem + "_point_" + site + ".npz")
    assert ref["inputs"] == [info["npz"], peak.digest(src)]
    pos = peak.IDS.index(site)
    prev = pinfo["sites"][pos]
    assert prev["equal_power_scale"] == row["full_band_scale"]
    with np.load(src, allow_pickle=False) as f:
        ix = np.searchsorted(f["cols"], np.arange(x - 17, x + 18))
        np.testing.assert_array_equal(f["cols"][ix], np.arange(x - 17, x + 18))
        pt = f["images"][:, : gr["rows"], :][:, :, ix]
    path = phase_path(g, gr, x)
    trial = {k: {} for k in row["trials"]}
    for b in split.BANDS:
        cache = a.work / (stem + "_split_" + site + "_" + b + ".npz")
        assert peak.digest(cache) == row["files"][b]["sha256"]
        with np.load(cache, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        if b == "full":
            data["scene"] = base[:, x - 17 : x + 18]
            for i, k in enumerate(["0", "1", "10"]):
                data[k] = pt[i]
        for name, v in row["trials"].items():
            signal = data["scene"]
            if name != "scene":
                _, strength, k = name.split("_")
                signal = (
                    signal
                    + np.float32(prev["equal_power_scale"] * np.sqrt(int(strength))) * data[k]
                )
            trial[name][b] = one(signal, y, v["bands"][b], row["centers_Hz"][b], path)
    out = {}
    for name, h in trial.items():
        source = row["trials"][name]
        out[name] = dict(
            primary=h["full"]["label"],
            plain=h["full"]["uncorrected"],
            vote=vote([v["label"] for v in h.values()]),
            spatial=source["bands"]["full"]["wins"],
            gate=source["gate"],
            model=source["model"],
            bands=h,
        )
    return dict(block=stem, id=site, trials=out)


def summarize(rows):
    def table(items, tag, gate):
        valid = [
            v
            for v in items
            if (gate == "all" or v["gate"] and (gate == "gated" or v["model"] == "temporal"))
        ]
        return {c: sum(v[tag] == c for v in valid) for c in ["phase", "amplitude", "unknown"]}

    def joint(tag, require_time):
        keep = []
        for label in peak.IDS:
            current = [r["trials"] for r in rows if r["id"] == label]
            assert len(current) == 4

            def yes(v, c):
                return v["gate"] and v[tag] == c and (not require_time or v["model"] == "temporal")

            if all(
                yes(t["mixed_100_10"], "phase") and yes(t["mixed_100_am"], "amplitude")
                for t in current
            ):
                keep.append(label)
        return keep

    result = {}
    score = {}
    for tag in ["primary", "plain", "vote"]:
        result[tag] = {}
        for key in rows[0]["trials"]:
            items = [r["trials"][key] for r in rows]
            result[tag][key] = {k: table(items, tag, k) for k in ["all", "gated", "temporal"]}
        score[tag] = dict(joint=joint(tag, False), joint_temporal=joint(tag, True))
    return result, score


def run(a):
    src = a.work / "independent_split.json"
    reference = a.work / "independent_peaks.json"
    split_rows = load(src)
    assert split_rows["plan"] == split.PLAN and split_rows["prior_sha256"] == peak.digest(reference)
    assert split_rows["code"] == bp.signature(split.CODE)
    refs = load(reference)["rows"]
    rows = []
    for day in geo.DAY:
        for start in bp.CFG["initial"]:
            stem = f"{day}_{start}_image"
            g = geo.fields(a.cache, day, start)
            d = loc.positions(g)
            gr = bp.grid(g, d["s"])
            path = a.work / (stem + ".npz")
            info = load(path.with_suffix(".json"))
            assert info["npz"] == peak.digest(path) and info["pvp_sha256"] == g["hash"]
            pinfo = load(a.work / (stem + "_point.json"))
            with np.load(path, allow_pickle=False) as f:
                base = f["image"][: gr["rows"]]
            for site in peak.IDS:
                j = len(rows)
                r = split_rows["rows"][j]
                assert r["block"] == stem and r["id"] == site
                rows.append(run_one(a, refs[j], r, g, gr, base, pinfo, info))
    assert len(rows) == 16
    summary, joint = summarize(rows)
    print(joint)
    for key, t in summary["primary"].items():
        print(key, [(x["phase"], x["amplitude"]) for x in t.values()])
    return dict(
        plan=RULE,
        source=peak.digest(src),
        code=bp.signature(split.CODE + ("independent_phase.py",)),
        rows=rows,
        summary=summary,
        sites=joint,
        passed=len(joint["primary"]["joint"]) >= 3,
        meaning="Real part of normalized product of the order one pair times the conjugated order two pair. Remove central pulse path curvature first. Negative favors phase modulation for these ideal tones. Temporal gate also requires the predeclared carrier scaling. Direct observations are not assigned known mechanisms.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "work"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    dst = a.work / "independent_phase.json"
    out = run(a)
    if a.verify:
        assert out == load(dst)
    else:
        bp.write(dst, out)
