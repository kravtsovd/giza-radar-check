"""Power, clutter and unknown phase with unchanged peak and class rules.
Specification https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688527763
Read the same local mixtures as independent_phase.py and the corresponding hash manifests.
"""
import json, argparse
from pathlib import Path
import numpy as np
import independent_phase as test
from independent_phase import split, point, peak, geo, bp, loc, load

RULE = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688527763"
POWERS = [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300]
PHASES = np.arange(0, 360, 15)
LABELS = ["0", "1", "10", "four", "am"]


def search(scene, echo, amp, y, path, fc, check):
    # integrate the two power terms and complex interference separately. No subtraction of the recorded background, no dependence on a target depth in this search.
    z = scene.astype(complex)
    w = echo.astype(complex)
    r = (y - 2 + np.arange(-2, 3) * 16).repeat(5)
    cols = np.arange(0, 35, 8)

    def integrate(u):
        d = np.lib.stride_tricks.sliding_window_view(u, (5, 3))[:, cols]
        return np.sum(d, axis=(-1, -2))

    base = integrate(abs(z) ** 2)
    pointpower = integrate(abs(w) ** 2)
    cross = integrate(2 * z.conj() * w)
    a = np.arange(24, min(r.min(), len(base) - 1 - r.max()) // 2 + 1)
    i = np.tile(np.arange(5), 5)
    indices = [(r[:, None] + k * a, i[:, None]) for k in [-1, 1, -2, 2]]
    off = []
    win = []
    neg = []
    sign = []
    for j in range(0, len(amp), 12):
        c = amp[j : j + 12]
        v = base + abs(c)[:, None, None] ** 2 * pointpower + np.real(c[:, None, None] * cross)
        assert np.isfinite(v).all() and v.min() >= 0.0
        aa, bb, cc, dd = [v[:, u, b] for u, b in indices]
        power = np.sqrt(np.minimum(aa, bb) * np.minimum(cc, dd))
        top = power.max(2)
        rivals = top[:, np.arange(25) != 12].max(1)
        dist = a[power[:, 12].argmax(1)]
        best = top[:, 12] > rivals
        zz = y + dist[:, None] * np.array([-2, -1, 1, 2])
        x = z[zz, 17] + c[:, None] * w[zz, 17]
        x *= np.exp((-2j * np.pi * fc / geo.C) * (path[zz] - path[y]))
        pr = x[:, 0] * x[:, 3] * (x[:, 1] * x[:, 2]).conjugate()
        if check:
            for q in [0, len(c) - 1]:
                ref = peak.choose(z + c[q] * w, y)["two"]
                assert ref["offset"] == dist[q] and ref["wins"] == best[q]
                np.testing.assert_allclose(ref["power"], top[q, 12], atol=1.0e-18, rtol=1.0e-10)
                assert np.sign(test.close(x[q])) == np.sign(pr.real[q])
        off.extend(dist.tolist())
        win.extend(best.tolist())
        sign.extend(np.sign(pr.real).astype(int).tolist())
    return dict(d=np.array(off), wins=np.array(win), sign=np.array(sign))


def trial(bands, y, path, r, ref, prior, label, check):
    coeff = r["full_band_scale"] * np.sqrt(POWERS)[:, None] * np.exp(1j * np.deg2rad(PHASES))
    freq = r["centers_Hz"]
    out = {
        b: search(t["scene"], t[label], coeff.ravel(), y, path, freq[b], check and b == "full")
        for b, t in bands.items()
    }
    full = out["full"]
    d = full["d"]
    delta = np.stack([out[b]["d"] for b in ("low", "high")])
    e = delta - d
    q = delta - d * freq["full"] / np.array([freq[b] for b in ("low", "high")])[:, None]
    dif = (q * q - e * e).sum(0)
    temporal = (np.abs(q).max(0) <= 2) & (dif < 0)
    fixed = (np.abs(e).max(0) <= 2) & (dif > 0)
    depth = np.array(
        [geo.depth(w * ref["scale"]["Hz_per_row"] / ref["scale"]["Hz_per_index"]) for w in d]
    )
    gate = full["wins"] & (abs(depth - ref["depth_input_m"]) <= 2)
    phase = (full["sign"] < 0) & temporal
    am = (full["sign"] > 0) & temporal
    for power in (1, 100):
        j = POWERS.index(power) * len(PHASES)
        key = "mixed_" + str(power) + "_" + label
        for b, w in out.items():
            orig = r["trials"][key]["bands"][b]
            assert w["d"][j] == orig["offset"] and w["wins"][j] == orig["wins"], (
                r["block"],
                key,
                b,
            )
        v = prior["trials"][key]
        assert (v["model"] == "temporal") == temporal[j] and (v["model"] == "fixed") == fixed[j]
        assert (v["primary"] == "phase") == (full["sign"][j] < 0) and v["gate"] == gate[j]
    hit = gate & ({"am": am, "four": fixed}.get(label, phase))
    observed = dict(
        spatial=full["wins"],
        gate=gate,
        fixed=fixed & gate,
        temporal=temporal & gate,
        phase_without_label=phase & full["wins"],
        phase=phase & gate,
        amplitude=am & gate,
        call=hit,
    )
    ret = []
    for k, p in enumerate(POWERS):
        sl = slice(k * len(PHASES), (k + 1) * len(PHASES))
        counts = {name: int(v[sl].sum()) for name, v in observed.items()}
        ret.append(
            dict(
                power=p,
                counts=counts,
                passes=counts["call"] >= 23,
                masks={
                    name: "".join("1" if a else "0" for a in v[sl]) for name, v in observed.items()
                },
                d={b: t["d"][sl].tolist() for b, t in out.items()},
            )
        )
    return ret


def run_one(a, ref, row, g, gr, base, pinfo, info, previous, check):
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
    path = test.phase_path(g, gr, x)
    bands = {}
    for b in split.BANDS:
        cache = a.work / (stem + "_split_" + site + "_" + b + ".npz")
        assert peak.digest(cache) == row["files"][b]["sha256"]
        with np.load(cache, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        if b == "full":
            data["scene"] = base[:, x - 17 : x + 18]
            for i, k in enumerate(["0", "1", "10"]):
                data[k] = pt[i]
        bands[b] = data
    trials = {k: trial(bands, y, path, row, ref, previous, k, check) for k in LABELS}
    print(stem, site, *[sum(j["passes"] for j in v) for v in trials.values()], flush=True)
    return dict(block=stem, id=site, tests=trials)


def summarize(rows):
    table = {}
    for k in LABELS:
        seq = []
        for j, p in enumerate(POWERS):
            totals = {
                h: sum(r["tests"][k][j]["counts"][h] for r in rows)
                for h in rows[0]["tests"][k][j]["counts"]
            }
            ok = [
                sid
                for sid in peak.IDS
                if all(r["tests"][k][j]["passes"] for r in rows if r["id"] == sid)
            ]
            seq.append(dict(power=p, totals=totals, robust=ok))
        table[k] = seq

    def earliest(labels, no_false):
        for j, p in enumerate(POWERS):
            common = [
                sid
                for sid in peak.IDS
                if all(sid in r["robust"] for label in labels for r in table[label][j:])
            ]
            if len(common) < 3:
                continue
            if no_false and any(r["totals"]["phase"] for r in table["0"][j:]):
                continue
            return dict(power=p, common=common)
        return None

    cut = {label: earliest([label], False) for label in LABELS[1:]}
    cut["joint"] = earliest(["10", "four", "am"], True)
    return table, cut


def run(a):
    src = a.work / "independent_split.json"
    reference = a.work / "independent_peaks.json"
    split_rows = load(src)
    assert split_rows["plan"] == split.PLAN and split_rows["prior_sha256"] == peak.digest(reference)
    assert split_rows["code"] == bp.signature(split.CODE)
    refs = load(reference)["rows"]
    phase_path = a.work / "independent_phase.json"
    prev = load(phase_path)
    assert prev["source"] == peak.digest(src) and prev["plan"] == test.RULE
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
                verify = prev["rows"][j]
                assert (verify["block"], verify["id"]) == (stem, site)
                rows.append(run_one(a, refs[j], r, g, gr, base, pinfo, info, verify, j == 0))
                if a.short:
                    return
    assert len(rows) == 16
    table, cut = summarize(rows)
    print(cut)
    return dict(
        plan=RULE,
        phase=peak.digest(phase_path),
        thresholds=cut,
        table=table,
        rows=rows,
        phases=PHASES.tolist(),
        scope="Masks use 1 for a yes in phase order. A call is a gated phase sign after temporal scaling for 0, 1 and 10 mm, gated amplitude sign for am and a gated fixed spacing for four. A static call is false by construction. Site thresholds require 23 of 24 in each block at every power at or above the threshold. Only two dates.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "work"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--short", action="store_true")
    a = p.parse_args()
    r = run(a)
    if r:
        dest = a.work / "independent_power.json"
        if a.verify:
            assert r == load(dest)
            print("verified", peak.digest(dest))
        else:
            bp.write(dest, r)
