"""First-order sign versus a coherent center.
https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688723906
Inputs and hashes from independent_peaks, independent_split and independent_complex.
"""
import argparse
from pathlib import Path
import numpy as np
import independent_complex as comp
from independent_complex import test, split, point, peak, geo, bp, loc, load, pc

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688723906"
TYPES = ("0", "1", "10", "am", "four", "complex")
POWERS = pc.POWERS
PHASES = pc.PHASES
COUNT = len(PHASES)


# integrate the interference once for each kernel. Keep precisely the same spacing search interval as the two-harmonic study.
def search(scene, point, coeff, y, path, fc, check):
    z = scene.astype(complex)
    w = point.astype(complex)

    def window(a):
        return np.lib.stride_tricks.sliding_window_view(a, (5, 3))[:, ::8].sum((-1, -2))

    P = window(abs(z) ** 2)
    Q = window(abs(w) ** 2)
    U = window(2 * z.conj() * w)
    r = (y - 2 + np.arange(-2, 3) * 16).repeat(5)
    col = np.tile(np.arange(5), 5)
    d = np.arange(24, min(r.min(), len(P) - 1 - r.max()) // 2 + 1)
    i, j = (r[:, None] + k * d for k in [-1, 1])
    out = []
    for a in range(0, len(coeff), 12):
        c = coeff[a : a + 12]
        v = P + abs(c)[:, None, None] ** 2 * Q + np.real(c[:, None, None] * U)
        assert np.isfinite(v).all() and v.min() >= 0
        power = np.minimum(v[:, i, col[:, None]], v[:, j, col[:, None]])
        top = power.max(2)
        central = d[power[:, 12].argmax(1)]
        wins = top[:, 12] > np.delete(top, 12, axis=1).max(1)
        indices = y + central[:, None] * np.array([-1, 0, 1])
        x = z[indices, 17] + c[:, None] * w[indices, 17]
        x *= np.exp((-2j * np.pi * fc / geo.C) * (path[indices] - path[y]))
        sign = (x[:, 0] * x[:, 2] * x[:, 1].conj() ** 2).real
        if check:
            for q in {0, len(c) - 1}:
                ref = peak.choose(z + c[q] * w, y)["one"]
                assert ref["offset"] == central[q] and ref["wins"] == wins[q]
                np.testing.assert_allclose(ref["power"], top[q, 12], atol=1.0e-18, rtol=1.0e-10)
                if all(abs(x[q]) > 0):
                    assert np.sign(sign[q]) == np.sign(
                        np.cos(np.angle(x[q]) @ np.array([1.0, -2.0, 1.0]))
                    )
        out.extend(zip(central, wins, np.sign(sign)))
    return np.array(out).T


def inspect(bands, y, path, r, ref, label, check):
    is_scene = label == "scene"
    if is_scene:
        c = np.zeros(1, complex)
    else:
        c = (
            r["full_band_scale"] * np.sqrt(POWERS)[:, None] * np.exp(1j * np.deg2rad(PHASES))
        ).ravel()
    freq = r["centers_Hz"]
    ans = {
        b: search(v["scene"], v[label], c, y, path, freq[b], check or is_scene)
        for b, v in bands.items()
    }
    d, wins, sign = ans["full"]
    delta = np.stack([ans[b][0] for b in ("low", "high")])
    e = delta - d
    q = delta - d * freq["full"] / np.array([freq[b] for b in ("low", "high")])[:, None]
    dif = (q * q - e * e).sum(0)
    temporal = (np.abs(q).max(0) <= 2) & (dif < 0)
    fixed = (np.abs(e).max(0) <= 2) & (dif > 0)
    depth = np.array(
        [geo.depth(w * ref["scale"]["Hz_per_row"] / ref["scale"]["Hz_per_index"]) for w in d]
    )
    spatial = wins > 0
    gate = spatial & (abs(depth - ref["depth_input_m"]) <= 2)
    phase = (sign < 0) & temporal
    am = (sign > 0) & temporal
    if label in ["0", "1", "10", "scene"]:
        for power in [0] if is_scene else [1, 100]:
            l = 0 if is_scene else POWERS.index(power) * COUNT
            name = "scene" if is_scene else f"mixed_{power}_{label}"
            x = ref["trials"][name]["one"]
            assert x["wins"] == spatial[l] and x["offset"] == d[l] and x["both"] == gate[l]
    hit = gate & ({"am": am, "four": fixed}.get(label, phase))
    observed = dict(
        spatial=spatial,
        gate=gate,
        fixed=fixed & gate,
        temporal=temporal & gate,
        phase_without_label=phase & spatial,
        phase=phase & gate,
        amplitude=am & gate,
        call=hit,
    )
    ret = []
    for k, p in enumerate([0] if is_scene else POWERS):
        sl = slice(k * COUNT, (k + 1) * COUNT)
        counts = {name: int(v[sl].sum()) for name, v in observed.items()}
        ret.append(
            dict(
                power=p,
                counts=counts,
                passes=counts["call"] >= 23,
                masks={
                    name: "".join("1" if a else "0" for a in v[sl]) for name, v in observed.items()
                },
                d={b: t[0, sl].astype(int).tolist() for b, t in ans.items()},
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
    inp = a.work / (stem + "_complex_" + site + ".npz")
    meta = load(inp.with_suffix(".json"))
    assert (
        peak.digest(inp) == meta["sha256"]
        and meta["input"] == info["npz"]
        and meta["code"] == bp.signature(comp.CODE)
    )
    with np.load(inp, allow_pickle=False) as f:
        for k in split.BANDS:
            bands[k]["complex"] = f[k]
    trials = {k: inspect(bands, y, path, row, ref, k, check) for k in TYPES + ("scene",)}
    print(stem, site, *[sum(j["passes"] for j in v) for v in trials.values()], flush=True)
    return dict(block=stem, id=site, tests=trials)


def summarize(rows):
    table = {}
    for k in TYPES:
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

    cut = {label: earliest([label], False) for label in TYPES[1:]}
    cut["joint_1"] = earliest(["1", "four", "am"], True)
    cut["joint_10"] = earliest(["10", "four", "am"], True)
    table["scene"] = {
        k: sum(r["tests"]["scene"][0]["counts"][k] for r in rows)
        for k in rows[0]["tests"]["scene"][0]["counts"]
    }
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
        plan=PLAN,
        phase=peak.digest(phase_path),
        complex_source=peak.digest(a.work / "independent_complex.json"),
        code=bp.signature(comp.CODE + ("independent_first.py",)),
        thresholds=cut,
        table=table,
        rows=rows,
        phases=PHASES.tolist(),
        scope="Masks use 1 for a yes in phase order. A call is a gated phase sign after temporal scaling for 0, 1 and 10 mm, gated amplitude sign for am and a gated fixed spacing for four. Phase calls on a stationary point, including complex modulation, are false motion interpretations. Site thresholds require 23 of 24 in each block at every power at or above the threshold. Only two dates.",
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
        dest = a.work / "independent_first.json"
        if a.verify:
            assert r == load(dest)
            print("verified", peak.digest(dest))
        else:
            bp.write(dest, r)
