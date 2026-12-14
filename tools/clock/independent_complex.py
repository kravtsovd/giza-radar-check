"""Stationary point with two complex modulation components. No movement.
Plan https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688579876. See independent_split.py for input sources.
"""
from pathlib import Path
import argparse, hashlib, json, time, tempfile
import numpy as np
import independent_power as pc
from independent_power import test, split, point, peak, geo, bp, loc, load

RULE = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688579876"
CODE = split.CODE + ("independent_phase.py", "independent_power.py", "independent_complex.py")


def modulation(g, d, i, meta):
    z = geo.geometry(g, d["position"][i, loc.TARGET], d["b"])
    phase = d["rate"][i, loc.TARGET] * geo.path_index(meta["depth_m"])
    x = z["time"].argsort()
    t = z["time"][x]
    q = phase[x]
    tau = g["t"]
    j = np.clip(np.searchsorted(t, tau) - 1, 0, len(t) - 2)
    theta = q[j] + (q[j + 1] - q[j]) * (tau - t[j]) / (t[j + 1] - t[j])
    h = 1 + 0.5j * np.cos(theta) + 0.5 * np.cos(2 * theta)
    h /= np.sqrt(np.mean(abs(h) ** 2))
    assert np.isclose((abs(h) ** 2).mean(), 1.0)
    assert np.max(abs(h)) < 2.0
    return h


def focus(g, gr, raw, delta, phasor, col, band, add, mini):
    data, amp, step, _ = raw
    n, N, _ = data.shape
    if mini:
        n = 32
    length = N if band == "full" else N // 4
    lo = N - length if band == "high" else 0
    assert length % 2 == 0 and N % 4 == 0
    center = g["fc"] + (lo + length // 2 - N // 2) * step
    F = center + step * (np.arange(length) - length // 2)
    x = np.ascontiguousarray(gr["x"][col - 17 : col + 18])
    y = np.ascontiguousarray(gr["y"][: gr["rows"]])
    local = {**gr, "x": x, "y": y}
    coeff = bp.paths(g, gr)
    M = 8 * length
    per = step * M / geo.C
    turn = center / geo.C
    dummy = np.zeros(1, np.complex64)
    win = np.hamming(length).astype(np.float32)
    image = np.zeros((len(y), len(x)), np.complex64)
    errors = []
    # one waveform per pulse, identical across carrier bins. The unmodified path is static. Under this convention the focus call applies the remaining weight.
    for a in range(0, n, 32):
        b = min(n, a + 32)
        w = amp[a:b]
        profile = point.echo(delta[a:b], F, w * phasor[a:b], win)
        if a in (0, (n // 64) * 32, n - 32):
            v = point.echo(delta[a:b], F, w, win)
            e = float(abs(v * phasor[a:b, None] - profile).max() / (w.max() * win.sum()))
            assert e < 3.0e-6
            direct = point.direct(v, delta[a:b], F, w, win.astype(float), step)
            errors.append([a, e, direct])
        code = add(
            b - a, len(y), len(x), M, x, y, coeff[a:b], profile, w, per, turn, image, dummy, 0
        )
        assert code == 0
        if a == 0:
            check = bp.direct_check(local, profile, coeff[a:b], w, per, turn, image, dummy, False)
    assert np.isfinite(image).all()
    return image, dict(center=center, pulses=n, checks=errors, direct=check)


def source(a, g, gr, raw, add, ref, info, i):
    d = loc.positions(g)
    delta, meta = point.trial(g, d, gr, i)
    m = modulation(g, d, i, meta)
    source = ref["block"] + "_complex_" + ref["id"]
    path = a.work / (source + ".npz")
    support = path.with_suffix(".json")
    tag = dict(
        code=bp.signature(CODE),
        input=info["npz"],
        data=info["signal_sha256"],
        id=ref["id"],
        position=meta,
    )
    if path.is_file() and support.is_file() and not a.short:
        checks = load(support)
        assert checks["sha256"] == peak.digest(path)
        assert all(checks[k] == v for k, v in tag.items())
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
    else:
        assert add is not None and raw is not None
        data = {}
        check = {}
        for band in split.BANDS:
            im, q = focus(g, gr, raw, delta[0], m, ref["rc"][1], band, add, a.short)
            assert q["center"] == ref["centers_Hz"][band]
            data[band] = im
            check[band] = q
        if a.short:
            print(check)
            return None, None
        bp.save(path, **data)
        checks = dict(**tag, sha256=peak.digest(path), checks=check)
        bp.write(support, checks)
    return data, checks


def inspect(a, g, gr, base, ref, origin, data):
    y, x = ref["rc"]
    path = test.phase_path(g, gr, x)
    bands = {}
    for b in split.BANDS:
        if b == "full":
            bg = base[:, x - 17 : x + 18]
        else:
            src = a.work / (ref["block"] + "_split_" + ref["id"] + "_" + b + ".npz")
            assert peak.digest(src) == ref["files"][b]["sha256"]
            with np.load(src, allow_pickle=False) as f:
                bg = f["scene"]
        bands[b] = dict(scene=bg, complex=data[b])
    direct = {}
    phase = {}
    for u in (1, 100):
        key = f"mixed_{u}_complex"
        v = {}
        s = {}
        for b, images in bands.items():
            z = (
                images["scene"]
                + np.float32(ref["full_band_scale"] * np.sqrt(u)) * images["complex"]
            )
            v[b] = peak.choose(z, y)["two"]
            s[b] = test.one(z, y, v[b], ref["centers_Hz"][b], path)
        direct[key] = split.classify(v, ref["centers_Hz"], origin["scale"], origin["depth_input_m"])
        phase[key] = dict(
            primary=s["full"]["label"],
            model=direct[key]["model"],
            gate=direct[key]["gate"],
            bands=s,
        )
    curve = pc.trial(
        bands, y, path, dict(ref, trials=direct), origin, dict(trials=phase), "complex", True
    )
    return dict(direct=direct, phase=phase, curve=curve)


def run(a):
    original = a.work / "independent_split.json"
    first = load(original)
    prior = load(a.work / "independent_peaks.json")
    assert first["plan"] == split.PLAN and first["code"] == bp.signature(split.CODE)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        add = None if a.verify else bp.load_cpp(td)
        for day in geo.DAY:
            for start in bp.CFG["initial"]:
                g = geo.fields(a.cache, day, start)
                gr = bp.grid(g, loc.positions(g)["s"])
                stem = f"{day}_{start}_image"
                bg = a.work / (stem + ".npz")
                info = load(bg.with_suffix(".json"))
                assert info["npz"] == peak.digest(bg) and info["pvp_sha256"] == g["hash"]
                with np.load(bg, allow_pickle=False) as f:
                    base = f["image"][: gr["rows"]]
                raw = None
                if not a.verify:
                    raw = bp.inputs(a.cache, day, a.raw, g)
                    assert info["signal_offset"] == raw[-1] and info["count"] == len(raw[0])
                    if not a.short:
                        chk = hashlib.sha256()
                        for j in range(0, len(raw[0]), 128):
                            chk.update(raw[0][j : j + 128].tobytes())
                        assert chk.hexdigest() == info["signal_sha256"]
                for n, name in enumerate(peak.IDS):
                    before = time.monotonic()
                    j = len(rows)
                    ref = first["rows"][j]
                    assert ref["id"] == name and ref["block"] == stem
                    data, meta = source(a, g, gr, raw, add, ref, info, n * 5)
                    if a.short:
                        return
                    results = inspect(a, g, gr, base, ref, prior["rows"][j], data)
                    rows.append(dict(id=name, block=stem, inputs=meta, **results))
                    print(stem, name, round(time.monotonic() - before, 2), flush=True)
    report = []
    for i, p in enumerate(pc.POWERS):
        total = {
            k: sum(t["curve"][i]["counts"][k] for t in rows) for k in rows[0]["curve"][i]["counts"]
        }
        robust = [s for s in peak.IDS if all(r["curve"][i]["passes"] for r in rows if s == r["id"])]
        report.append(
            dict(
                power=p,
                phase_false=total["phase"],
                zero=sum(r["curve"][i]["masks"]["phase"][0] == "1" for r in rows),
                totals=total,
                robust=robust,
            )
        )
    threshold = next(
        (
            r["power"]
            for i, r in enumerate(report)
            if sum(all(s in v["robust"] for v in report[i:]) for s in peak.IDS) >= 3
        ),
        None,
    )
    print("threshold", threshold, [(r["power"], r["phase_false"], r["zero"]) for r in report])
    return dict(
        rule=RULE,
        source=peak.digest(original),
        summary=report,
        threshold=threshold,
        phases=pc.PHASES.tolist(),
        rows=rows,
        caveat="Counterexample, not an observed mechanism. A stationary position may have complex modulation common to all radar frequencies. It has no imposed path motion. The only varying phases are the waveform and the reference offset.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "work", "raw"]:
        p.add_argument("--" + name, type=Path, required=name != "raw")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--short", action="store_true")
    a = p.parse_args()
    assert a.verify or a.raw
    r = run(a)
    if r:
        f = a.work / "independent_complex.json"
        if a.verify:
            assert load(f) == r
            print("verified", peak.digest(f))
        else:
            bp.write(f, r)
