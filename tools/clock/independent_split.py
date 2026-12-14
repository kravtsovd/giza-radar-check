"""Test a spatial pattern and a time-modulated target on equal reference power.
Plan https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687311912
Inputs: the same Capella CPHD recordings and the archived point and peak checks.
The two dates and band parameters are read from the pulse headers, never inferred from the outputs.
"""
from pathlib import Path
import argparse
import hashlib
import json
import tempfile
import time
import numpy as np
from scipy import fft
import independent_point as point
import independent_peaks as peak
from independent_point import geo, bp, loc

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687311912"
LABELS = ("scene", "0", "1", "10", "four", "am")
BANDS = ("full", "low", "high")
CODE = point.FILES + ("independent_peaks.py", "independent_split.py")


def load(path):
    return json.loads(path.read_bytes())


def delays(g, d, gr, i, spacing):
    # fixed scatterers have fixed coordinates within a pulse block. Path differences still change on every transmit and receive.
    base, meta = point.trial(g, d, gr, i)
    y, x = meta["rc"]
    spot = gr["x"][x] * gr["u"] + gr["y"][y] * g["az"]

    def path(n):
        target = spot + n * spacing * g["az"]
        return sum(
            np.linalg.norm(src - target, axis=1) - np.linalg.norm(src, axis=1)
            for src in (g["p"], g["q"])
        )

    np.testing.assert_array_equal(base[0], path(0))
    grid = np.stack([path(n) for n in [-2, -1, 1, 2]])
    # Independent interpolation of the angle with explicit linear end extensions.
    t = g["t"]
    h = geo.geometry(g, d["position"][i, loc.TARGET], d["b"])
    q = h["time"].argsort()
    tau = h["time"][q]
    angle = d["rate"][i, loc.TARGET][q] * geo.path_index(meta["depth_m"])
    phase = np.interp(t, tau, angle)
    for j, k, s in [(0, 1, t < tau[0]), (-1, -2, t > tau[-1])]:
        phase[s] = angle[j] + (t[s] - tau[j]) * (angle[j] - angle[k]) / (tau[j] - tau[k])
    test = spot + 0.01 * (np.cos(phase)[:, None] * gr["u"] + np.sin(phase)[:, None] * g["az"])
    delta = sum(
        np.linalg.norm(src - test, axis=1) - np.linalg.norm(src, axis=1) for src in (g["p"], g["q"])
    )
    np.testing.assert_allclose(delta, base[2], atol=1e-8, rtol=0)
    am = 1 + 0.5 * np.cos(phase) + 0.5 * np.cos(2 * phase)
    assert am.min() > 0
    am /= np.sqrt(np.mean(am**2))
    return base, grid, am, meta


def four(delta, F, weight, win, check):
    # Coherent sum before the transform. Each of the four unit scatterers gets half amplitude.
    c = -2j * np.pi / geo.C
    z = sum(np.exp(c * x[:, None] * F) for x in delta) * 0.5
    z = np.asarray(z * win * weight[:, None], np.complex64)
    n, N = z.shape
    p = np.zeros((n, 8 * N), np.complex64)
    p[:, : N // 2] = z[:, N // 2 :]
    p[:, -(N // 2) :] = z[:, : N // 2]
    out = fft.ifft(p, axis=1, norm="forward", overwrite_x=True, workers=1)
    err = None
    if check:
        alt = sum(point.echo(x[:2], F, weight[:2], win) for x in delta) * 0.5
        err = float(abs(alt - out[:2]).max() / (weight.max() * win.sum()))
        assert err < 2e-6
    return out, err


def band(g, gr, tape, pars, col, band, add, divisor, mini):
    raw, amp, step, _ = tape
    n, N, _ = raw.shape
    if mini:
        n = 32
    length = N if band == "full" else N // 4
    lo = N - length if band == "high" else 0
    assert length % 2 == 0 and N % 4 == 0
    fc = g["fc"] + (lo + length // 2 - N // 2) * step
    F = fc + step * (np.arange(length) - length // 2)
    np.testing.assert_allclose(
        F, g["fc"] + step * (np.arange(lo, lo + length) - N // 2), rtol=2e-15
    )
    coeff = bp.paths(g, gr)
    x = np.ascontiguousarray(gr["x"][col - 17 : col + 18])
    y = np.ascontiguousarray(gr["y"][: gr["rows"]])
    local = {**gr, "x": x, "y": y}
    M = 8 * length
    per = step * M / geo.C
    turn = fc / geo.C
    dummy = np.zeros(1, np.complex64)
    win = np.hamming(length).astype(np.float32)
    base, fixed, am, meta = pars
    cases = LABELS[4:] if band == "full" else LABELS
    data = {k: np.zeros((len(y), len(x)), np.complex64) for k in cases}
    checks = {}
    for a in range(0, n, 32):
        b = min(n, a + 32)
        w = amp[a:b]
        for key, image in data.items():
            aux = None
            if key == "scene":
                q = bp.profiles(raw[a:b, lo : lo + length], w, win, 2)
            elif key == "four":
                q, aux = four(fixed[:, a:b], F, w, win, a == 0)
            else:
                weight = w if key != "am" else w * am[a:b]
                z = base[{"0": 0, "1": 1, "10": 2, "am": 0}[key], a:b]
                q = point.echo(z, F, weight, win)
                if a == 0:
                    aux = point.direct(q, z, F, weight, win.astype(float), step)
            rc = add(b - a, len(y), len(x), M, x, y, coeff[a:b], q, w, per, turn, image, dummy, 0)
            if rc:
                raise ArithmeticError(rc)
            if a == 0:
                checks[key] = dict(
                    direct=bp.direct_check(local, q, coeff[a:b], w, per, turn, image, dummy, False),
                    profile_error=aux,
                )
            del q
    if "scene" in data:
        data["scene"] /= np.float32(divisor)
    info = dict(
        first=lo,
        count=length,
        Hz=float(fc),
        bandwidth_Hz=float(step * length),
        pulses=n,
        checks=checks,
        am_range=[float(am.min()), float(am.max())],
    )
    return data, info


def one_band(args, g, gr, tape, pars, x, bnd, add, info, stem, ref, measured, pt):
    path = args.work / (stem + "_split_" + ref["id"] + "_" + bnd + ".npz")
    details = path.with_suffix(".json")
    key = dict(
        code=bp.signature(CODE),
        inputs=ref["inputs"],
        image=info["npz"],
        step_rows=ref["offset_input_rows"],
        source=info["signal_sha256"],
        band=bnd,
        site=ref["id"],
    )
    if not args.mini and path.is_file() and details.is_file():
        meta = load(details)
        assert all(meta[k] == v for k, v in key.items()) and peak.digest(path) == meta["sha256"]
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
    else:
        assert (
            tape is not None and add is not None and not args.verify
        ), "Missing quarter-band cache"
        data, diagnostics = band(
            g, gr, tape, pars, x, bnd, add, info["normalized"]["image"]["max_abs"], args.mini
        )
        meta = dict(**key, diagnostics=diagnostics)
        if not args.mini:
            bp.save(path, **data)
            meta["sha256"] = peak.digest(path)
            bp.write(details, meta)
    if bnd == "full":
        data["scene"] = measured[:, x - 17 : x + 18]
        for m, k in enumerate(["0", "1", "10"]):
            data[k] = pt[m]
    assert set(data) == set(LABELS)
    assert all(u.shape == (gr["rows"], 35) and np.isfinite(u).all() for u in data.values())
    return data, meta


def classify(result, centers, sc, depth):
    # The estimator and the comparator get no intended label. Inspect the label only as a separate gate.
    v = result["full"]
    d = v["offset"]
    q = np.array([result[k]["offset"] for k in ("low", "high")])
    fit = d * centers["full"] / np.array([centers[k] for k in ("low", "high")])
    residuals = {"fixed": q - d, "temporal": q - fit}
    err = {k: float(t @ t) for k, t in residuals.items()}
    win = min(err, key=err.get)
    if err["fixed"] == err["temporal"] or max(abs(residuals[win])) > 2:
        win = "undecided"
    hz = d * sc["Hz_per_row"]
    z = geo.depth(hz / sc["Hz_per_index"])
    gate = bool(abs(z - depth) <= 2 and v["wins"])
    return dict(
        model=win,
        gate=gate,
        conditional_label_m=float(z),
        full_Hz=float(hz),
        quarters_win=all(result[k]["wins"] for k in ("low", "high")),
        offset_sse=err,
        temporal_prediction=fit.tolist(),
        bands=result,
    )


def run_one(args, g, d, gr, tape, add, stem, i, info, measured, point_info, ref):
    y, x = ref["site_rc"]
    assert ref["block"] == stem and ref["id"] == peak.IDS[i // 5]
    np.testing.assert_array_equal([y, x], d["pixels"][i, loc.TARGET])
    spacing = ref["scale"]["spacing_m"] * ref["offset_input_rows"]
    pars = delays(g, d, gr, i, spacing)
    prev = point_info["sites"][i // 5]
    assert (
        prev["position"]["id"] == ref["id"] and prev["position"]["depth_m"] == ref["depth_input_m"]
    )
    path = args.work / (stem + "_point_" + ref["id"] + ".npz")
    assert ref["inputs"] == [info["npz"], peak.digest(path)]
    with np.load(path, allow_pickle=False) as f:
        np.testing.assert_allclose(pars[0], f["delay"], rtol=0, atol=1e-8)
        ix = np.searchsorted(f["cols"], np.arange(x - 17, x + 18))
        np.testing.assert_array_equal(f["cols"][ix], np.arange(x - 17, x + 18))
        pt = f["images"][:, : gr["rows"], :][:, :, ix]
    trials = {}
    meta = {}
    centers = {}
    for bnd in BANDS:
        t0 = time.monotonic()
        data, meta[bnd] = one_band(
            args, g, gr, tape, pars, x, bnd, add, info, stem, ref, measured, pt
        )
        centers[bnd] = meta[bnd]["diagnostics"]["Hz"]
        if args.mini:
            print("mini", bnd, centers[bnd], meta[bnd]["diagnostics"]["checks"])
            continue
        for k in LABELS:
            for strength in [0] if k == "scene" else [1, 100]:
                case = "scene" if not strength else "mixed_" + str(strength) + "_" + k
                mixed = data["scene"]
                if strength:
                    mixed = (
                        mixed + np.float32(prev["equal_power_scale"] * np.sqrt(strength)) * data[k]
                    )
                v = peak.choose(mixed, y)["two"]
                if case in ref["trials"] and bnd == "full":
                    prior = ref["trials"][case]["two"]
                    for key in v:
                        if isinstance(v[key], float):
                            np.testing.assert_allclose(v[key], prior[key], rtol=1e-10, atol=1e-30)
                        else:
                            assert v[key] == prior[key], key
                trials.setdefault(case, {})[bnd] = v
        print(stem, ref["id"], bnd, round(time.monotonic() - t0, 2), flush=True)
    return dict(
        block=stem,
        id=ref["id"],
        rc=[y, x],
        full_band_scale=prev["equal_power_scale"],
        nominal_depth_m=ref["depth_input_m"],
        nominal_spacing_m=spacing,
        centers_Hz=centers,
        files=meta,
        trials={
            k: classify(v, centers, ref["scale"], ref["depth_input_m"]) for k, v in trials.items()
        },
    )


def summary(rows):
    out = {}
    for case in rows[0]["trials"]:
        items = [r["trials"][case] for r in rows]
        gate = sum(x["gate"] for x in items)
        cols = {}
        for status in ("temporal", "fixed", "undecided"):
            m = [x["model"] == status for x in items]
            selected = [k and x["gate"] for k, x in zip(m, items)]
            labels = [
                name
                for name in peak.IDS
                if all(ok for ok, r in zip(selected, rows) if r["id"] == name)
            ]
            cols[status] = dict(count=sum(m), gated=sum(selected), repeated=labels)
        out[case] = dict(full=gate, quarter_wins=sum(x["quarters_win"] for x in items), **cols)
    repeat = [
        k
        for k in peak.IDS
        if k in out["mixed_100_10"]["temporal"]["repeated"]
        and k in out["mixed_100_four"]["fixed"]["repeated"]
    ]
    return out, repeat


def run(args):
    pre = args.work / "independent_peaks.json"
    first = load(pre)
    assert first["plan"] == peak.PLAN
    rows = []
    with tempfile.TemporaryDirectory() as td:
        add = None if args.verify else bp.load_cpp(td)
        for day in geo.DAY:
            for start in bp.CFG["initial"]:
                stem = f"{day}_{start}_image"
                g = geo.fields(args.cache, day, start)
                d = loc.positions(g)
                gr = bp.grid(g, d["s"])
                src = args.work / (stem + ".npz")
                info = load(src.with_suffix(".json"))
                assert info["pvp_sha256"] == g["hash"] and info["native_rows"] == gr["rows"]
                assert info["code"] == bp.signature() and info["npz"] == peak.digest(src)
                assert first["inputs"][stem] == [g["url"], info["signal_sha256"], g["hash"]]
                point_info = load(args.work / (stem + "_point.json"))
                with np.load(src, allow_pickle=False) as f:
                    measured = f["image"][: gr["rows"]]
                tape = None
                if not args.verify:
                    tape = bp.inputs(args.cache, day, args.raw, g)
                    raw, amp, step, off = tape
                    assert info["signal_offset"] == off and info["count"] == len(raw)
                    if not args.mini:
                        sig = hashlib.sha256()
                        for j in range(0, len(raw), 128):
                            sig.update(raw[j : j + 128].tobytes())
                        assert sig.hexdigest() == info["signal_sha256"]
                for i in range(0, 20, 5):
                    ref = first["rows"][len(rows)]
                    rows.append(
                        run_one(args, g, d, gr, tape, add, stem, i, info, measured, point_info, ref)
                    )
                    if args.mini:
                        return
    assert len(rows) == 16
    table, match = summary(rows)
    for k, v in table.items():
        print(
            k,
            v["full"],
            v["quarter_wins"],
            *[v[s]["gated"] for s in ["temporal", "fixed", "undecided"]],
        )
    out = dict(
        plan=PLAN,
        peak_plan=peak.PLAN,
        prior_sha256=peak.digest(pre),
        inputs=first["inputs"],
        code=bp.signature(CODE),
        meaning="A temporal decision concerns modulation vs the four engineered stationary points within one block. Both amplitude and path modulation can make temporal peaks. No real label is known in the unmodified scene.",
        selected=match,
        passed=len(match) >= 3,
        summary=table,
        rows=rows,
    )
    print("common", match)
    dest = args.work / "independent_split.json"
    if args.verify:
        assert load(dest) == out
        print("verified", peak.digest(dest))
    else:
        bp.write(dest, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "work", "raw"):
        p.add_argument("--" + k, type=Path, required=k != "raw")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--mini", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    assert args.raw or args.verify
    run(args)
