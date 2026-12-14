"""Complex path projection on actual pulse spectra.
Specification https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735
Conversion https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688883066
Run after independent_point.py and independent_peaks.py. An offline check rebuilds
the decisions from complex gains and the public geometry, with no phase-history export.
"""
from pathlib import Path
import argparse, ctypes, hashlib, json, subprocess, tempfile, time
import numpy as np
import independent_complex as comp
from independent_complex import test, split, point, peak, geo, bp, loc, load, pc

HERE = Path(__file__).resolve().parent
PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735"
POWERS = pc.POWERS + [10**k for k in range(3, 9)]
PHASE = np.exp(1j * np.deg2rad(pc.PHASES))
TYPES = ("movement", "stationary_copy", "static", "am", "complex", "four")
K0 = 2 * np.pi / geo.C


def compile_filter(folder):
    dest = Path(folder) / "range.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-shared",
            "-O3",
            "-fPIC",
            str(HERE / "independent_range.cpp"),
            "-o",
            str(dest),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(dest)).three
    p = ctypes.c_void_p
    fn.argtypes = [p, ctypes.c_int, ctypes.c_int, p, ctypes.c_double, ctypes.c_double, p]
    fn.restype = None
    return fn


def measure(fn, raw, L, fc, short):
    data, amp, df, off = raw
    N, K, _ = data.shape
    if short:
        N = 64
    S = np.zeros((N, 3), complex)
    L = np.ascontiguousarray(L[:, :N].T, dtype=np.float64)
    assert L.shape == (N, 3) and data.dtype.str == ">i2"
    for a in range(0, N, 64):
        buf = np.ascontiguousarray(data[a : a + 64], dtype=np.int16)
        fn(
            buf.ctypes.data,
            len(buf),
            K,
            L[a:].ctypes.data,
            (fc - df * (K // 2)) * K0,
            df * K0,
            S[a:].ctypes.data,
        )
    omega = K0 * (fc + df * (np.arange(K) - K // 2))
    err = 0.0
    for i in np.unique(np.linspace(0, N - 1, 15).round().astype(int)):
        z = data[i, :, 0].astype(float) + 1j * data[i, :, 1].astype(float)
        ref = (z * np.exp(1j * L[i, :, None] * omega)).mean(axis=1)
        err = max(err, float(np.max(abs(ref - S[i])) / np.mean(abs(z))))
    assert err < 2.0e-9, err
    return S * amp[:N, None], err


def literal(x):
    return [float(np.real(x)), float(np.imag(x))]


def from_pair(x):
    return complex(*x)


# the middle of a finite even grid is half a frequency bin below its nominal center.
def templates(base, grid, am, z, index, meta):
    fc, df, K = meta["fc"], meta["step"], meta["bins"]

    def rho(shift):
        u = shift * df / geo.C
        return np.exp(-1j * K0 * (fc - 0.5 * df) * shift) * np.sinc(K * u) / np.sinc(u)

    delta = base[index] - base[0]
    m = rho(delta)
    u = m - np.mean(m)
    nu = np.mean(abs(u) ** 2)
    v = 1.0 - abs(m) ** 2
    nv = np.mean(v)
    assert nu > 0 and nv > 0 and v.min() >= -2.0e-14

    def A(signal):
        return np.mean(u.conj() * signal) / nu

    def B(fast, slow):
        return np.mean(fast - m.conj() * slow) / nv

    fixed = grid - base[0]
    s0 = rho(fixed).sum(axis=0) * 0.5
    sd = rho(fixed - delta).sum(axis=0) * 0.5
    coeff = dict(
        movement=(A(m), B(1.0, m)),
        stationary_copy=(A(m), B(m.conj() * m, m)),
        static=(A(1.0), B(m.conj(), 1.0)),
        am=(A(am), B(m.conj() * am, am)),
        complex=(A(z), B(m.conj() * z, z)),
        four=(A(s0), B(sd, s0)),
    )
    np.testing.assert_allclose(
        [coeff["movement"], coeff["stationary_copy"], coeff["static"]],
        [[1, 1], [1, 0], [0, 0]],
        atol=2e-10,
        rtol=0,
    )
    # Compare the analytic averages with an explicit finite sum including the adversarial static array.
    idx = np.linspace(0, len(m) - 1, 11).round().astype(int)
    w = K0 * (fc + df * (np.arange(K) - K // 2))
    E = np.exp(-1j * delta[idx, None] * w)
    Y = 0.5 * sum(np.exp(-1j * h[idx, None] * w) for h in fixed)
    np.testing.assert_allclose(E.mean(axis=1), m[idx], rtol=0, atol=2.0e-12)
    D = E - m[idx, None]
    np.testing.assert_allclose(np.mean(abs(D) ** 2, axis=1), v[idx], rtol=0, atol=2.0e-14)
    np.testing.assert_allclose(Y.mean(axis=1), s0[idx], rtol=0, atol=2.0e-11)
    np.testing.assert_allclose(
        np.mean(Y * D.conj(), axis=1), (sd - m.conj() * s0)[idx], rtol=0, atol=2.0e-11
    )
    np.testing.assert_allclose(
        base[0][idx, None] * 0 + np.exp(-1j * base[0][idx, None] * w) * E,
        np.exp(-1j * base[index][idx, None] * w),
        atol=2.0e-9,
        rtol=0,
    )
    exact = dict(movement=(1, 1), stationary_copy=(1, 0), static=(0, 0))
    coeff.update(exact)

    def fit(obs):
        return A(obs[:, 0]), B(obs[:, index], obs[:, 0])

    return (
        dict(
            energy_in_D=float(nv),
            energy_in_M_time_change=float(nu),
            rms_path_mm=float(np.sqrt(np.mean(delta * delta)) * 1000),
            templates={k: list(map(literal, x)) for k, x in coeff.items()},
        ),
        fit,
    )


def run(a):
    path = a.work / "independent_range.json"
    split_file = a.work / "independent_split.json"
    ref = load(split_file)
    old = load(path) if a.verify else None
    rows = []
    with tempfile.TemporaryDirectory() as td:
        fn = None if a.verify else compile_filter(td)
        for day in geo.DAY:
            for start in bp.CFG["initial"]:
                stem = f"{day}_{start}_image"
                g = geo.fields(a.cache, day, start)
                d = loc.positions(g)
                gr = bp.grid(g, d["s"])
                log = load(a.work / (stem + ".json"))
                assert (
                    log["source"] == g["url"]
                    and g["hash"] == log["pvp_sha256"]
                    and log["count"] == len(g["t"]) == 16384
                )
                if a.verify:
                    K = old["rows"][len(rows)]["meta"]["bins"]
                    step = old["rows"][len(rows)]["meta"]["step"]
                    assert K * len(g["t"]) * 4 == log["signal_bytes"]
                else:
                    raw = bp.inputs(a.cache, day, a.raw, g)
                    K = raw[0].shape[1]
                    step = raw[2]
                    assert raw[-1] == log["signal_offset"] and raw[0].nbytes == log["signal_bytes"]
                    if not a.short:
                        h = hashlib.sha256()
                        for k in range(0, len(raw[0]), 64):
                            h.update(raw[0][k : k + 64].tobytes())
                        assert h.hexdigest() == log["signal_sha256"]
                for k, name in enumerate(peak.IDS):
                    started = time.monotonic()
                    rec = ref["rows"][len(rows)]
                    assert (
                        rec["id"] == name
                        and rec["block"] == stem
                        and g["fc"] == rec["centers_Hz"]["full"]
                    )
                    assert (
                        K % 4 == 0
                        and abs(step * K * 3 / 8 - (g["fc"] - rec["centers_Hz"]["low"])) < 1e-4
                    )
                    base, grid, am, position = split.delays(
                        g, d, gr, 5 * k, rec["nominal_spacing_m"]
                    )
                    assert (
                        position["depth_m"] == rec["nominal_depth_m"]
                        and position["rc"] == rec["rc"]
                    )
                    zz = comp.modulation(g, d, 5 * k, position)
                    # only the recorded image was divided by its maximum. Restore that factor to take the image gain back to raw pulse units.
                    M = log["normalized"]["image"]["max_abs"]
                    unit = M * rec["full_band_scale"]
                    check = load(a.work / (stem + "_point.json"))["sites"][k]
                    assert (
                        check["image"] == log["npz"]
                        and check["equal_power_scale"] == rec["full_band_scale"]
                    )
                    np.testing.assert_allclose(
                        unit**2 * check["unit_point_core_energy"],
                        M**2 * check["measured_core_energy"],
                        rtol=2.0e-14,
                        atol=0,
                    )
                    meta = dict(
                        source=g["url"],
                        pulse_sha256=log["pvp_sha256"],
                        signal_sha256=log["signal_sha256"],
                        fc=float(g["fc"]),
                        bins=K,
                        step=step,
                        count=len(g["t"]),
                        pixel=rec["rc"],
                        image_scale=rec["full_band_scale"],
                        image_max=M,
                        unity_scale=unit,
                    )
                    if a.verify:
                        prev = old["rows"][len(rows)]
                        assert prev["meta"] == meta and prev["direct_error"] < 2.0e-9
                        err = prev["direct_error"]
                    else:
                        obs, err = measure(fn, raw, base, g["fc"], a.short)
                    modes = {}
                    for index, label in [(1, "1"), (2, "10")]:
                        design, fit = templates(base, grid, am, zz, index, meta)
                        if a.short:
                            print("Kernel error", err, "unit fraction", design["energy_in_D"])
                            continue
                        if a.verify:
                            samples = prev["modes"][label]["complex_gains"]
                        else:
                            samples = [literal(v) for v in fit(obs)]
                        out = decisions(design, samples, unit)
                        alt = decisions(
                            design,
                            [literal(from_pair(v) / M) for v in samples],
                            meta["image_scale"],
                        )
                        for u in [
                            "paired",
                            "masks",
                            "every_phase",
                            "simultaneous23",
                            "background_pass",
                        ]:
                            assert out[u] == alt[u]
                        np.testing.assert_allclose(
                            out["all_larger_power_bound"],
                            alt["all_larger_power_bound"],
                            rtol=1.0e-12,
                        )
                        modes[label] = dict(**design, complex_gains=samples, **out)
                    if a.short:
                        return
                    rows.append(dict(block=stem, id=name, meta=meta, direct_error=err, modes=modes))
                    print(stem, name, round(time.monotonic() - started, 2), flush=True)
    return dict(
        plan=PLAN,
        conversion="https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688883066",
        code=bp.signature(comp.CODE + ("independent_range.cpp", "independent_range.py")),
        source=peak.digest(split_file),
        phases=pc.PHASES.tolist(),
        powers=POWERS,
        rows=rows,
        table=summary(rows),
        method="The trial uses a specified reference point and the exact imposed waveform. Both gains are complex with [real, imaginary] pairs. Delay is the component orthogonal to arbitrary per-pulse complex reflection at a single position, with frequency-independent reflectivity. The output cannot identify a moving underground structure.",
    )


def decisions(design, data, scale):
    a, b = np.array(list(map(from_pair, data))) / scale
    z = np.sqrt(POWERS)[:, None] * PHASE

    def ratio_test(u, v):
        return (abs(u) > 0) & (abs(v - u) <= abs(u) * 0.5)

    h = {}
    for k, (f, g) in design["templates"].items():
        u = a + from_pair(f) * z
        v = b + from_pair(g) * z
        q = ratio_test(u, v)
        h[k] = {"ratio": q, "both": q & (abs(u) >= abs(z) * 0.5) & (abs(u) <= abs(z) * 1.5)}
    paired = h["movement"]["both"] & ~h["stationary_copy"]["both"]
    radius = np.sqrt(POWERS)
    # the copy passes the ratio test inside the disk with center 4b/3 and radius 2|b|/3.
    every = (
        (radius >= 2 * abs(a))
        & (radius >= abs(a) + 2 * abs(b - a))
        & (abs(radius - abs(a - 4 * b / 3)) > 2 * abs(b) / 3)
    )
    assert np.all(paired[every])

    def hits(x):
        return ["".join("1" if u else "0" for u in row) for row in x]

    return dict(
        background_ratio=literal(b / a) if a else None,
        background_pass=bool(ratio_test(a, b)),
        simultaneous23=(paired.sum(1) >= 23).tolist(),
        paired=hits(paired),
        every_phase=every.tolist(),
        all_larger_power_bound=float(
            max(2 * abs(a), abs(a) + 2 * abs(b - a), abs(a - 4 * b / 3) + 2 * abs(b) / 3) ** 2
        ),
        masks={k: {t: hits(x) for t, x in group.items()} for k, group in h.items()},
    )


def summary(rows):
    assert len(rows) == 16
    table = {}
    for label in ("1", "10"):
        modes = [r["modes"][label] for r in rows]
        totals = []
        for j, power in enumerate(POWERS):

            def robust(criterion):
                return [
                    name
                    for name in peak.IDS
                    if all(mode[criterion][j] for r, mode in zip(rows, modes) if name == r["id"])
                ]

            total = {
                k: {
                    test: int(sum(v["masks"][k][test][j].count("1") for v in modes))
                    for test in ("ratio", "both")
                }
                for k in TYPES
            }
            totals.append(
                dict(
                    power=power,
                    totals=total,
                    paired=sum(v["paired"][j].count("1") for v in modes),
                    robust=robust("simultaneous23"),
                    continuous=robust("every_phase"),
                    every_block=all(v["every_phase"][j] for v in modes),
                )
            )

        def first(key):
            return next(
                (
                    p
                    for i, p in enumerate(POWERS)
                    if sum(all(s in t[key] for t in totals[i:]) for s in peak.IDS) >= 3
                ),
                None,
            )

        table[label] = dict(
            threshold=first("robust"),
            continuous=first("continuous"),
            all_blocks=next(
                (
                    r["power"]
                    for j, r in enumerate(totals)
                    if all(t["every_block"] for t in totals[j:])
                ),
                None,
            ),
            max_bound=max(x["all_larger_power_bound"] for x in modes),
            background_matches=sum(x["background_pass"] for x in modes),
            fraction_range=[fn(x["energy_in_D"] for x in modes) for fn in (min, max)],
            counts=totals,
        )
    return table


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
        f = a.work / "independent_range.json"
        if a.verify:
            assert load(f) == r
            print("verified", peak.digest(f))
        else:
            bp.write(f, r)
