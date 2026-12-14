"""Uniform waveform bound for time-varying reflectors at fixed positions.
Plan https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689012203
No signal samples. Public positions and clocks from fetch.py, the same trajectory
as independent_point.py. Run with --bound-only using the standard library.
"""
import math, argparse, json, hashlib
from fractions import Fraction as F
from pathlib import Path

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689012203"
SIZES = (3, 5, 9, 17, 25, 33, 41, 49, 65)
RADII = (1, 10)
C = 299792458
FMAX = 10**10
RMIN = 1000


def exp_upper(x):
    # positive Taylor terms through 192, then an upper geometric tail starting with the 193rd.
    total = term = F(1)
    assert 0 < x < 100
    for k in range(1, 193):
        term *= x / k
        total += term
    return total + (term * x / 193) / (1 - x / 194)


def upper(x):
    y = float(x)
    return y if F(y) >= x else math.nextafter(y, math.inf)


def bound(radius_mm, N):
    r = F(radius_mm, 1000)
    pi_up = F(355, 113)
    gamma = 4 * pi_up * FMAX * r / C
    n = (N + 1) // 2
    # Floating point only chooses a contour. Recompute the bound on that contour using rational arithmetic.
    v = max(2, round(math.exp(math.acosh(max(float(n / gamma), 1)))))
    assert v * r < RMIN
    x = gamma * (v - F(1, v)) / 2
    B = 4 * exp_upper(x) / (v**n * (1 - F(1, v)))
    # Linear interpolation of each exact complex waveform from the adjacent pair of angular nodes.
    linear = (2 * pi_up / N) ** 2 / 8 * (gamma**2 + gamma * (1 + r / (RMIN - r)))
    assert F(upper(B)) >= B and F(upper(linear)) >= linear
    return dict(
        N=N,
        strip_exp=v,
        coherent_error_upper=upper(B),
        below_1e6=bool(B < F(1, 10**6)),
        below_1e12=bool(B < F(1, 10**12)),
        linear_error_upper=upper(linear),
    )


def checked_bounds():
    return {str(radius): [bound(radius, N) for N in SIZES] for radius in RADII}


def angle(g, d, i, m):
    p = geo.geometry(g, d["position"][i, loc.TARGET], d["b"])
    t = p["time"].argsort()
    time = p["time"][t]
    q = d["rate"][i, loc.TARGET][t] * geo.path_index(m["depth_m"])
    k = np.searchsorted(time, g["t"]) - 1
    k = np.clip(k, 0, len(time) - 2)
    return q[k] + (g["t"] - time[k]) * (q[k + 1] - q[k]) / (time[k + 1] - time[k])


def geometry(basis, ray, rho, theta, psi):
    # Relative to the center of the ring. Avoid subtracting two ranges near 600 km.
    def travel(t):
        v = rho * (np.cos(t)[..., None] * basis[0] + np.sin(t)[..., None] * basis[1])
        out = 0.0
        for vec in ray:
            change = np.sum(v * v, axis=-1) - 2 * np.sum(vec * v, axis=-1)
            R = np.linalg.norm(vec, axis=-1)
            out += change / (R + np.sqrt(R**2 + change))
        return out

    return travel(theta[:, None]), travel(psi[None, :])


def waveform(basis, ray, t, f, rho, N):
    psi = np.arange(N) * 2 * np.pi / N
    m = N // 2
    a, b = geometry(basis, ray, rho, t, psi)
    # Avoid subtracting a node angle from as much as 7,200 radians before multiplying by the Fourier order.
    principal = np.arctan2(np.sin(t), np.cos(t))
    q = principal[:, None] - psi
    w = (1 + 2 * np.cos(np.arange(1, m + 1) * q[:, :, None]).sum(2)) / N
    z = np.exp(-2j * np.pi / C * b[:, :, None] * f)
    E = np.exp(-2j * np.pi / C * a * f)
    mix = np.einsum("ij,ijl->il", w, z)
    error = abs(E - mix)
    u = principal % (2 * np.pi) * (N / (2 * np.pi))
    k = np.floor(u).astype(int)
    r = (u - k)[:, None]
    i = np.arange(len(t))
    alt = z[i, k % N] * (1 - r) + z[i, (k + 1) % N] * r
    e = abs(alt - E)
    defect = np.max(abs(w.sum(1) - 1))
    squares = np.max(abs((w * w).sum(1) - 1))
    assert max(defect, squares) < 2.0e-11 and np.max(abs(w)) <= 1 + 1.0e-12
    return (
        dict(
            N=N,
            max_error=float(error.max()),
            rms_error=float(np.sqrt(np.mean(error**2))),
            positive_max=float(e.max()),
            positive_rms=float(np.sqrt(np.mean(e**2))),
            gain_sum_defect=float(defect),
            gain_energy_defect=float(squares),
            min_gain=float(w.min()),
            peak_abs_gain=float(abs(w).max()),
            peak_sum_abs=float(abs(w).sum(1).max()),
        ),
        a[:, 0],
    )


def precise(basis, ray, phase, freq, rad_mm):
    import mpmath as mp

    with mp.workdps(96):
        rho = mp.mpf(rad_mm) / 1000
        u, v = [mp.matrix(list(map(float, row))) for row in basis]
        u = u / mp.norm(u)
        v = v - u * mp.fdot(u, v)
        v = v / mp.norm(v)
        src = [mp.matrix(list(map(float, x))) for x in ray]
        t = mp.mpf(float(phase))
        k = -2j * mp.pi * float(freq) / C

        def E(a):
            pos = rho * (mp.cos(a) * u + mp.sin(a) * v)
            return mp.exp(k * sum(mp.norm(x - pos) - mp.norm(x) for x in src))

        result = []
        for n in SIZES:
            # Independent Dirichlet quotient and direct norm subtraction at high precision.
            a = [2 * mp.pi * j / n for j in range(n)]
            w = [
                mp.sin(n * (t - x) / 2) / (n * mp.sin((t - x) / 2)) if t != x else mp.mpf(1)
                for x in a
            ]
            assert abs(mp.fsum(w) - 1) < mp.mpf("1e-82")
            err = abs(mp.fsum(p * E(x) for p, x in zip(w, a)) - E(t))
            result.append(float(err))
        return result


def run(a):
    limits = checked_bounds()
    if a.bound_only:
        return limits
    assert geo.C == C
    out = []
    for day in geo.DAY:
        for start in bp.CFG["initial"]:
            g = geo.fields(a.cache, day, start)
            d = loc.positions(g)
            gr = bp.grid(g, d["s"])
            xml = ET.parse(a.cache / geo.DAY[day] / "source.xml").getroot()
            for el in xml.iter():
                el.tag = el.tag.split("}")[-1]
            K = int(xml.findtext("Data/Channel/NumSamples"))
            df = C / (2 * g["dr"] * np.sin(g["inc"]) * K)
            f = g["fc"] + df * np.array([-K // 2, 0, K // 2 - 1])
            assert f.max() <= FMAX
            ix = np.rint(np.linspace(0, len(g["t"]) - 1, 65)).astype(int)
            assert len(set(ix)) == 65
            for i, name in enumerate(peak.IDS):
                delta, m = point.trial(g, d, gr, i * 5)
                y, x = m["rc"]
                center = gr["x"][x] * gr["u"] + gr["y"][y] * g["az"]
                basis = np.stack([gr["u"], g["az"]])
                np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12, rtol=0)
                ray = [(g[src] - center) for src in ["p", "q"]]
                shortest = min(float(np.linalg.norm(v, axis=1).min()) for v in ray)
                assert shortest > RMIN
                t = angle(g, d, i * 5, m)
                ray_sample = [v[ix, None, :] for v in ray]
                for idx, rad in enumerate(RADII, 1):
                    checks = []
                    for N, limit in zip(SIZES, limits[str(rad)]):
                        trial, stable = waveform(basis, ray_sample, t[ix], f, rad * 0.001, N)
                        assert trial["max_error"] <= limit["coherent_error_upper"] + 1e-11
                        assert trial["positive_max"] <= limit["linear_error_upper"] + 1e-11
                        checks.append(trial)
                    err = abs((delta[idx] - delta[0])[ix] - stable)
                    assert err.max() < 3e-9
                    errs = precise(basis, [v[8192] for v in ray], t[8192], f[-1], rad)
                    assert all(
                        e <= b["coherent_error_upper"] for e, b in zip(errs, limits[str(rad)])
                    )
                    out.append(
                        dict(
                            day=day,
                            start=start,
                            site=name,
                            rc=m["rc"],
                            source=g["url"],
                            pvp=g["hash"],
                            radius_mm=rad,
                            frequencies=f.tolist(),
                            pulse_indices=ix.tolist(),
                            shortest_range_m=shortest,
                            original_path_arithmetic_max_difference_m=float(err.max()),
                            precise_high_frequency_pulse=8192,
                            precise_abs_error=errs,
                            checks=checks,
                        )
                    )
                    if a.short:
                        return out[0]
            print(day, start, flush=True)
    assert len(out) == 32
    summaries = {}
    for rad in RADII:
        rows = [r for r in out if r["radius_mm"] == rad]
        table = []
        for j, N in enumerate(SIZES):
            trial = [r["checks"][j] for r in rows]
            assert all(v["N"] == N for v in trial)
            highs = {k: max(v[k] for v in trial) for k in trial[0] if k != "min_gain"}
            table.append(
                dict(
                    **highs,
                    min_gain=min(v["min_gain"] for v in trial),
                    max_precise_abs_error=max(r["precise_abs_error"][j] for r in rows)
                )
            )
        summaries[str(rad)] = table
    return dict(
        plan=PLAN,
        limit_hz=FMAX,
        minimum_range_m=RMIN,
        positions=16,
        code=bp.signature(point.FILES + ("independent_peaks.py", "independent_ring.py")),
        bound=limits,
        measured_geometry=summaries,
        details=out,
        scope="Constructed coefficients on fixed points. The bound covers ideal, exact, unit-amplitude two-way waveforms. The displayed numerical checks cover a finite grid. No radar samples used. Real gains can be negative. A fixed amplitude target is a different model.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--bound-only", action="store_true")
    p.add_argument("--short", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if not a.bound_only:
        import numpy as np
        from xml.etree import ElementTree as ET
        import independent_point as point
        import independent_peaks as peak
        from independent_point import geo, bp, loc
    r = run(a)
    if a.short or a.bound_only:
        print(json.dumps(r))
    elif a.verify:
        b = a.out.read_bytes()
        assert json.loads(b) == r
        print("verified", hashlib.sha256(b).hexdigest())
    else:
        bp.write(a.out, r)
