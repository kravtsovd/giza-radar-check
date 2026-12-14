"""Time-invariant scatterers vs stationary points with varying coefficients.
https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689071251
Uses the very same angle and public metadata as independent_ring.py.
"""
from pathlib import Path
import argparse, json
import numpy as np
import independent_ring as ring
from independent_point import geo, bp, loc
import independent_point as point
import independent_peaks as peak

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689071251"
R = [0.001, 0.01, 0.1, 1.0, 10.0]
BUDGET = [1, 10, 100]
EPS = [0.0, 1.0e-4]


def angle(g, d, i, m):
    ring.geo = geo
    ring.loc = loc
    return ring.angle(g, d, i, m)


def cost(far, step, lo, k, max_radius):
    # bound the change twice. Integrate the direction change across the support, or use a projection plus the Taylor remainder.
    A = max_radius
    bound1 = A * step + A * A / (2 * (lo - A))
    bound2 = A * far / (lo - A)
    return k * np.minimum(bound1, bound2)


def variations(ray, k, z, eps):
    delta = np.maximum(0, abs(np.diff(z)) - (2 * eps + 1.0e-10))
    change = []
    for x in ray:
        r = np.linalg.norm(x, axis=1)
        s = np.linalg.norm(np.diff(x / r[:, None], axis=0), axis=1) + 1.0e-12
        far = np.linalg.norm(np.diff(x, axis=0), axis=1) + 1.0e-8
        lower = np.minimum(r[1:], r[:-1]) - 1.0e-7
        assert lower.min() > 1000
        change.append((far, s, lower))
    out = []
    for radius in R:
        q = sum(cost(*v, k, radius) for v in change)
        j = int(np.argmax(delta / q))
        floor = {str(A): float(np.maximum(0, delta - A * q).sum()) for A in BUDGET}
        assert np.min(q) > 0
        local = float(delta[j] / q[j])
        aggregate = float(sum(delta) / sum(q))
        assert aggregate <= local + 1.0e-9
        out.append(
            dict(
                radius_m=radius,
                amplitude_pair=local,
                pulse_before=j,
                unit_free_bound=float(q[j]),
                waveform_change_less_tolerance=float(delta[j]),
                amplitude_sum=aggregate,
                required_coefficient_variation=floor,
            )
        )
    return out


def ring_signal(ray, basis, theta, rho, k, N):
    psi = 2 * np.pi * np.arange(N) / N
    gap = theta[:, None] - psi
    p = np.arctan2(np.sin(gap), np.cos(gap)) / (2 * np.pi)
    weights = np.sinc(N * p) / np.sinc(p)
    assert np.max(abs(weights.sum(1) - 1)) < 1.0e-11
    assert np.max(abs(np.sum(weights * weights, axis=1) - 1)) < 1.0e-11
    L, H = ring.geometry(basis, [v[:, None, :] for v in ray], rho, theta, psi)
    E = np.exp(-1j * k * L[:, 0])
    fixed = np.exp(-1j * k * H)
    floor = 1.0 / 3.0
    assert weights.min() >= -floor and weights.max() <= 1 + 1e-13
    delta = np.sum((weights + floor) * fixed, axis=1) - (E + np.sum(fixed * floor, axis=1))
    assert np.max(abs(delta)) < 1.0e-11
    speed = np.sum(abs(np.diff(weights, axis=0)), axis=1)
    return E, dict(
        points=N,
        minimum_positive=float(np.min(weights) + floor),
        peak_positive=float(np.max(weights) + floor),
        positive_abs_sum=N / 3 + 1,
        positive_quadratic_sum=N / 9 + 1 + 2 / 3,
        positive_max_error_float=float(np.max(abs(delta))),
        coefficient_variation=float(speed.sum()),
        max_increment=float(speed.max()),
        max_signed_abs_sum=float(np.max(np.sum(abs(weights), axis=1))),
    )


def collect(a):
    ring.np = np
    rows = []
    for day in geo.DAY:
        for start in bp.CFG["initial"]:
            g = geo.fields(a.cache, day, start)
            d = loc.positions(g)
            gr = bp.grid(g, d["s"])
            k = (2 * np.pi / geo.C) * g["fc"]
            dt = float(g["t"][-1] - g["t"][0])
            for i, name in enumerate(peak.IDS):
                _, meta = point.trial(g, d, gr, i * 5)
                t = angle(g, d, 5 * i, meta)
                theta = np.arctan2(np.sin(t), np.cos(t))
                y, x = meta["rc"]
                spot = gr["x"][x] * gr["u"] + gr["y"][y] * g["az"]
                basis = np.stack([gr["u"], g["az"]])
                ray = [g[v] - spot for v in ("p", "q")]
                for mm, N in [(1, 25), (10, 49)]:
                    E, record = ring_signal(ray, basis, theta, mm * 0.001, k, N)
                    variants = [variations(ray, k, E, eps) for eps in EPS]
                    for c in variants:
                        for j, q in enumerate(c):
                            if R[j] >= mm * 0.001:
                                assert (
                                    q["required_coefficient_variation"]["100"]
                                    <= record["coefficient_variation"] + 1.0e-8
                                )
                    rows.append(
                        dict(
                            block=[day, start],
                            id=name,
                            mm=mm,
                            f_Hz=float(g["fc"]),
                            source=g["url"],
                            hash=g["hash"],
                            duration_s=dt,
                            variation_unit_path=float(np.sum(abs(np.diff(E)))),
                            floor=record,
                            limits=variants,
                        )
                    )
                    if a.short:
                        return rows
    return rows


def summary(rows):
    out = {}

    def limits(vals):
        vals = list(vals)
        return [min(vals), max(vals)]

    for mm in [1, 10]:
        sub = [r for r in rows if r["mm"] == mm]
        assert len(sub) == 16
        table = []
        for q, e in enumerate(EPS):
            for j, R0 in enumerate(R):
                z = [v["limits"][q][j] for v in sub]
                table.append(
                    dict(
                        eps=e,
                        radius_m=R0,
                        minimum_pair_by_block=limits(v["amplitude_pair"] for v in z),
                        from_variation=limits(v["amplitude_sum"] for v in z),
                        floor={
                            str(b): limits(v["required_coefficient_variation"][str(b)] for v in z)
                            for b in BUDGET
                        },
                    )
                )
        out[str(mm)] = dict(
            ranges=table, actual={k: limits(v["floor"][k] for v in sub) for k in sub[0]["floor"]}
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--short", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    rows = collect(a)
    if a.short:
        print(rows[0]["floor"])
    else:
        result = dict(
            plan=PLAN,
            eps=EPS,
            radii_m=R,
            budgets=BUDGET,
            table=summary(rows),
            rows=rows,
            assumptions="At a common carrier within each block, ideal unit-amplitude echoes, no antenna or phase drift. Static here means constant complex amplitudes and fixed locations. Rounded machine evaluations include small numerical safety margins. Neither a natural clutter budget nor measured motion is supplied.",
        )
        if a.verify:
            assert json.loads(a.out.read_bytes()) == result
            print("verified", peak.digest(a.out))
        else:
            bp.write(a.out, result)
