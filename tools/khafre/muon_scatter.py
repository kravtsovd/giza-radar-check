"""Analytic audit of G. Lynch, Lawrence Radiation Laboratory Physics Note 685 (1969).

PDF pp. 49-54. The four 3 by 3 degree signal retentions and the 6 by 6 degree
comparisons are separate from the full-flux values in Fig. 2.
"""
from __future__ import annotations
from math import pi, sqrt
import json
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

NOTE = "https://alvarezphysicsmemos.lbl.gov/physics_pdfs/APM681-690.pdf#page=49"
HASH = "15da74eb6be8f3c69685ddf2c6055e0dbf7c96e1bc56314a5159f62fa1f21dc7"
TAB = [(30, 4, 60.7, 78.9), (30, 0, 52.4, 70.8), (100, 4, 55.5, 67.5), (100, 0, 47.1, 66.8)]
MIXES = ("shared", "independent")


# flux exponent 3.1 and excess exponent 4.1 imply different transmitted energy quantiles.
def sigma(distance, hardening, signal=True, n=8192, s=2.1):
    u = (np.arange(n) + 0.5) / n
    e = (50000 + 500 * hardening) * u ** (-1 / (3.1 if signal else 2.1)) - 50000
    return np.degrees(s * np.sqrt(1 / e - 1 / (e + 500 * distance)))


def kernel_1(s, w, k):
    """Mean Gaussian transport from a uniform interval to cell k of the same width."""

    def area(x):
        z = x / s
        return x * ndtr(z) + s * np.exp(-(z**2) / 2) / sqrt(2 * pi)

    return (area((k + 1) * w) - 2 * area(k * w) + area((k - 1) * w)) / w


def stats(distance, cut, signal, n, s=2.1):
    a = sigma(distance, cut, signal, n, s)

    def table(w):
        r = np.array([kernel_1(a, w, k) for k in range(4)])
        shared = r @ r.T / n
        independent = np.outer(r.mean(1), r.mean(1))
        assert np.isclose(shared[0, 0] - independent[0, 0], r[0].var())
        assert np.allclose(
            r[0],
            2 * ndtr(w / a) - 1 - np.sqrt(2 / pi) * a / w * (1 - np.exp(-0.5 * (w / a) ** 2)),
            atol=1.0e-12,
        )
        return {
            k: dict(
                center_pct=100 * m[0, 0],
                adjacent_pct=100 * m[0, 1],
                corner_pct=100 * m[1, 1],
                half_to_3_bins_pct=(m * 100).round(6).tolist(),
            )
            for k, m in zip(MIXES, (shared, independent))
        }

    return dict(
        distance_m=distance,
        harden_m=cut,
        median_abs_1d_deg=brentq(lambda q: ndtr(q / a).mean() - 0.75, 0.0, 5.0),
        b3=table(3.0),
        b6=table(6.0),
    )


def report(n=8192):
    signal = []
    for dist, cut, p, q in TAB:
        row = stats(dist, cut, True, n)
        row.update(printed_3=p, printed_6=q)
        for i, t in ((3, p), (6, q)):
            for mode in MIXES:
                f = row["b" + str(i)][mode]
                f["error_points"] = f["center_pct"] - t
        signal.append(row)
    full = [stats(100, c, False, n) for c in (4, 0)]
    for item, x in zip(full, ((61.9, 8.1, 1.1), (55.7, 8.0, 1.2))):
        item["printed_3_center_adjacent_corner_pct"] = x
    return dict(
        source=NOTE,
        sha256=HASH,
        method="Uniform within the original square bin. Gaussian projected angles in degrees. Shared energy vs independent energy draws per axis. No fitted parameters.",
        quantiles=n,
        signal=signal,
        full=full,
    )


def compact(r):
    for a in r["signal"] + r["full"]:
        yield a["median_abs_1d_deg"]
        for b in ("b3", "b6"):
            for k in MIXES:
                yield a[b][k]["center_pct"]


def main():
    a = report()
    b = report(32768)
    b["max_change_deg_or_percentage_points"] = max(
        abs(x - y) for x, y in zip(compact(a), compact(b))
    )
    assert b["max_change_deg_or_percentage_points"] < 0.002
    print(json.dumps(b, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
