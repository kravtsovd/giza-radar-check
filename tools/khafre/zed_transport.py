"""Conditional muon transfer in the middle Khafre drawing.
Plan https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7687574107
PDG continuous ranges, L3+C tables 2-9, Guan eq 3 and a local integral-energy fit.
"""
from pathlib import Path
import argparse, hashlib, json, csv, urllib.request
from itertools import product
from functools import lru_cache
import numpy as np
import zed_counts as z
import zed_registration as reg
from zed_freedom import store

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7687574107"
PDG = "https://pdg.lbl.gov/2024/AtomicNuclearProperties/MUE/"
FILES = {
    "muE_calcium_carbonate.txt": "9d8c1d9c186c96818cb63aa1bf46d6e5bb2b1b5a6f2bb42ecc38198726025445",
    "muE_iron_Fe.txt": "8d92bef9bb26301ff81dd43473c5f90c7b202d32f421a551151196820a56ab4b",
}
DATA = ["l3c_tables.csv", "l3c_extra.csv"]
URLS = [
    "https://arxiv.org/pdf/hep-ex/0408114#page=20",
    "https://arxiv.org/pdf/1509.06176#page=2",
    "https://inspirehep.net/api/literature/78198",
    "https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=7",
]
MASS = 0.10565839
POWERS = (1.5, 1.9, 2.1, 2.35)
DENSITY = (1.7, 2.2, 2.6)
LAWS = ["range_%.2f_cos%d" % (p, u) for p, u in product(POWERS, (0, 2))] + [
    n + "_" + str(rho) for rho in DENSITY for n in ["energy", "L3", "guan"]
]
NOMINAL = "range_2.10_cos2"
IRONT = 1.2
IRONRHO = 7.874


def load_tables(root, fetch):
    table = []
    for name, ref in FILES.items():
        src = root / name
        if not src.is_file() and fetch:
            with urllib.request.urlopen(PDG + name, timeout=30) as stream:
                raw = stream.read(250000)
            assert hashlib.sha256(raw).hexdigest() == ref
            src.parent.mkdir(exist_ok=True, parents=True)
            src.write_bytes(raw)
        assert reg.digest(src) == ref
        values = []
        for line in src.read_text().splitlines():
            v = line.split()
            if len(v) < 9:
                continue
            try:
                t, r = float(v[0]) * 0.001, float(v[8])
            except ValueError:
                continue
            if t > 0.01:
                values.append([t, r])
        assert np.all(np.diff(values, axis=0) > 0)
        table.append(np.log(np.array(values).T))
    rows = {}
    for name in DATA:
        with (root / name).open() as f:
            for item in csv.DictReader(f):
                k, lo, hi, m, M, P, h, stat, syst = map(float, item.values())
                rows.setdefault((lo, hi), []).append((m, M, h / P**3 * (M - m)))
    assert len(rows) == 8 and sum(map(len, rows.values())) == 98
    result = []
    upper = 1.0
    for (lo, hi), v in sorted(rows.items(), reverse=True):
        assert upper == hi
        upper = lo
        a, b, t = np.array(v).T
        assert np.all(a[1:] == b[:-1]) and b[-1] == 3000
        result.append((lo, hi, np.r_[a, b[-1]], np.r_[np.cumsum(t[::-1])[::-1], 0.0]))
    assert upper == 0.525
    return *table, result


def threshold(y, table):
    x, w = table
    t = np.log(y)
    assert x[0] <= t.min() <= t.max() <= x[-1]
    return np.exp(np.interp(t, x, w))


def energy(L, u, rho, table):
    # Work backwards from the iron. At the rock exit the particle must still traverse the entire iron layer.
    rock, iron, _ = table
    iron_exit = threshold(100 * IRONT * IRONRHO / u, iron[::-1])
    return MASS + threshold(100 * rho * L / u + threshold(iron_exit, rock), rock[::-1])


@lru_cache
def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def guan(E, u, n=20):
    k = 0.102573**2
    c = np.sqrt(
        (u * u + k - 0.068287 * u**0.958633 + 0.0407253 * u**0.817285)
        / (1 + k - 0.068287 + 0.0407253)
    )
    shift = 3.64 / c**1.29
    width = np.log(2000.0 / E)
    t = 0.0
    for alpha, w in zip(*gauss(n)):
        e = E * np.exp(width * alpha)
        d = 1.1 * e * c
        t = t + w * e * (e + shift) ** -2.7 * (1 / (1 + d / 115) + 0.054 / (1 + d / 850))
    return 0.14 * width * t


# interpolate integrated flux in 1/p^2 so every whole bin has its measured weight. Below the published bin floor continue smoothly and count it separately.
def measured(E, u, spectra):
    p = np.sqrt(E * E - MASS * MASS)
    ret = np.zeros_like(E)
    invalid = u < 0.525
    for lo, hi, bins, tail in spectra:
        idx = ((u >= lo) | (lo == 0.525)) & ((u < hi) | (hi == 1.0))
        if not idx.any():
            continue
        x = p[idx]
        assert x.max() < bins[-1]
        ret[idx] = np.interp(-(x**-2), -(bins**-2), tail)
        low = idx & (p < bins[0])
        if low.any():
            invalid |= low
            angle = np.maximum(0.525, u[low])
            ret[low] *= guan(E[low], angle) / guan(np.hypot(MASS, bins[0]), angle)
    assert np.all(ret > 0)
    return ret, invalid


def flux(L, u, tables):
    out, flag = [], []
    erange = []
    for p, h in product(POWERS, (0, 2)):
        out.append((L / u) ** (-p) * u**h)
    for rho in DENSITY:
        e = energy(L, u, rho, tables)
        empir, bad = measured(e, u, tables[2])
        out.extend([e**-2.09 * u**-0.02, empir, guan(e, u)])
        flag.extend([(e < 50) | (e > 70), bad])
        erange.append(e)
    return np.stack(out), np.stack(flag), np.stack(erange)


def detector(q, finite):
    e, n, u, sn, _ = z.rays(q)
    for x, y in product((-0.6096, 0.0, 0.6096) if finite else (0.0,), repeat=2):
        det = (z.APP[0] + x, z.APP[1] + y, 0.0)
        area = np.broadcast_to(sn[:, None], u.shape).copy()
        if finite:
            for height, width in ((-4.5, 4.5), (-0.5, 3), (0.5, 3)):
                area *= (np.abs(x + e * (height * 0.3048)) <= width * 0.3048) & (
                    np.abs(y + n * (height * 0.3048)) <= 3 * 0.3048
                )
        accept = area > 0
        if finite:
            accept &= u >= np.cos(np.radians(35))
        yield det, area, accept


FLAGS = [n + "_" + str(rho) for rho in DENSITY for n in ("energy", "L3")]
FLAG_IDS = [LAWS.index(n) for n in FLAGS]


def experiment(a, d, rows, tables, finite):
    q = a.q
    u = z.rays(q)[2]
    shape = u.shape
    K = len(rows)
    total = np.zeros((len(LAWS), *shape))
    extra = np.zeros((K, len(LAWS), *shape))
    beyond = np.zeros((K, len(FLAGS), *shape))
    nbad = np.zeros((K, len(FLAGS)), int)
    ns = np.zeros(K, int)
    emin = np.full((K, 3), 1e6)
    emax = np.zeros((K, 3))
    out_angle = np.zeros(K, int)
    base_limits = [1.0, 0.0]
    base_bad = np.zeros_like(beyond[0])
    base_n = np.zeros(len(FLAGS), int)
    base_total = 0
    for det, area, live in detector(q, finite):
        L = z.path(q, det)
        baseline, missing, eb = flux(L, u, tables)
        base_limits = [
            min(base_limits[0], u[area > 0].min()),
            max(base_limits[1], u[area > 0].max()),
        ]
        total += baseline * area
        base_bad += baseline[FLAG_IDS] * missing * area
        base_n += missing[:, area > 0].sum(1)
        base_total += int((area > 0).sum())
        for j, (name, b, phi, delta) in enumerate(rows):
            v = z.heights(q, det, delta, b, np.array([phi]), 5, 0.7)[0][0]
            use = live & (v > 0)
            if not use.any():
                continue
            with_void, flag, em = flux(L[use] - v[use], u[use], tables)
            add = (with_void - baseline[:, use]) * area[use]
            assert np.all(add >= -1e-12)
            extra[j][:, use] += add
            bad = missing[:, use] | flag
            ns[j] += int(use.sum())
            nbad[j] += bad.sum(1)
            emin[j] = np.minimum(emin[j], em.min(axis=1))
            emax[j] = np.maximum(emax[j], eb[:, use].max(axis=1))
            out_angle[j] += int((u[use] < 0.525).sum())
            beyond[j][:, use] += bad * add[FLAG_IDS]
    den = z.integrate(total, q, 2)
    # At the edge of the simulated field a finite trigger may have no baseline away from the 432 tested directions.
    use = d["idx"]
    pidx = (slice(None), *use)
    assert np.all(den[pidx] > 0)

    def fold(x, f):
        raw = z.integrate(x, q, 2)
        return np.divide(raw, f, out=np.zeros_like(raw), where=f > 0)

    def exposure(y):
        return (y[pidx] * d["b"]).sum(1)

    baseline_fraction = exposure(fold(base_bad, den[FLAG_IDS])) / d["b"].sum()
    info = dict(
        rays=base_total,
        range_cos=[float(x) for x in base_limits],
        outside={
            n: [int(nb), float(weight)] for n, nb, weight in zip(FLAGS, base_n, baseline_fraction)
        },
    )
    answer = []
    for j, (name, b, phi, delta) in enumerate(rows):
        y = fold(extra[j], den)
        expected = exposure(y)
        assert np.all(expected > 0)
        share = exposure(fold(beyond[j], den[FLAG_IDS])) / expected[FLAG_IDS]
        assert np.all((share >= -1e-8) & (share <= 1.00000001))
        detail = dict(
            box=name,
            n=int(ns[j]),
            oblique=int(out_angle[j]),
            minimum_GeV=emin[j].tolist(),
            maximum_GeV=emax[j].tolist(),
            outside={n: [int(nb), float(w)] for n, nb, w in zip(FLAGS, nbad[j], share)},
        )
        fitted = z.compare(y, d, reg.KIND)
        if not finite:
            vv = z.heights(q, z.APP, delta, b, np.array([phi]), 5, 0.7)[0]
            exact = z.fractional(vv, z.path(q, z.APP), q, 2)[0]
            np.testing.assert_allclose(y[LAWS.index(NOMINAL)], exact, atol=3e-13, rtol=1.0e-10)
        baseline = z.at(fitted, LAWS.index(NOMINAL), reg.KIND)
        scores = {}
        for i, n in enumerate(LAWS):
            entry = z.at(fitted, i, reg.KIND)
            np.testing.assert_allclose(entry["raw_excess"], expected[i], rtol=1e-10)
            entry["amplitude_flips"] = [
                k for k in reg.KIND if entry[k]["amp"] * baseline[k]["amp"] < 0
            ]
            entry["decision_flips"] = [
                k for k in reg.KIND if entry[k]["improvement"] * baseline[k]["improvement"] < 0
            ]
            entry["percentiles"] = np.percentile(y[i][use], [0, 10, 25, 50, 75, 90, 100]).tolist()
            entry["fraction_by_bin"] = np.round(y[i][use], 8).tolist()
            scores[n] = entry
        answer.append(dict(**detail, scores=scores))
    return dict(baseline=info, rows=answer)


def free(q, d, rows, prior):
    results = {}
    u = z.rays(q)[2]
    start = z.POWER
    try:
        for name, b, phi, delta in rows:
            if name not in reg.PRIMARY[:2]:
                continue
            for p in (POWERS[0], POWERS[-1]):
                z.POWER = p
                g = reg.prepare(b, phi, delta, q, True, 0.0, d)
                wt = np.zeros_like(u)
                for j, (det, area, accept) in enumerate(detector(q, True)):
                    x = (z.path(q, det) / u) ** -p * area
                    wt += x
                    take = g["sector"] == j
                    ids = g["index"][take]
                    assert np.all(accept.ravel()[ids])
                    np.testing.assert_allclose(
                        g["flux"][take], (x * u * u).ravel()[ids], rtol=5e-12, atol=1.0e-18
                    )
                    g["flux"][take] = x.ravel()[ids]
                g["den"] = z.integrate(wt[None], q, 2)[0][d["idx"]]
                for bg in reg.KIND:
                    k = f"{name}/{p}/{bg}"
                    old = prior[k]["witness"] if prior else None
                    r = reg.solve(g, d, bg, 180, old)
                    if prior:
                        for v in ("lower", "example", "gap"):
                            assert abs(r[v] - prior[k][v]) < 1.0e-5
                    results[k] = r
    finally:
        z.POWER = start
    assert len(results) == 8
    return results


def validate(tables, bench):
    middle = bench["conditional_movie_middle"]
    summary = {}
    for name, t in middle.items():
        u = np.array([np.cos(np.radians(t["zenith_deg"]))])
        x = t["slant_m"] * u
        y = x - t["vertical_air_crossed_m"]
        f, _, eb = flux(x, u, tables)
        h, _, em = flux(y, u, tables)
        checks = {}
        for label, code in [
            ("L3_2.2", "L3C_PDG"),
            ("guan_2.2", "guan"),
            ("energy_2.2", "el_bedewi_2_09_in_energy"),
        ]:
            i = LAWS.index(label)
            ratio = float(h[i, 0] / f[i, 0] - 1)
            assert abs(ratio - t["transfer"][code]["relative_excess"]) < 1e-7
            checks[label] = ratio
        np.testing.assert_allclose(guan(eb[1], u, 48), guan(eb[1], u), rtol=2e-11, atol=0)
        summary[name] = checks
    return summary


def summary(r):
    out = {}
    for label, v in r.items():
        for b in reg.KIND:
            layers = [(row["box"], j, w) for row in v["rows"] for j, w in row["scores"].items()]
            out[label + "/" + b] = dict(
                n=len(layers),
                improved=sum(t[b]["improvement"] > 0 for _, _, t in layers),
                smallest=min(t[b]["ratio"] for _, _, t in layers),
                max_amp=max(t[b]["amp"] for _, _, t in layers),
                best_gain=max(t[b]["improvement"] for _, _, t in layers),
                amplitude_flips=[[k, n] for k, n, t in layers if b in t["amplitude_flips"]],
                decision_flips=[[k, n] for k, n, t in layers if b in t["decision_flips"]],
            )
    return out


def run(a):
    d = z.dataset(a.csv)
    root = a.tables
    tables = load_tables(root, a.fetch)
    qa = validate(tables, json.loads((root / "results.json").read_bytes()))
    print("ray check", qa)
    if a.check_only:
        return
    rows = [
        (name, b, phi, delta) for h, name, b, phi, delta, test in reg.rows(a) if h == "137" and test
    ]
    assert sorted(v[0] for v in rows) == sorted(reg.PRIMARY)
    pins = {str(k): reg.digest(getattr(a, k)) for k in ("coverage", "csv", "registrations")}
    pins.update({name: reg.digest(root / name) for name in (*DATA, "results.json")})
    prior = json.loads(a.out.read_bytes()) if a.verify else {}
    if prior:
        assert prior["inputs"] == pins and a.q == prior["q"]
    maps = {
        key: experiment(a, d, rows, tables, flag)
        for key, flag in [("point", False), ("trigger", True)]
    }
    fixed = z.rounded(maps)
    if a.compare:
        ref = json.loads(a.compare.read_bytes())["rows"]
        for row in fixed["point"]["rows"]:
            seen = row["scores"][NOMINAL]
            value = next(
                r
                for r in ref
                if r["rise"] == "137"
                and r["name"] == row["box"]
                and r["width"] == 1.0
                and r["stories"] == 5
            )
            for label in reg.KIND:
                for k, v in seen[label].items():
                    assert abs(v - value[label][k]) < 2e-7
    diag = z.rounded(summary(maps))
    print("fixed", diag)
    bounds = free(a.q, d, rows, prior.get("bounds"))
    print("bounds", [(k, round(v["lower"], 2), round(v["example"], 2)) for k, v in bounds.items()])
    product = dict(
        plan=PLAN,
        prior=reg.PLAN,
        range_tables=FILES,
        inputs=pins,
        links=URLS + [PDG + s for s in FILES],
        q=a.q,
        index=[[int(r), int(c)] for r, c in zip(*d["idx"])],
        method="Same bin geometry as zed_counts. Direction fractions in index order. Percentiles 0 10 25 50 75 90 100. Fixed five layers at 70% within a 20 m high box. Angular blur 2 degrees. Detector and volume relaxation as in zed_registration. Positive improvement favors the fixed box. Positive lower bound favors the empty prediction.",
        scope="Energy law outside 50-70 GeV uses extrapolation. L3 uses published bins only up to 3000 GeV/c. Below the first momentum bin use Guan anchored at that threshold. Below cosine 0.525 use the last band. Outside pairs are ray count and share of weighted baseline or predicted extra counts. Baseline counts all nonzero weights before blur. Signal counts only intercepted rays after the finite angular cut. No energy straggling, efficiency or correlated density model.",
        powers=list(POWERS),
        density=list(DENSITY),
        benchmark=qa,
        summary=diag,
        maps=fixed,
        bounds=bounds,
    )
    if a.verify:
        assert prior["maps"] == fixed and prior["summary"] == diag
        print("verified", a.q, len(bounds))
    else:
        store(a.out, product)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["coverage", "csv", "registrations", "tables", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--q", type=int, default=5)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--check-only", action="store_true")
    run(p.parse_args())
