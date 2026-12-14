"""Move the profile end and compare all 29-position windows.
Plan https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687429288
Grid amendment https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687439884
Uses the archived 149-point sweep plus the 250-point extension and their original spectra.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import x50 as g
import sweep
import flank_test as a
import flank_follow as baseline
import extend_line as e
import focus
from score_sweep import Z50 as Z, stripe_mass, peak

PLAN = [
    "https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687429288",
    "https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7687439884",
]
PROBES = np.r_[0:118:13, 143, 148]
LEVELS = g.DESIGN["benchmark"]
MARKERS = np.array([0, 120, 123, 131, 134, 137, 140, 141, 143, 148, 151, 177, 249])
R = 88.57


# retain the nominal half-bin convention of x50.scale and only extrapolate geometry along the image line.
def geometry(sc, pts):
    line = g.line(g.xyz(g.LINE[:, :3]), np.arange(250), g.G["line_m"])
    llh = g.geodetic(line)
    check = sc.rpc(llh)[:, ::-1]
    assert np.array_equal(np.rint(check[:1]), g.LINE[:1, 3:])
    disp = np.array([sc.rpc(llh + np.array([0, 0, d]))[:, ::-1] - check for d in [-5.0, 5.0]])
    axis = (g.LINE[1, 3:] - g.LINE[0, 3:]) / g.G["line_m"]
    offset = np.einsum("ijk,k->ij", disp, axis) / (axis @ axis)
    cross = np.einsum("ijk,k->ij", disp, np.array([-axis[1], axis[0]])) / np.linalg.norm(axis)
    rr = []
    for i in MARKERS:
        rr.append(
            dict(
                P=int(i),
                line_lat_lon_hae=llh[i].tolist(),
                image=pts[i].tolist(),
                rpc_pixel=check[i].tolist(),
                minus_plus_5m_az_rg=disp[:, i].tolist(),
                along_P=offset[:, i].tolist(),
                normal_pixels=cross[:, i].tolist(),
            )
        )
    p = sc.properties
    sat = p["iceye:orbit_states"]
    epoch = (g.seconds(p["start_datetime"]) + g.seconds(p["end_datetime"])) / 2
    times = np.array([g.seconds(v["time"]) - epoch for v in sat])

    def read(k, t):
        return np.stack([np.interp(t, times, v) for v in np.array([x[k] for x in sat]).T], axis=-1)

    up = g.unit(g.xyz(g.ORIGIN + [0, 0, 1]) - g.xyz(g.ORIGIN))
    t = np.linspace(-16.193 / 2, 16.193 / 2, 8001)
    ray = g.unit(read("position", t) - g.xyz(g.ORIGIN))
    f = (
        -2
        * p["sar:center_frequency"]
        * p["sar:pixel_spacing_azimuth"]
        * p["iceye:processing_prf"]
        / 299792458.0
        * (np.einsum("ij,j->i", ray, g.unit(np.cross(ray[len(t) // 2], up))))
    )
    f -= f[len(t) // 2]
    assert np.all(np.diff(f) < 0)
    u = np.interp(0.5, f[::-1], t[::-1])
    los = read("position", u) - line
    v = read("velocity", u)
    h = g.unit(los)
    scale = (
        0.0807
        * np.linalg.norm(los, axis=1)
        * np.sqrt(1 - (np.einsum("ij,j->i", h, up)) ** 2)
        / (2 * np.linalg.norm(v - (np.einsum("ij,j->i", h, v))[:, None] * h, axis=1))
    )
    np.testing.assert_allclose(scale[:149], g.scale(sc), atol=1e-12, rtol=1e-12)
    return scale, dict(
        note="Latitude, longitude, ellipsoid height along the straight 3-D chord. P148 and onward extrapolate the pixel line and chord past the given endpoint. This does not survey actual elevations.",
        pixel_step=axis.tolist(),
        worst_P0_148_rounding_or_projection_pixels=abs(pts[:149] - check[:149]).max(0).tolist(),
        samples=rr,
    )


def read(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def diff(x, y):
    z = abs(x - y)
    return dict(
        n=int(z.shape[0] * z.shape[1]),
        maximum=z.max(axis=(0, 1)).tolist(),
        changed=(z > 1e-8).sum(axis=(0, 1)).tolist(),
        rms=np.sqrt(np.mean(z * z, axis=(0, 1))).tolist(),
    )


def original_pitch(args, sc, ext, cent):
    pts = ext["pts"]
    keys = dict(central=a.sha(cent["raw"]), extended=a.sha(ext["raw"]))
    dst = args.out / "original_pitch.npz"
    if not dst.exists():
        low, x, checks = e.spectra(
            argparse.Namespace(work=args.ext), sc, pts, float(cent["prf"]), ext["first"]
        )
        banks = [u[402:-402] for u in x]
        assert all(len(x) == 2550 for x in banks)
        ids = np.r_[PROBES, 149:250]
        info = dict(pts=pts[ids], prf=float(cent["prf"]), lo=low, first=cent["first"])
        pil, qa = sweep.trace(info, banks, R, 850)
        assert qa["grid_disagreements"] == 0 and qa["max_direct_look_error"] < 1.0e-10
        tmp = dst.with_suffix(".pending.npz")
        np.savez_compressed(
            tmp, ids=ids, new=pil, checks=json.dumps(checks), qa=json.dumps(qa), **keys
        )
        tmp.replace(dst)
    z = read(dst)
    assert all(str(z[k]) == v for k, v in keys.items())
    np.testing.assert_array_equal(z["ids"], np.r_[PROBES, 149:250])
    comp = diff(z["new"][: len(PROBES)], cent["raw"][PROBES])
    assert max(comp["maximum"][:2]) <= 0.00010001, comp
    return z["new"][len(PROBES) :], dict(
        probes=PROBES.tolist(),
        matching_pitch=comp,
        dft=json.loads(str(z["checks"])),
        qa=json.loads(str(z["qa"])),
    )


def levels(m, shape):
    # Test offsets in metres directly on the native 5 cm grid. Keep the same pixel count and endpoints in each rectangle.
    boxes = LEVELS[shape]
    places = np.arange(-min(b[0] for b in boxes), len(m) - max(b[1] for b in boxes))
    heights = (
        np.arange(
            np.ceil(2 * (1 - min(b[2] for b in boxes))),
            np.floor(2 * (50 - max(b[3] for b in boxes))) + 1,
        )
        / 2
    )
    heights = np.r_[0.0, heights[abs(heights) >= 3]]
    q = np.flatnonzero(places == 0).item()
    cols = []
    rows = []
    for l, r, t, b in boxes:
        i = np.arange(l, r + 1)
        k = np.flatnonzero((Z >= t) & (Z <= b))
        z = k[None, :] + np.rint(20 * heights[:, None]).astype(int)
        assert Z[z].min() >= 1 and Z[z].max() <= 50
        cols.append(m[:, k].mean(axis=1, dtype=float)[places[:, None] + i].mean(1))
        rows.append(m[i, :].mean(axis=0, dtype=float)[z].mean(1))
    cols = np.array(cols)
    rows = np.array(rows)
    np.testing.assert_allclose(cols[:, q], rows[:, 0], rtol=1e-12, atol=1e-15)
    norm = cols.mean(0)
    vert = rows.mean(0)
    median = np.median(cols, axis=1)

    def detail(score, u, j):
        n = int((score >= score[j] - 1e-14).sum() - 1)
        return dict(
            at_least=n,
            others=len(u) - 1,
            top=float(score.max()),
            offsets=u[score >= score.max() - 1e-14].tolist(),
        )

    place = detail(norm, places, q)
    height = detail(vert, heights, 0)
    return dict(
        levels=cols[:, q].tolist(),
        median=median.tolist(),
        match=float(norm[q]),
        place=place,
        depth=height,
        strong=bool(
            (cols[:, q] > median).all()
            and all(q["at_least"] * 20 <= q["others"] for q in (place, height))
        ),
    )


def report(m):
    masses = stripe_mass(m, Z)
    initial = masses[120]
    choices = np.arange(len(masses))
    other = abs(choices - 120) >= 29
    winners = np.flatnonzero(masses == masses.max())
    threshold = choices[masses >= 0.95 * masses.max()]
    z = (Z >= 1) & (Z <= 50)
    return dict(
        profile=masses.tolist(),
        site_mass=float(initial),
        maximum=float(masses.max()),
        winners=winners.tolist(),
        pct95=threshold.tolist(),
        neighbor_pearson=float(np.corrcoef(masses[:-1], masses[1:])[0, 1]),
        all_rivals=int((masses >= initial).sum() - 1),
        disjoint_rivals=int((masses[other] >= initial).sum()),
        earlier=int((masses[:120] >= initial).sum()),
        later=int((masses[121:] >= initial).sum()),
        disjoint=int(other.sum()),
        best_disjoint=float(masses[other].max()),
        best_disjoint_start=int(choices[other][masses[other].argmax()]),
        peak_site=peak(m[120:149][:, z], Z[z]),
        global_peak=peak(m[:, z], Z[z], 0),
        broad=bool(np.all(masses[other] < initial) and np.any(abs(winners - 120) <= 14)),
        exact=bool(np.sum(masses >= initial) == 1),
        shapes={k: levels(m, k) for k in "ABC"},
    )


def evaluate(args, raw, ref, s, spacing, dt, layout, mode, k, case):
    corr = a.common(a.refs_array(ref), spacing, mode)
    data = a.complex_m(raw[:, :, :2] - corr, spacing)
    name = a.key("raw", R, layout, mode)
    path = args.prior / (name + "_map.npz")
    original, _ = a.get_maps(data[:149], s[:149], dt, path)
    maps, err = a.get_maps(data, s, dt, args.out / (name + "_" + case + ".npz"))
    eq = abs(original["b0.3"] - maps["b0.3"][:149])
    assert eq.max() == 0
    info = {}
    for L in [5, 10]:
        key = "b0.3_p" + str(L)
        old = original[key]
        new = maps[key]
        clipped = focus.support(maps["b0.3"][:149], L)
        np.testing.assert_array_equal(old, clipped)
        np.testing.assert_array_equal(new, focus.support(maps["b0.3"], L))
        A = report(old)
        B = report(new)
        changed = int(np.sum(old != new[:149]))
        assert np.array_equal(new[: 150 - L], old[: 150 - L])
        print(
            case,
            k,
            L,
            changed,
            A["all_rivals"],
            B["all_rivals"],
            B["disjoint_rivals"],
            B["winners"],
            B["broad"],
            B["exact"],
            B["peak_site"],
            flush=True,
        )
        info[str(L)] = dict(changed=changed, cropped=A, extended=B)
    return dict(
        algorithm=mode, layout=layout, trace=a.sha(data), reference=a.sha(corr), qa=err, gates=info
    )


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    cent = read(a.base(args.work, "raw", R))
    p = args.ext / "extended_F.npz"
    g.check(p, p.with_suffix(".sha256").read_text().split()[0])
    full = read(p)
    xx = np.r_[:149, 250:270]
    np.testing.assert_array_equal(cent["pts"], full["pts"][xx])
    np.testing.assert_allclose(cent["first"], full["first"] + 402, rtol=0, atol=1.0e-8)
    np.testing.assert_array_equal(cent["spacing"], full["spacing"])
    assert cent["prf"] == full["prf"]
    shared = diff(full["raw"][xx, 402:-402], cent["raw"])
    print(shared)
    g0 = g.scene(args.iceye, verify=not args.preview)
    try:
        np.testing.assert_array_equal(e.locations(g0), full["pts"])
        s, geom = geometry(g0, full["pts"])
        np.testing.assert_allclose(s[:149], cent["s"], rtol=1e-12, atol=1e-12)
        s[:149] = cent["s"]
        print(geom["samples"][6])
        if args.preview:
            return
        extra, qa = original_pitch(args, g0, full, cent)
    finally:
        g0.f.close()
    base = cent["raw"][:149]
    variants = {"joined": full["raw"][149:250, 402:-402], "same": extra}
    results = {}
    for case, arr in variants.items():
        tracks = np.concatenate([base, arr])
        assert tracks.shape == (250, 1701, 5)
        results[case] = {}
        for label, mode in baseline.RULES.items():
            layout = baseline.ALT.get(label, label)
            if layout == "F1":
                ref = cent["raw"][-20:]
            else:
                alt = read(a.supplement(args.prior, "raw", R, layout))
                assert str(alt["source"]) == a.sha(base)
                ref = alt["raw"]
            results[case][label] = evaluate(
                args,
                tracks,
                ref,
                s,
                cent["spacing"],
                float(cent["true_dt"]),
                layout,
                mode,
                label,
                case,
            )

    def decisions(field):
        return {
            k: all(
                q["extended"][field]
                for key in ("r66", "sign")
                for q in values[key]["gates"].values()
            )
            for k, values in results.items()
        }

    matched = {k: decisions(k) for k in ["broad", "exact"]}
    a.write(
        args.out / "line_extent.json",
        dict(
            plan=PLAN,
            decision=matched,
            robust={k: all(v.values()) for k, v in matched.items()},
            header=g.DESIGN["sha256"],
            nominal=geom,
            comparison=shared,
            extension=e.record(p),
            central=a.sha(base),
            precision=qa,
            levels={k: LEVELS[k] for k in "ABC"},
            variants=results,
            meaning="Joined uses fine context measurements only for P149 through P249. Same uses the original context step all the way across. A width 29 window has 221 other starts in the extension. Adjacent windows share 28 positions. No probability model for the ranks.",
        ),
    )
    print(matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["work", "prior", "ext", "iceye", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    run(p.parse_args())
