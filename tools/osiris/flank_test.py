"""Refit X50 Osiris after changing a single reference vector per look pair.

Plan, source archive links and figure tolerances:
https://github.com/kravtsovd/giza-radar-check/issues/38
Use --work for the local sweep.py cache and --out for this replay.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import time
import json
from pathlib import Path
import x50 as g
from x50 import np
import sweep
import focus as f
from score_sweep import Z50, SITE, compare_figure, describe, peak

RAW, ALT = 88.57, 1.0
CASES = ("raw", "c1", "c2", "noise")
PRIMARY = ("F1", "F2")
EXTENDED = ("r54", "r66", "r106")
OFFSETS = {"F2": 42, "r54": 54, "r66": 66, "r106": 106}
METHODS = ("spatial", "arithmetic", "component", "metre", "signed-component", "signed-length")
CHECKS = (5, 10)
ISSUE = "https://github.com/kravtsovd/giza-radar-check/issues/38"


def sha(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def write(file, obj):
    tmp = file.with_suffix(".pending")
    tmp.write_text(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    )
    tmp.replace(file)


# offsets are applied to the same ten interpolated centers, before any rounding drift at control lines.
def centers(pts, layout):
    if layout == "F1":
        return pts[-20:].copy()
    u = g.line(g.LINE[:, 3:], np.linspace(0, 148, 10), g.G["line_m"])
    delta = pts[0] - np.rint(g.LINE[0, 3:]).astype(int)
    assert delta[1] == 0
    d = OFFSETS[layout]
    q = np.rint(np.vstack((u - [d, 0], u + [d, 0]))).astype(int) + delta
    assert np.array_equal(q[:10] + [2 * d, 0], q[10:])
    return q


def overlap(pts, q):
    def areas(a, b, w, h):
        shape = np.array([w, h])
        return np.prod(np.maximum(0, shape - abs(a[:, None, :] - b[None, :, :])), axis=-1) / (w * h)

    result = {}
    for shape in ((128, 128), (24, 32)):
        cut = areas(q, pts[:149], *shape)
        between = areas(q, q, *shape)
        side = np.triu(between, 1)
        result["x".join(map(str, shape))] = dict(
            ref_target_pairs=int((cut > 0).sum()),
            of=20 * 149,
            targets_with_overlap=int((cut.max(0) > 0).sum()),
            refs_with_overlap=int((cut.max(1) > 0).sum()),
            max_fraction=float(cut.max()),
            ref_ref_pairs=int((side > 0).sum()),
            of_ref_ref=190,
            opposite_ref_pairs=int((between[:10, 10:] > 0).sum()),
            of_opposite=100,
        )
    return result


def refs_array(raw):
    return raw[-20:, :, :2].reshape(2, 10, sweep.N, 2).transpose(0, 2, 1, 3)


def stats(ref):
    axes = {}
    for j, key in enumerate(("az", "range")):
        x = ref[..., j]
        signs = (x.min(-1) < 0) & (x.max(-1) > 0)
        axes[key] = dict(
            samples=int(x.size),
            neg=int((x < 0).sum()),
            zero=int((x == 0).sum()),
            sets=int(signs.size),
            mixed=int(signs.sum()),
            all_positive=int((x.min(-1) > 0).sum()),
            any_zero=int((x == 0).any(-1).sum()),
            any_negative=int((x < 0).any(-1).sum()),
        )
    return axes


def gmean(x, axis):
    with np.errstate(divide="ignore"):
        return np.exp(np.log(x).mean(axis=axis))


def common(ref, spacing, method):
    v = ref.mean(axis=-2)
    if method == "spatial":
        y = f.geometric_median(ref)
    elif method == "arithmetic":
        y = v
    elif method == "component":
        y = np.median(ref, axis=-2)
    elif method == "metre":
        y = f.geometric_median(ref * spacing) / spacing
    elif method == "signed-component":
        y = gmean(abs(ref), -2) * np.sign(v)
    elif method == "signed-length":
        mv = np.linalg.norm(v, axis=-1, keepdims=True)
        direction = np.divide(v, mv, out=np.zeros_like(v), where=mv > 0)
        y = direction * gmean(np.linalg.norm(ref, axis=-1, keepdims=True), -2)
    else:
        raise ValueError(method)
    assert np.isfinite(y).all() and y.shape == (2, sweep.N, 2)
    return y.mean(axis=0)


def complex_m(t, spacing):
    z = t * spacing
    return z[..., 0] + 1j * z[..., 1]


def base(work, case, b):
    return work / ("sweep_" + sweep.name(case, b, 850) + ".npz")


def supplement(out, case, b, layout):
    return out / (sweep.name(case, b, 850) + "_" + layout + ".npz")


def batches():
    yield "raw", RAW
    yield "raw", ALT
    for c in CASES[1:]:
        yield c, RAW


def layouts(case):
    return PRIMARY + EXTENDED if case == "raw" else PRIMARY


def acquire(iceye, work, out):
    sc = g.scene(iceye)
    work.mkdir(parents=True, exist_ok=True)
    try:
        for case, b in batches():
            sweep.do(sc, work, case, b)
            with np.load(base(work, case, b), allow_pickle=False) as z:
                pts = z["pts"]
                fingerprint = sha(z["raw"][:149])
                info, X = sweep.bank_inputs(sc, case, work, b, 850)
                for k in ("pts", "s", "true_dt", "spacing", "prf", "first", "lo"):
                    assert np.allclose(info[k], z[k], rtol=1e-13, atol=1e-13), k
            for layout in layouts(case)[1:]:
                q = centers(pts, layout)
                dest = supplement(out, case, b, layout)
                if dest.is_file():
                    with np.load(dest, allow_pickle=False) as x:
                        assert str(x["source"]) == fingerprint and np.array_equal(x["pts"], q)
                    continue
                assert (
                    q[:, 1].min() - info["lo"] >= 64
                    and q[:, 1].max() + 64 <= info["lo"] + X[0].shape[1]
                )
                print("start", dest.name, flush=True)
                raw, qa = sweep.trace(dict(info, pts=q), X, b, 850, check=True)
                assert raw.shape == (20, sweep.N, 5) and np.isfinite(raw).all()
                assert qa["grid_disagreements"] == 0
                tmp = dest.with_suffix(".pending.npz")
                np.savez_compressed(tmp, source=fingerprint, pts=q, raw=raw, qa=json.dumps(qa))
                tmp.replace(dest)
            del X, info
    finally:
        sc.f.close()


# a common shift disappears under spatial differencing, although nonlinear focusing need not preserve the invariance.
def invariant(y, orig, centered):
    v = y - y.mean(0)
    err = dict(
        adjacent_m=float(abs(np.diff(y, axis=0) - np.diff(orig, axis=0)).max()),
        centered_m=float(abs(v - centered).max()),
    )
    assert max(err.values()) < 1.0e-13
    return err, v


def key(case, b, layout, method):
    return "_".join((sweep.name(case, b, 850), layout, method))


def get_maps(y, s, dt, dest):
    checksum = sha(y) + sha(s) + repr(dt)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            if str(z["stamp"]) != checksum:
                raise ValueError("Changed input for " + dest.name)
            return {k: z[k] for k in ("b0.3", "b0.3_p5", "b0.3_p10")}, float(z["err"])
    stamp = time.monotonic()
    maps, checks = f.focus(
        y,
        s,
        dt,
        z=Z50,
        w=1300,
        boundary=2.0,
        ratios=(0.3,),
        positions=CHECKS,
        lambda_m=0.0807481657,
        check=True,
    )
    tmp = dest.with_suffix(".pending.npz")
    np.savez_compressed(tmp, stamp=checksum, err=max(checks), **maps)
    tmp.replace(dest)
    print("focused", dest.stem, round(time.monotonic() - stamp, 2), flush=True)
    return maps, max(checks)


def diagnose(out, record, layout, method, y, s, dt, err, coherence, main, compare=None):
    case, b = record["case"], record["gap"]
    k = key(case, b, layout, method)
    maps, e = get_maps(y, s, dt, out / (k + "_map.npz"))
    result = dict(
        layout=layout,
        method=method,
        err=err,
        direct_ols_max=e,
        maps={},
        target_mean_coherence=coherence,
        corrected_sha256=sha(y),
        corrected_rms_mm=float(1e3 * np.mean(abs(y) ** 2) ** 0.5),
    )
    if compare is not None:
        for which, m in compare.items():
            if which == "open":
                continue
            diff = np.abs(m - maps[which])
            result.setdefault("vs_centered", {})[which] = dict(
                max_delta=float(diff.max()),
                changed_mask=int(np.count_nonzero((m > 0) != (maps[which] > 0))),
                changed_values=int((diff > 0).sum()),
            )
    for gate in CHECKS:
        a = maps["b0.3_p" + str(gate)]
        d = describe(a)
        others = np.asarray(d.pop("mass_all"))[:-1]
        z = f.support(maps["b0.3"][SITE], gate)
        d.update(
            others_tied=int((others == d["mass"]).sum()),
            best_start=int(others.argmax()),
            best_other=float(others.max()),
            empty_line=not bool(a.any()),
            empty_site=not bool(a[SITE].any()),
            map_sha256=sha(a),
            limited_peak=peak(z, Z50),
            limited_lit_pct=100 * float((z > 0).mean()),
        )
        if case == "raw":
            row = next(row for row in sweep.PLAN["observed_sweep"]["values"] if row[0] == b)
            d["picture"] = compare_figure(row, a[SITE], coherence, Z50)
            d["crop_picture"] = compare_figure(row, z, coherence, Z50)
        result["maps"][str(gate)] = d
    record["methods"][layout + "_" + method] = result
    if main is not None and layout in PRIMARY and method == "spatial":
        ref = main
        for which in ("b0.3_p5", "b0.3_p10"):
            a = ref[which]
            bmap = maps[which]
            union = int(((a > 0) | (bmap > 0)).sum())
            result.setdefault("vs_F1", {})[which] = dict(
                changed_mask=int(((a > 0) != (bmap > 0)).sum()),
                union=union,
                intersection=int(((a > 0) & (bmap > 0)).sum()),
                max_delta=float(abs(a - bmap).max()),
            )
    return maps


def score(work, out, case, b):
    with np.load(base(work, case, b), allow_pickle=False) as z:
        raw, s, dt, spacing, pts = z["raw"], z["s"], float(z["true_dt"]), z["spacing"], z["pts"]
        expected = f.correct(z)
        qa = json.loads(str(z["tracking"]))
    assert raw.shape == (169, 1701, 5) and len(s) == 149
    center = raw[:149].copy()
    center.setflags(write=False)
    fingerprint = sha(center)
    x = center[:, :, :2]
    original = complex_m(x, spacing)
    centered = original - original.mean(0)
    coherence = float(center[SITE, :, 2].mean())
    assert coherence == qa["cluster_mean_coherence"]
    record = dict(
        case=case,
        gap=b,
        target_sha256=fingerprint,
        spacing=spacing.tolist(),
        target_coherence_sha256=sha(center[:, :, 2]),
        qa=qa,
        layouts={},
        methods={},
    )
    baseline = diagnose(out, record, "line", "mean", centered, s, dt, {}, coherence, None)
    first = None
    for layout in layouts(case):
        q = centers(pts, layout)
        if layout == "F1":
            updated, checks = raw[-20:], qa
        else:
            with np.load(supplement(out, case, b, layout), allow_pickle=False) as z:
                assert str(z["source"]) == fingerprint and np.array_equal(z["pts"], q)
                updated, checks = z["raw"], json.loads(str(z["qa"]))
        ref = refs_array(updated)
        record["layouts"][layout] = dict(
            centers=q.tolist(),
            overlap=overlap(pts, q),
            signs=stats(ref),
            new_raw_sha256=sha(updated),
            checks=checks,
        )
        variants = METHODS if case == "raw" and layout in PRIMARY else METHODS[:1]
        for method in variants:
            correction = common(ref, spacing, method)
            y = complex_m(x - correction, spacing)
            err, demeaned = invariant(y, original, centered)
            if layout == "F1" and method == "spatial":
                assert np.array_equal(y, expected)
            maps = diagnose(out, record, layout, method, y, s, dt, err, coherence, first)
            a = complex_m(correction, spacing)
            now = record["methods"][layout + "_" + method]
            now.update(
                correction_rms_mm=float(np.mean(abs(a) ** 2) ** 0.5 * 1e3),
                correction_sha256=sha(correction),
            )
            if layout == "F1" and method == "spatial":
                first = maps
                old = work / ("view_" + sweep.name(case, b, 850) + ".npz")
                if old.exists():
                    with np.load(old, allow_pickle=False) as z:
                        for name in ("b0.3", "b0.3_p5", "b0.3_p10"):
                            assert np.allclose(first[name], z[name], rtol=1.0e-6, atol=1.0e-9)
            if layout in PRIMARY and method == "spatial":
                diagnose(
                    out,
                    record,
                    layout,
                    "recentered",
                    demeaned,
                    s,
                    dt,
                    err,
                    coherence,
                    None,
                    baseline,
                )
            assert sha(center) == fingerprint
    return record


def aggregate(results):
    raw = [next(r for r in results if r["case"] == "raw" and r["gap"] == b) for b in (ALT, RAW)]
    controls = [r for r in results if r["case"] != "raw"]
    combined = {}
    for k in raw[0]["methods"]:
        a = {}
        for gate in ("5", "10"):
            x, y = [r["methods"][k]["maps"][gate] for r in raw]
            row = dict(
                both_full=all(r["picture"]["all_within_limits"] for r in (x, y)),
                both_limited=all(r["crop_picture"]["all_within_limits"] for r in (x, y)),
            )
            if all(k in c["methods"] for c in controls):
                ctrl = {c["case"]: c["methods"][k]["maps"][gate]["mass"] for c in controls}
                row.update(
                    control_masses=ctrl,
                    site=y["mass"],
                    control_ties=sum(v == y["mass"] for v in ctrl.values()),
                    beats_controls=all(v < y["mass"] for v in ctrl.values()),
                    localizes=bool(
                        y["others_at_least"] == 0 and all(v < y["mass"] for v in ctrl.values())
                    ),
                )
            a[gate] = row
        if "localizes" in a["5"]:
            a["both_gates"] = a["5"]["localizes"] and a["10"]["localizes"]
        combined[k] = a
    return combined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iceye", type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--stage", choices=["all", "acquire", "score"], default="all")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage != "score":
        if not a.iceye:
            p.error("supply --iceye pointing to the public scene")
        acquire(a.iceye, a.work, a.out)
    if a.stage != "acquire":
        results = []
        for case, b in batches():
            r = score(a.work, a.out, case, b)
            write(a.out / ("flank_" + sweep.name(case, b, 850) + ".json"), r)
            results.append(r)
        write(a.out / "summary.json", dict(plan=ISSUE, comparisons=aggregate(results)))


if __name__ == "__main__":
    main()
