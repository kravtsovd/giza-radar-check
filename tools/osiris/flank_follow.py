"""Post-selection tests for the Osiris end strip.
https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7686992958

Use the sweep.py cache with all 25 offsets and the flank_test.py cache.
Extra references and focused maps are cached in a separate output folder.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import flank_test as a
from score_sweep import Z50, SITE, describe, stripe_mass, peak
import sweep

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7686992958"
RULES = {"F1": "spatial", "F2": "spatial", "r66": "spatial", "sign": "signed-component"}
CASES = ("raw", "c1", "c2", "noise")
ALT = {"sign": "F1"}
PRIMARY = 88.57


# A new bank is never paired with old targets unless the sample grids agree exactly.
def layouts(args, sc, name, gap):
    src = a.base(args.work, name, gap)
    if not src.exists():
        sweep.do(sc, args.work, name, gap)
    with np.load(src, allow_pickle=False) as x:
        raw = x["raw"]
        target = raw[:149]
        assert raw.shape == (169, 1701, 5)
        assert np.isfinite(raw).all()
        fingerprint = a.sha(target)
        pts = x["pts"]
        dt = float(x["true_dt"])
        s = x["s"]
        spacing = x["spacing"]
        old = {k: x[k] for k in ("pts", "s", "true_dt", "spacing", "prf", "first", "lo")}
    refs = {"F1": raw[-20:]}
    info = X = None
    for kind in ("F2", "r66"):
        loc = a.centers(pts, kind)
        fn = a.supplement(args.prior, name, gap, kind)
        if not fn.exists():
            fn = a.supplement(args.out, name, gap, kind)
        if not fn.exists():
            if info is None:
                info, X = sweep.bank_inputs(sc, name, args.work, gap, 850)
                for k in old:
                    assert np.array_equal(old[k], info[k]), k
            assert loc[:, 1].min() - info["lo"] >= 64
            assert loc[:, 1].max() + 64 <= info["lo"] + X[0].shape[1]
            data, qa = sweep.trace(dict(info, pts=loc), X, gap, 850)
            assert data.shape == (20, 1701, 5) and np.isfinite(data).all()
            tmp = fn.with_suffix(".pending.npz")
            np.savez_compressed(tmp, source=fingerprint, pts=loc, raw=data, qa=json.dumps(qa))
            tmp.replace(fn)
        with np.load(fn, allow_pickle=False) as x:
            assert str(x["source"]) == fingerprint
            assert np.array_equal(x["pts"], loc)
            qa = json.loads(str(x["qa"]))
            assert qa["grid_disagreements"] == 0 and qa["max_direct_look_error"] < 1.0e-10
            refs[kind] = x["raw"]
    return target, refs, s, dt, spacing


def summarize(M):
    m = stripe_mass(M, Z50)
    assert m.shape == (121,)
    j = m[:-1]
    d = describe(M)
    assert d["mass"] == m[-1]
    return dict(
        strip=d["cluster_peak"],
        global_peak=d["whole_line_peak"],
        local_40=d["P124_38_to_42"],
        lit=d["lit_pct"],
        last=m[-1],
        first=m[0],
        maximum=m.max(),
        best_start=int(m.argmax()),
        best_disjoint=d["best_disjoint"],
        at_least=int((j >= m[-1]).sum()),
        tied=int((j == m[-1]).sum()),
        at_least_disjoint=d["outside_at_least"],
        winner=bool(m[-1] > j.max()),
        best_competitor=float(j.max()),
        profile=m.tolist(),
        map_sha256=a.sha(M),
    )


def evaluate(args, sc, name, gap):
    target, refs, s, dt, spacing = layouts(args, sc, name, gap)
    center = a.complex_m(target[:, :, :2], spacing)
    base = center - center.mean(0)
    obj = dict(
        case=name,
        gap=gap,
        target=a.sha(target),
        coherence=float(target[SITE, :, 2].mean()),
        methods={},
    )
    for k, method in RULES.items():
        layout = ALT.get(k, k)
        ref = refs[layout]
        tag = a.key(name, gap, layout, method)
        corr = a.common(a.refs_array(ref), spacing, method)
        y = a.complex_m(target[:, :, :2] - corr, spacing)
        err, _ = a.invariant(y, center, base)
        prev = args.prior / (tag + "_map.npz")
        dest = prev if prev.exists() else args.out / prev.name
        first = args.work / ("view_" + sweep.name(name, gap, 850) + ".npz")
        if layout == "F1" and method == "spatial" and first.exists():
            with np.load(first, allow_pickle=False) as x:
                assert np.allclose(x["s"], s) if "s" in x.files else True
                m = {z: x[z] for z in ("b0.3_p5", "b0.3_p10")}
            if prev.exists():
                other, _ = a.get_maps(y, s, dt, prev)
                for z in m:
                    assert np.array_equal(other[z], m[z])
        else:
            m, _ = a.get_maps(y, s, dt, dest)
        gates = {str(g): summarize(m["b0.3_p" + str(g)]) for g in (5, 10)}
        obj["methods"][k] = dict(
            layout=layout,
            method=method,
            ref=a.sha(ref),
            err=err,
            input_sha256=a.sha(y),
            gates=gates,
            both=all(w["winner"] for w in gates.values()),
        )
    print("read", name, gap, [r for r in obj["methods"] if obj["methods"][r]["both"]], flush=True)
    a.write(args.out / ("recheck_" + sweep.name(name, gap, 850) + ".json"), obj)
    return obj


def test(items):
    outcomes = {}
    for k in RULES:
        row = {}
        for gate in ("5", "10"):
            v = [o["methods"][k]["gates"][gate] for o in items]
            s = v[0]["last"]
            m = np.r_[tuple(np.array(x["profile"]) for x in v[1:])]
            assert m.shape == (363,)
            row[gate] = dict(
                site=s,
                on_line=v[0]["at_least"],
                control_at_least=int((m >= s).sum()),
                control_tied=int((m == s).sum()),
                max_control=float(m.max()),
                beat_ends=bool(s > max(max(x["first"], x["last"]) for x in v[1:])),
                beat_all=bool(s > m.max() and v[0]["winner"]),
            )
        row["both"] = row["5"]["beat_all"] and row["10"]["beat_all"]
        outcomes[k] = row
    return outcomes


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    sc = a.g.scene(args.iceye)
    try:
        h = sweep.PLAN["observed_sweep"]["declared_shifts"]
        assert len(h) == len(set(h)) == 25 and h[-1] == PRIMARY
        items = [evaluate(args, sc, case, PRIMARY) for case in CASES]
        outcomes = test(items)
        print(json.dumps(outcomes), flush=True)
        x = [evaluate(args, sc, "raw", g) for g in h[:-1]] + [items[0]]
        summary = {}
        for k in RULES:
            g0 = [v["methods"][k] for v in x]
            summary[k] = dict(
                both=[g for g, v in zip(h, g0) if v["both"]],
                by_gate={
                    gate: [g for g, v in zip(h, g0) if v["gates"][gate]["winner"]]
                    for gate in ("5", "10")
                },
            )
        a.write(
            args.out / "flank_follow.json",
            dict(
                plan=PLAN,
                criteria="1 to 50 m cumulative positive score. Strict winner against 120 other windows and, at 88.57 Hz, 363 control windows. Post-selection only.",
                control=outcomes,
                summary=summary,
                targets=x,
                controls=items[1:],
            ),
        )
        print(json.dumps(summary), flush=True)
    finally:
        sc.f.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("iceye", "work", "prior", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
