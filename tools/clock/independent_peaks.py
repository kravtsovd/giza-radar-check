"""Search paired replicas at a known pixel. No depth, echo model or frequency during selection.
Plan https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899
Use prior outputs of independent_point.py, and position data fetched with fetch.py.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import independent_geometry as geo
import independent_locations as loc
import independent_image as bp

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899"
IDS = ["kh_disc", "kh_ing_basso", "kh_orizz", "kh_camera"]
PRIORS = [
    "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7686785162",
    "https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683719602",
]
MODES = ("two", "one")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# the input is only the same 35 columns centered on each site, including the power kernel at the outer neighbors. The aperture length is common across 25 searches.
def choose(data, y):
    N, K = data.shape
    assert K == 35 and np.iscomplexobj(data)
    p = abs(data.astype(complex)) ** 2
    # Never take a difference of two large prefix sums here. A strong central peak may dwarf the outer bins.
    roi = np.lib.stride_tricks.sliding_window_view(p, (5, 3))
    groups = np.sum(roi, axis=(-1, -2))
    r = (y - 2 + np.arange(-2, 3) * 16).repeat(5)
    c = np.tile(np.arange(5) * 8, 5)
    high = min(r.min(), len(groups) - 1 - r.max()) // 2
    d = np.arange(24, high + 1)
    assert len(d) > 10

    def pair(power):
        left = groups[r[:, None] - power * d, c[:, None]]
        right = groups[r[:, None] + power * d, c[:, None]]
        return np.minimum(left, right)

    a, b = pair(1), pair(2)

    def search(scores):
        peak = scores.argmax(1)
        level = scores[np.arange(25), peak]
        order = np.delete(np.arange(25), 12)
        j = order[level[order].argmax()]
        assert np.isfinite(level).all()
        return dict(
            offset=int(d[peak[12]]),
            power=float(level[12]),
            best_neighbor_power=float(level[j]),
            best_neighbor_offset=int(d[peak[j]]),
            neighbor_delta=[int(r[j] - r[12]), int(c[j] - c[12])],
            neighbors_at_least=int(sum(level[order] >= level[12])),
            neighbors_equal=int(sum(level[order] == level[12])),
            wins=bool(level[12] > level[j]),
        )

    ans = dict(two=search(np.sqrt(a * b)), one=search(a), limit=int(high))
    # Direct pixel summation for one central and one corner pair checks the zero points and both axes.
    for k in (0, 12):
        for j in (0, len(d) // 2, len(d) - 1):
            for order, P in ((1, a), (2, b)):
                value = min(
                    p[i : i + 5, c[k] : c[k] + 3].sum()
                    for i in r[k] + d[j] * np.array([-order, order])
                )
                assert np.isclose(P[k, j], value, atol=1e-16, rtol=1e-12)
    return ans


def convert(g, d, site):
    b = d["b"]
    gr = bp.grid(g, d["s"])
    y, x = d["pixels"][site, loc.TARGET]
    spot = gr["y"][y] * g["az"] + gr["x"][x] * gr["u"]
    half = b["sep"] // 2 + b["mask"] // 2
    kk = (
        np.arange(b["first_center"] - half, b["first_center"] + b["step"] * (b["K"] - 1) + half + 1)
        * b["delta"]
    )
    h = geo.geometry(g, spot, {"centers": kk})
    midt = h["time"]
    slope = b["delta"] / np.median(abs(np.diff(midt)))
    t = geo.geometry(g, d["position"][site, loc.TARGET], b)
    rate = abs(float(np.polyfit(t["time"], t["rate"], 1)[0])) / (2 * np.pi)
    return dict(
        Hz_per_row=float(slope * g["da"] / 4),
        Hz_per_index=float(rate),
        spacing_m=float(g["da"] / 4),
        ky_slope=float(slope),
    )


def errors(out, scale, depth):
    expected_hz = float(geo.path_index(depth) * scale["Hz_per_index"])
    expected_offset = expected_hz / scale["Hz_per_row"]
    assert 24 <= expected_offset <= out["limit"]
    for label in MODES:
        v = out[label]
        hz = v["offset"] * scale["Hz_per_row"]
        predicted = float(geo.depth(hz / scale["Hz_per_index"]))
        v.update(
            frequency_Hz=hz,
            frequency_error_Hz=hz - expected_hz,
            label_m=predicted,
            label_error_m=predicted - depth,
            within_2m=abs(predicted - depth) <= 2,
            offset_error_m=float((v["offset"] - expected_offset) * scale["spacing_m"]),
        )
        v["both"] = v["within_2m"] and v["wins"]
    return expected_hz, expected_offset


def site_test(g, d, r, measured, work, source, i):
    stem = source["name"]
    name = IDS[i // 5]
    assert d["rows"][i]["group"] == "port" and d["rows"][i]["id"] == name
    y, x = map(int, d["pixels"][i, loc.TARGET])
    raw = measured[:, x - 17 : x + 18]
    file = work / (stem + "_point_" + name + ".npz")
    meta = json.loads(file.with_suffix(".json").read_bytes())
    assert digest(file) == meta["sha256"] and meta["image"] == r["npz"]
    with np.load(file, allow_pickle=False) as data:
        ix = np.searchsorted(data["cols"], np.arange(x - 17, x + 18))
        assert np.array_equal(data["cols"][ix], np.arange(x - 17, x + 18))
        points = data["images"][:, : len(raw), :][:, :, ix]
    assert points.shape == (3,) + raw.shape
    core = np.s_[y - 12 : y + 12, 1:33]
    energy = lambda v: float(np.sum(abs(v[core].astype(complex)) ** 2))
    gain = float(np.sqrt(energy(raw) / energy(points[0])))
    prior = source["sites"][i // 5]
    assert abs(gain / prior["equal_power_scale"] - 1.0) < 1.0e-10
    trials = {"scene": choose(raw, y)}
    for ix, mm in enumerate([0, 1, 10]):
        pt = points[ix]
        trials["isolated_" + str(mm)] = choose(pt, y)
        for power in (1, 100):
            trials[f"mixed_{power}_{mm}"] = choose(raw + np.float32(gain * np.sqrt(power)) * pt, y)
    sc = convert(g, d, i)
    truth = prior["position"]
    assert truth["rc"] == [y, x] and truth["id"] == name
    for v in trials.values():
        hz, offset = errors(v, sc, truth["depth_m"])
    assert abs(hz - abs(truth["mean_Hz"])) < 0.02
    return dict(
        id=name,
        block=stem,
        inputs=[meta["image"], meta["sha256"]],
        site_rc=[y, x],
        scale=sc,
        depth_input_m=truth["depth_m"],
        Hz_input=hz,
        offset_input_rows=offset,
        trials=trials,
    )


def report(rows):
    output = {}
    for method in MODES:
        block = {}
        for case in rows[0]["trials"]:
            cuts = [r["trials"][case][method] for r in rows]
            repeated = [
                k for k in IDS if all(x["both"] for r, x in zip(rows, cuts) if r["id"] == k)
            ]
            err = np.array([abs(x["label_error_m"]) for x in cuts])
            near = [abs(x["frequency_error_Hz"]) for x in cuts]
            block[case] = dict(
                within=sum(x["within_2m"] for x in cuts),
                wins=sum(x["wins"] for x in cuts),
                both=sum(x["both"] for x in cuts),
                complete=repeated,
                median_absolute_label_error_m=float(np.median(err)),
                largest_absolute_label_error_m=float(max(err)),
                median_absolute_error_Hz=float(np.median(near)),
            )
        for key in ("mixed_100_10", "mixed_100_1", "mixed_1_10", "mixed_1_1"):
            p = key.split("_")[1]
            block[key]["specific"] = [
                k
                for k in block[key]["complete"]
                if k not in block["scene"]["complete"]
                and k not in block["mixed_" + p + "_0"]["complete"]
            ]
        output[method] = block
    return output


def main(a):
    rows = []
    pins = {}
    for day in geo.DAY:
        for start in bp.CFG["initial"]:
            stem = f"{day}_{start}_image"
            src = a.work / (stem + ".npz")
            r = json.loads(src.with_suffix(".json").read_bytes())
            assert digest(src) == r["npz"]
            with np.load(src, allow_pickle=False) as z:
                measured = z["image"][: r["native_rows"]]
            source = json.loads((a.work / (stem + "_point.json")).read_bytes())
            assert source["name"] == stem and source["signal_sha256"] == r["signal_sha256"]
            g = geo.fields(a.cache, day, start)
            d = loc.positions(g)
            for i in range(0, 20, 5):
                rows.append(site_test(g, d, r, measured, a.work, source, i))
            pins[stem] = [r["source"], r["signal_sha256"], r["pvp_sha256"]]
    result = report(rows)
    matched = result["two"]["mixed_100_10"]["specific"]
    for method, x in result.items():
        for k, v in x.items():
            print(
                method,
                k,
                v["within"],
                v["wins"],
                v["both"],
                round(v["median_absolute_label_error_m"], 2),
                v["complete"],
                v.get("specific"),
            )
    assert len(rows) == 16
    out = dict(
        plan=PLAN,
        prior=PRIORS,
        inputs=pins,
        summary=result,
        matched=matched,
        passed=len(matched) >= 3,
        note="The point location is given. Frequency is estimated on a mixed complex image before interpreting its label. Only inserted motion has a known target. For scene and stationary trials a hit is a false match to the assigned number. The four blocks span two dates.",
        rows=rows,
    )
    a.out.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "cache", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    main(p.parse_args())
