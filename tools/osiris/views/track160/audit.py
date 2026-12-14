"""Independent map-only audit of Issue 38. Python 3.10+, NumPy 1.23+.

Run python audit.py MAPS_DIRECTORY terrain_lines.json --output evidence.json
The directory must contain result.json and 30 view_*_nominal.npz files.
No network, product imagery or original scoring modules are used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

ISSUE = "https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-"
SOURCES = {
    "protocol": ISSUE + "7691699349",
    "amendment": ISSUE + "7691761591",
    "prior": ISSUE + "7687689760",
    "line": "https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json",
    "boxes": "https://www.accadradinuovo.com/Lab/giza_sar/sette_filtri/linea_intera/line_test_3dec_en.zip",
    "boxes_sha256": "089104d34f67adb17e70f39c926346a2459ae33fecbab1b123aef39057ec8420",
    "model": "https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html",
    "model_sha256": "c2f748276b22c207d207a3438528d0b2316dfb12537c7e3dd6ebfbac7a936a29",
    "mesh_metadata": "https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0?f=pjson",
    "height_crs": "https://epsg.io/5773",
    "section": "https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=13",
    "section_pdf_sha256": "6432a210d78050a9effec1b6032d059e4ba0fbc1fb31c1db524d1bbab33a3bf6",
    "geoid": "https://cdn.proj.org/us_nga_egm96_15.tif",
    "field": "https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations",
    "excavation": "https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=11",
}
PROFILE_SHA = "389e57f398708cb7effc39ae3dbc4fa2ce782ae0f6a4f3bc7caa22dc2f1eb20f"
LABELS = ("chord", "0", "-1.74", "-11.5", "-10", "-5", "5", "10")
METHODS = ("fixed_r66", "fixed_sign", "moved_r66", "moved_sign")
TRIALS = [(key, run) for key in METHODS for run in (5, 10)]
TESTS = {"-1.74": "-11.5", "-11.5": "-1.74", "-10": "-1.74"}
KEYS = ("1", "2", "3", "12", "13", "23", "123", "balanced")
# Depth edges in integer centimetres. The map starts at 10 cm.
BOXES = {
    "A": [(137, 143, 530, 820), (134, 143, 1930, 2210), (131, 143, 2820, 3350)],
    "B": [(137, 143, 940, 1190), (134, 143, 2320, 2600), (131, 143, 3240, 3470)],
    "C": [(137, 143, 697, 962), (134, 144, 2075, 2355), (131, 142, 2977, 3427)],
}
# Diagnostic envelopes from Figure 2 use the B horizontal intervals only.
SECTION = [(137, 143, 754, 1050), (134, 143, 2121, 2430), (131, 143, 3060, 3345)]
EPS = 1e-14
TICKS = np.arange(2, 1001)
FLOOR = 44.799
FIELD_TIE = 15.415
GEOID_TIE = 15.4574


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def compare(actual, expected, errors, field):
    if isinstance(actual, dict):
        require(set(actual) == set(expected), (field, set(actual) ^ set(expected)))
        for key in actual:
            compare(actual[key], expected[key], errors, field + "." + key)
    elif isinstance(actual, (list, tuple)):
        require(len(actual) == len(expected), (field, "length"))
        for x, y in zip(actual, expected):
            compare(x, y, errors, field)
    elif isinstance(actual, (float, np.floating)):
        delta = abs(float(actual) - expected)
        kind = "strip" if field.split(".")[-1] in ("site_mass", "profile", "maximum", "best_disjoint") else "score"
        errors[kind] = max(errors[kind], delta)
        require(delta <= (1e-10 if kind == "strip" else EPS), (field, actual, expected))
    else:
        require(actual == expected, (field, actual, expected))


def geodetic_heights():
    # Closed-form WGS84 inversion, independent of the source iterative routine.
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    e2 = 1 - (b / a)**2
    lat, lon = np.deg2rad([[29.97589267, 29.9755428], [31.13380073, 31.13527728]])
    ht = np.array([75.855, 61.905])
    n = a / np.sqrt(1 - e2 * np.sin(lat)**2)
    r = (n + ht) * np.cos(lat)
    u, v = np.array([r * np.cos(lon), r * np.sin(lon), (n * (1 - e2) + ht) * np.sin(lat)]).T
    x, y, z = u[:, None] + (v - u)[:, None] * (np.arange(250) / 147.685)
    r = np.hypot(x, y)
    t = np.arctan2(a*z, b*r)
    p = np.arctan2(z + b*e2/(1-e2)*np.sin(t)**3, r - a*e2*np.cos(t)**3)
    return r / np.cos(p) - a / np.sqrt(1 - e2*np.sin(p)**2)


def survey(out, terrain):
    h = {k: np.array([item[0] for item in v]) for k, v in terrain["offset_north_m"].items()}
    h["chord"] = geodetic_heights()
    pos = out["geometry"]
    unique, checks, height_error, details = set(), 0, 0., {}
    scales = {pt["P"]: pt["scale"] for pt in pos["chord"]["markers"]}
    for key in LABELS:
        g = pos[key]
        points = g["targets_azimuth_range"] + g["references_azimuth_range"]
        require(len(points) == 290 and h[key].shape == (250,), key)
        unique.update(map(tuple, points))
        for pt in g["markers"]:
            i = pt["P"]
            height_error = max(height_error, abs(pt["lat_lon_hae"][2] - h[key][i]))
            require(pt["scale"] == scales[i] and pt["pixel"] == points[i], (key, pt))
            require(np.array_equal(np.rint(pt["projected"]), pt["pixel"]), (key, "rounding"))
            checks += 1
        band = slice(137, 144)
        details[key] = {
            "P143_pixel": points[143], "P140_height_m": h[key][140],
            "P137_143_minus_chord_m": (h[key] - h["chord"])[band].round(6).tolist(),
            "P137_143_minus_line0_m": (h[key] - h["0"])[band].round(6).tolist(),
            "P137_143_above_floor_if_field_tie_m": (h[key][band] - FLOOR - FIELD_TIE).round(6).tolist(),
        }
    require(height_error < 1e-6 and checks == 96 and len(unique) == 2297, (height_error, checks, len(unique)))
    return h, {"markers": checks, "max_height_error_m": height_error,
               "distinct_image_centers": len(unique), "lines": details,
               "model_floor_m": FLOOR, "field_tie_m": FIELD_TIE, "alternative_geoid_m": GEOID_TIE}


def overlap(geo, line, key):
    rows = np.array(geo[line]["targets_azimuth_range"])
    bank = "chord" if key.startswith("fixed") else line
    i = 0 if key.endswith("r66") else 20
    refs = np.array(geo[bank]["references_azimuth_range"])[i:i+20]
    report = {}
    for shape in ((128, 128), (24, 32)):
        def common(x):
            size = np.maximum(0, np.minimum(x[:, None] + shape, refs + shape) - np.maximum(x[:, None], refs))
            return size.prod(-1) / np.prod(shape)
        a, b = common(rows), common(refs)
        old, site = a[:149], a[120:149]
        report["%dx%d" % shape] = {
            "ref_target_pairs": np.count_nonzero(old), "of": old.size,
            "targets_with_overlap": np.sum(old.any(1)), "refs_with_overlap": np.sum(old.any(0)),
            "max_fraction": old.max(), "ref_ref_pairs": np.count_nonzero(np.tril(b, -1)),
            "of_ref_ref": 190, "opposite_ref_pairs": np.count_nonzero(b[10:, :10]),
            "of_opposite": 100, "targets_of_250": np.sum(a.any(1)),
            "targets_of_29_at_site": np.sum(site.any(1)), "max_fraction_at_site": site.max(),
            "max_fraction_all_250": a.max(), "same_center_pairs_250": np.sum(a == 1),
        }
    return report


def run_filter(m, k):
    # Union of all full length-k windows preserves each qualifying run including its ends.
    hits = windows(m > 0, k, axis=0).all(-1)
    keep = np.zeros_like(m, dtype=bool)
    for shift in range(k):
        keep[shift:shift+len(hits)] |= hits
    return np.where(keep, m, 0)


def strips(m):
    a = m[:, TICKS >= 20]
    masses = windows(a.sum(axis=1, dtype=np.float64), 29).sum(axis=1)
    best = np.flatnonzero(masses == masses.max())
    mask = np.abs(np.arange(len(masses)) - 120) >= 29
    s = masses[120]
    def peak(t, start):
        i, d = np.unravel_index(t.argmax(), t.shape)
        return [i + start, 1 + d / 20, float(t[i, d])] if t[i, d] else [None, None, 0.]
    p, d, v = peak(a, 0)
    return dict(profile=masses.tolist(), site_mass=s, maximum=masses.max(), winners=best.tolist(),
                pct95=np.flatnonzero(masses >= .95*masses.max()).tolist(),
                neighbor_pearson=np.corrcoef(masses[:-1], masses[1:])[0, 1],
                all_rivals=np.sum(masses >= s)-1, disjoint_rivals=np.sum(masses[mask] >= s),
                earlier=np.sum(masses[:120] >= s), later=np.sum(masses[121:] >= s),
                disjoint=mask.sum(), best_disjoint=masses[mask].max(),
                best_disjoint_start=np.flatnonzero(mask)[masses[mask].argmax()],
                peak_site=peak(a[120:149], 120), global_peak=[p, d, v],
                broad=s > masses[mask].max() and np.min(abs(best-120)) <= 14,
                exact=np.sum(masses >= s) == 1,
                local=p is not None and 139 <= p <= 147 and 9.4 <= d <= 11.9)


def grid_counts(m, boxes):
    # Only whole-template translations which fit all three levels are eligible.
    low, high = min(x[0] for x in boxes), max(x[1] for x in boxes)
    p = np.arange(-low, 250-high)
    q = np.arange(-5000, 5001, 50)
    q = q[((q == 0) | (abs(q) >= 300)) & (q + min(x[2] for x in boxes) >= 100)
          & (q + max(x[3] for x in boxes) <= 5000)]
    q = np.r_[0, q[q != 0]]
    xs, ys = [], []
    for first, last, z1, z2 in boxes:
        idx = np.flatnonzero((5*TICKS >= z1) & (5*TICKS <= z2))
        by_p = m[:, idx].sum(1, dtype=float)
        by_d = m[first:last+1].sum(0, dtype=float)
        size = (last-first+1)*len(idx)
        xs.append(windows(by_p, last-first+1)[first+p].sum(1)/size)
        ys.append(windows(by_d, len(idx))[idx[0]+q//5].sum(1)/size)
    return {"place": (p, np.array(xs)), "depth": (q / 100., np.array(ys))}


def diagnostics(x, v, side, name):
    # Remove overlap along P, or remove depth shifts touching any of the three B windows.
    other = x != 0
    clean = abs(x) >= 13
    if side == "depth":
        clean = other.copy()
        for k in name:
            lo, hi = BOXES["B"][int(k)-1][2:]
            for _, _, a, b in BOXES["B"]:
                clean &= ((hi + 100*x < a) | (lo + 100*x > b))
    s = v[~other].item()
    greater = v > s + EPS
    tied = abs(v - s) <= EPS
    win = (v >= v[other].max()-EPS) & other
    return [int(greater.sum()), int((tied & other).sum()), int(clean.sum()),
            int((clean & greater).sum()), int((clean & tied).sum()),
            x[win][0].item(), float(v[other].max())]


def score_shape(m, name):
    grids = grid_counts(m, BOXES[name])
    x, v = grids["place"]
    site = v[:, x == 0].ravel()
    medians = np.median(v, axis=1)
    result = dict(levels=site.tolist(), median=medians.tolist(), match=site.mean(), rivals={})
    diag = {}
    width = max(b[1] for b in BOXES[name]) - min(b[0] for b in BOXES[name]) + 1
    separated = {"n": int(np.sum(abs(x) >= width)), "by_level": {}}
    for side, (x, v) in grids.items():
        z = np.flatnonzero(x == 0).item()
        rival = result["rivals"][side] = {}
        # Post hoc check for an average driven by just one large component.
        gmean = np.sqrt(v[1]*v[2])
        both = (v[1:] >= v[1:, z:z+1]-EPS).all(0)
        pool = (abs(x) >= width) if side == "place" else (x != 0)
        best = int(np.argmax(gmean))
        separated[side] = {
            "n": len(x)-1, "match_both_levels": int(both.sum()-1),
            "match_both_in_pool": int(np.sum(both & pool)),
            "geometric_mean": gmean[z], "geometric_mean_at_least": int(np.sum(gmean >= gmean[z]-EPS)-1),
            "geometric_mean_in_pool_at_least": int(np.sum((gmean >= gmean[z]-EPS) & pool)),
            "first_best_geometric_shift": x[best] if gmean[best] > 0 else None}
        if side == "place":
            scores = v[1:].mean(0)
            winner = np.flatnonzero(pool)[np.argmax(scores[pool])]
            separated["best_disjoint_joint_P_shift"] = x[winner]
            separated["levels_2_3_at_this_shift"] = v[1:, winner].tolist()
        diag[side] = {}
        for k in KEYS:
            if k == "balanced":
                ranks = [len(x)-1 - np.searchsorted(np.sort(row), row-EPS) for row in v]
                s = -np.mean(ranks, axis=0)/(len(x)-1)
            else:
                s = np.mean([v[int(i)-1] for i in k], axis=0)
            rival[k] = int(np.sum(s >= s[z]-EPS) - 1)
            if k in ("2", "3", "23") and side == "place":
                kept = abs(x) >= width
                win = kept & (s >= s[kept].max()-EPS)
                separated["by_level"][k] = {
                    "at_least": int(np.sum(s[kept] >= s[z]-EPS)),
                    "strictly_higher": int(np.sum(s[kept] > s[z]+EPS)),
                    "first_best_shift": int(x[win][0]), "best_value": float(s[kept].max())}
            if k == "123":
                result[side] = dict(at_least=rival[k], others=len(x)-1, top=s.max(),
                                    offsets=x[s >= s.max()-EPS].tolist())
            if name == "B" and k in ("1", "2", "3", "23"):
                diag[side][k] = diagnostics(x, s, side, k)
    def passes(k):
        return all(20*result["rivals"][b][k] <= result[b]["others"] for b in grids)
    result["both"] = [k for k in ("2", "3", "23", "balanced") if passes(k)]
    result["strong"] = (site > medians).all() and passes("123")
    return result, diag, separated


def summary(records):
    counts = {}
    for line, group in records.items():
        counts[line] = dict(
            fixed_broad=sum(r["broad"] for r in group[:4]), fixed_local=sum(r["local"] for r in group[:4]),
            all_broad=sum(r["broad"] for r in group), all_local=sum(r["local"] for r in group),
            original_B=sum(r["shapes"]["B"]["strong"] for r in group),
            all_deeper=sum(r["all_deeper"] for r in group),
            passes={k: sum(k in r["shapes"]["B"]["both"] for r in group) for k in ("2", "3", "23", "balanced")},
            shallow=[r["shallow"] for r in group],
        )
    decisions = {}
    for line, rival in TESTS.items():
        margins = {other: (np.array(counts[line]["shallow"]) - counts[other]["shallow"]).tolist()
                   for other in (rival, "0", "5", "10")}
        wins = int(np.all(np.array(list(margins.values())) > EPS, axis=0).sum())
        decisions[line] = dict(margins=margins, beats_all=wins, preferred=wins == 8,
                               depth=wins == 8 and counts[line]["all_deeper"] == 8)
    second = decisions.pop("-10")
    return dict(order=TRIALS, counts=counts, center_broad=counts["0"]["fixed_broad"] == 4,
                center_local=counts["0"]["fixed_local"] == 4, decisions=decisions,
                depth=any(v["depth"] for v in decisions.values())), second


def support_intervals(m, start=131, end=144):
    ticks = TICKS[m[start:end].any(axis=0)]
    return [[group[0]/20, group[-1]/20]
            for group in np.split(ticks, np.flatnonzero(np.diff(ticks)>1)+1) if len(group)]


def stage(m):
    base, diag, _ = score_shape(m, "B")
    return {"B": base["levels"], "place": diag["place"], "depth": diag["depth"],
            "both": base["both"]}


def check_maps(root, out):
    errors = {"score": 0., "strip": 0.}
    digest, records, phases, intervals, shapes, fields, overlaps = {}, {}, {}, {}, {}, {}, {}
    for line in LABELS:
        records[line], phases[line], intervals[line], shapes[line], fields[line], overlaps[line] = [], {}, {}, [], [], {}
        for key in METHODS:
            method = key.replace("moved", "fixed") if line == "chord" else key
            path = root / ("view_" + line + "_" + method + "_nominal.npz")
            digest[path.name] = sha(path)
            expect = out["nominal"]["maps"][line][key]
            overlaps[line][key] = overlap(out["geometry"], line, key)
            compare(overlaps[line][key], expect["overlap"], errors, "overlap")
            with np.load(path, allow_pickle=False) as data:
                loose, narrow = data["open"], data["b0.3"]
                require(loose.shape == narrow.shape == (250, 999) and (loose >= narrow).all()
                        and (narrow >= 0).all() and np.isfinite(loose).all(), path.name)
                require(hashlib.sha256(narrow.tobytes()).hexdigest() == expect["open_map"], path.name)
                stages = phases[line][key] = {"open": stage(loose), "ratio": stage(narrow)}
                for run in (5, 10):
                    m = run_filter(narrow, run)
                    require(np.array_equal(m, data["b0.3_p"+str(run)]), (path.name, run))
                    fields[line].append(m)
                    record = strips(m)
                    sh = record["shapes"] = {}
                    nonoverlap = {}
                    for label in BOXES:
                        sh[label], diag, nonoverlap[label] = score_shape(m, label)
                        if label == "B":
                            stages[str(run)] = dict(B=sh[label]["levels"], both=sh[label]["both"], **diag)
                    record["shallow"] = sh["B"]["levels"][0]
                    record["all_deeper"] = all(v in sh["B"]["both"] for v in ("2", "3", "23"))
                    compare(record, expect["gates"][str(run)], errors, line+"."+key+"."+str(run))
                    records[line].append(record)
                    shapes[line].append({s: {"means": x["levels"], "strong": x["strong"],
                                              "both": x["both"], "rivals": x["rivals"],
                                              "diagnostic_disjoint_p": nonoverlap[s]} for s, x in sh.items()})
                    if run == 10:
                        intervals[line][key] = {"P131_143": support_intervals(m), "P137_143": support_intervals(m, 137)}
    protocol, secondary = summary(records)
    compare(protocol, out["nominal"]["outcome"], errors, "outcome")
    require(len(digest) == 30, len(digest))
    review = {}
    for line, group in records.items():
        review[line] = [{k: v for k, v in g.items() if k in
                         ("site_mass", "best_disjoint", "best_disjoint_start", "winners", "all_rivals",
                          "disjoint_rivals", "broad", "local", "global_peak", "neighbor_pearson")}
                        for g in group]
    return fields, dict(reproduced=protocol, secondary_minus10=secondary, map_sha256=digest,
                        compared={"max_absolute_error": errors, "nominal_records": 64,
                                  "distinct_filtered_inputs": 60, "source_maps": 30,
                                  "shape_evaluations": 192, "strip_sums": 64*222,
                                  "rival_counts": 64*3*2*len(KEYS), "overlap_records": 32},
                        strips=review, overlap=overlaps, shapes=shapes, stages=phases,
                        positive_depth_intervals_run10_m=intervals)


def local_losses(fields, strips_data):
    result = {}
    zmask = (TICKS >= 188) & (TICKS <= 238)
    for label, maps in fields.items():
        result[label] = []
        for m, r in zip(maps, strips_data[label]):
            section = m[139:148, zmask]
            i, j = np.unravel_index(section.argmax(), section.shape)
            best = float(section[i, j])
            peak = r["global_peak"][2]
            result[label].append({"best_in_local_P_depth_score": [139+i, TICKS[zmask][j]/20, best] if best else None,
                                  "local_over_global": best / peak if peak else None,
                                  "mass_minus_best_disjoint": r["site_mass"] - r["best_disjoint"]})
    return result


def translated(m, box, delta, extra):
    # Interpolate each of the original grid samples at the translated depth.
    # Mean of interpolated samples equals interpolation of adjacent whole-window means.
    i, j, lo, hi = box
    k = np.flatnonzero((5*TICKS >= lo) & (5*TICKS <= hi))
    start = k[0] + (delta[i:j+1, None] + extra[None, :]) * 20
    first = np.floor(start).astype(int)
    last = first + len(k)
    require(first.min() >= 0 and last.max() < len(TICKS), "box outside map")
    data = m[i:j+1]
    cs = np.pad(np.cumsum(data, axis=1, dtype=float), ((0, 0), (1, 0)))
    p = np.arange(len(data))[:, None]
    base = cs[p, last] - cs[p, first]
    diff = data[p, last].astype(float) - data[p, first]
    return (base + (start-first)*diff).mean(0)/len(k)


def margin_summary(scores):
    data = {}
    for line, rival in TESTS.items():
        margins = {c: scores[line] - scores[c] for c in (rival, "0", "5", "10")}
        worst = np.min(list(margins.values()), axis=0)
        data[line] = {"wins": int(np.sum(worst > EPS)), "wins_vs_0": int(np.sum(margins["0"] > EPS)),
                      "margin_vs_0": margins["0"].tolist(), "worst_margin": worst.tolist()}
    return data


def common_shift(fields, delta, box):
    # Knots include all changes of slope on all tested tracks. Between successive
    # knots each pairwise margin is linear. Any subset of strict wins is possible
    # only at a knot or inside an interval bounded by a margin crossing.
    a, b = box[:2]
    bounds = [-2., 2.]
    shifts = np.concatenate([d[a:b+1] for d in delta.values()])
    starts = np.arange(-42, 43)[None, :] / 20 - np.mod(shifts[:, None], .05)
    grid = np.unique(np.r_[bounds, 0., starts[(starts > -2.) & (starts < 2.)]])
    curves = {line: np.stack([translated(m, box, delta[line], grid) for m in maps])
              for line, maps in fields.items()}
    # Also allow separate biases by position, line and trial. Such choices may
    # be physically inconsistent. Their envelope gives a conservative bound.
    limits = {}
    for line, maps in fields.items():
        if line not in TESTS and line != "0":
            continue
        lo, hi = [], []
        for m in maps:
            lower, upper = [], []
            for pos in range(a, b+1):
                start = np.arange(-42, 43)/20 - (delta[line][pos] % .05)
                u = np.r_[bounds, start[(start > -2.) & (start < 2.)]]
                v = translated(m, (pos, pos, *box[2:]), delta[line], u)
                lower.append(v.min())
                upper.append(v.max())
            lo.append(np.mean(lower))
            hi.append(np.mean(upper))
        limits[line] = (np.array(lo), np.array(hi))
    results = {}
    for line, rival in TESTS.items():
        margins = np.array([curves[line] - curves[o] for o in (rival, "0", "5", "10")])
        left, right = margins[:, :, :-1], margins[:, :, 1:]
        i, j, k = np.nonzero((left > EPS) != (right > EPS))
        v, w = left[i, j, k], right[i, j, k]
        roots = grid[k] + (grid[k+1]-grid[k])*(EPS-v)/(w-v)
        cuts = np.unique(np.r_[grid, roots])
        mid = (cuts[:-1] + cuts[1:]) / 2
        samples = np.r_[grid, mid]
        observed = np.array([[np.interp(samples, grid, row) for row in block] for block in margins])
        worst = observed.min(0)
        passes = np.sum(worst > EPS, axis=0)
        # To avoid reporting isolated numerical artifacts at a crossing, show
        # an interior example with the largest winning margin for the best count.
        n = int(passes.max())
        example = None
        if n:
            margins_at_n = np.sort(worst, axis=0)[-n]
            idx = np.argmax(margins_at_n)
            example = dict(shift_m=samples[idx], nth_margin=margins_at_n[idx])
        results[line] = dict(max_wins_one_common_shift=n, example_only=example,
                             max_wins_vs_0_one_common_shift=int(np.sum(observed[1] > EPS, axis=0).max()),
                             ever_wins_by_trial=np.any(worst > EPS, axis=1).tolist(),
                             crossings=len(roots),
                             upper_margins_vs_0_independent_per_P=(limits[line][1]-limits["0"][0]).tolist(),
                             upper_margins_vs_0_independent_per_line=(
                                 curves[line].max(1)-curves["0"].min(1)).tolist())
    return {"extra_depth_range_m": bounds, "knots": len(grid), "lines": results}


def datum_checks(fields, h):
    sources = {
        "B_unchanged": ("B", None),
        "B_chord_by_P": ("B", h["chord"]),
        "B_center_by_P": ("B", h["0"]),
        "B_chord_at_P140": ("B", h["chord"][140]),
        "B_center_at_P140": ("B", h["0"][140]),
        "C_floor_field": ("C", FLOOR + FIELD_TIE),
        "C_floor_EGM96": ("C", FLOOR + GEOID_TIE),
        "A_chord_by_P": ("A", h["chord"]),
        "section_local": ("section", None),
        "section_road_at_P140": ("section", h["-10"][140]),
        "section_road_by_P": ("section", h["-10"]),
    }
    out = {}
    for name, (shape, ref) in sources.items():
        d = {l: np.zeros(250) if ref is None else h[l] - ref for l in LABELS}
        boxes = SECTION if shape == "section" else BOXES[shape]
        scores = {}
        for line, maps in fields.items():
            scores[line] = np.array([[translated(m, box, d[line], np.array([0.]))[0] for box in boxes]
                                     for m in maps])
        trial = margin_summary({l: v[:, 0] for l, v in scores.items()})
        out[name] = {"means_by_line_trial_level": {l: v.tolist() for l, v in scores.items()},
                     "shallow": trial,
                     "extra_common_shift_diagnostic": common_shift(fields, d, boxes[0])}
    return out


def possible_pairs(fields, h):
    # Grant each P, level and setting its own arbitrary depth error up to 2 m.
    # A positive value anywhere in this superset is necessary, not sufficient.
    results = {}
    for line in LABELS:
        by_shape = results[line] = {}
        for name, ref in [("B", h["chord"]), ("C", FLOOR+FIELD_TIE)]:
            d = h[line] - ref
            settings = {}
            for tol in (0, 4):
                maxima = []
                for m in fields[line]:
                    levels = []
                    for i, j, lo, hi in BOXES[name]:
                        p = np.arange(i-tol, j+tol+1)
                        offsets = d[p, None]*20
                        lower = np.floor(lo/5 + offsets - 40)
                        upper = np.ceil(hi/5 + offsets + 40)
                        mask = (TICKS >= lower) & (TICKS <= upper)
                        levels.append(float(m[p][mask].max()))
                    maxima.append(levels)
                settings[str(tol)] = maxima
            by_shape[name] = settings
    return results


def staggered_check(datum):
    # Vertex means of the embedded data-geometry meshes. Only relative north
    # offsets are needed. The supplied grid is provisional.
    means = np.array([[1.8144684241, 20.4785873915], [1.9644684241, 26.2785873915],
                      [2.2144684241, 32.5107073915], [-0.5283815759, 31.9810973915]])
    # Convert the written endpoint coordinates to an EN direction at GCF5.
    phi = np.deg2rad(29.97589267)
    e2 = 1 - (1 - 1/298.257223563)**2
    a = 6378137.
    n = a / np.sqrt(1 - e2*np.sin(phi)**2)
    r = n*(1-e2)/(1-e2*np.sin(phi)**2)
    east = n*np.cos(phi)*np.deg2rad(31.13527728-31.13380073)
    north = r*np.deg2rad(29.9755428-29.97589267)
    across = np.array([-north, east])/np.hypot(east, north)
    displacements = (means[1:] - means[:1]) @ across
    results = {}
    for label in TESTS:
        targets = float(label) + displacements
        nearest = [min(LABELS[1:], key=lambda l: abs(float(l)-y)) for y in targets]
        summary = {}
        for case in ("C_floor_field", "C_floor_EGM96", "B_chord_by_P", "section_road_at_P140"):
            source = datum[case]["means_by_line_trial_level"]
            scores = np.stack([np.array(source[l])[:, j] for j, l in enumerate(nearest)], axis=1)
            summary[case] = {"positive_count_by_level": (scores > 0).sum(0).tolist(),
                             "all_positive_trials": np.flatnonzero((scores > 0).all(1)).tolist(),
                             "means": scores.tolist()}
        results[label] = {"target_north_m": targets.tolist(), "closest_existing_lines": nearest,
                          "results": summary}
    return {"vertex_mean_EN_m_shaftA_chambersABI": means.tolist(),
            "offsets_from_shaft_m": displacements.tolist(), "anchored_at": results,
            "scope": "Nearest line at each chamber center. No interpolation across lines or claim of a surveyed footprint."}


def to_basic(v):
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps_directory", type=Path)
    parser.add_argument("terrain_lines", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evidence.json"))
    args = parser.parse_args()
    result_path = args.maps_directory / "result.json"
    out = json.loads(result_path.read_text())
    terrain = json.loads(args.terrain_lines.read_text())
    require(out["terrain_sha"] == sha(args.terrain_lines) == PROFILE_SHA, "terrain hash")
    require(out["plan"] == SOURCES["protocol"], "protocol")
    h, geom = survey(out, terrain)
    fields, checks = check_maps(args.maps_directory, out)
    datum = datum_checks(fields, h)
    for label in LABELS:
        originals = checks["reproduced"]["counts"][label]["shallow"]
        comparison = np.array(datum["B_unchanged"]["means_by_line_trial_level"][label])[:, 0]
        require(abs(comparison-originals).max() < EPS, "unshifted control")
    evidence = dict(
        as_of_utc="2026-12-14", sources=SOURCES, scene=out["scene"],
        result_json_sha256=sha(result_path), terrain_lines_sha256=PROFILE_SHA,
        terrain_source_sha256={k: terrain[k] for k in ("profile_sha256", "geoid_sha256")},
        settings_order=TRIALS, boxes_P_first_last_depth_cm=BOXES, eps=EPS, geometry=geom,
        protocol_check=checks, diagnostic_only={
            "local": local_losses(fields, checks["strips"]),
            "section_boxes_P_first_last_depth_cm": SECTION,
            "datum": datum,
            "staggered_approximation": staggered_check(datum),
            "maxima_allowing_2m_each_P_and_P_padding_0_or_4": possible_pairs(fields, h)},
        readme={
            "dependence": "One acquisition. Chord moved repeats fixed. Counts are descriptive and do not estimate probability.",
            "stages": "B levels. Open, ratio above 0.3, runs of 5 or 10. Only the last two are protocol settings.",
            "diagnostic_disjoint_p": "Pool excludes interfering P windows for each shape. On depth the pool is the full protocol set. Both levels means one rival is at least as high on each level simultaneously.",
            "stage_rank_columns": ["strictly_higher", "tied", "disjoint_total", "disjoint_strictly_higher",
                                   "disjoint_tied", "first_best_rival_shift", "best_rival_mean"],
            "disjoint": "Exploratory. Exclude shifts under 13 P, or vertical rivals touching any original B depth interval.",
            "datum": "Add local ellipsoid height minus reference to each depth before interpolation. One common extra depth shift is explored separately.",
            "maxima": "Necessary support only. Upper bound per trial per level. Includes adjacent grid nodes for fractional-depth interpolation.",
            "scope": "Map arithmetic and height consistency. No source-image processing or independent physical depth calibration."})
    text = json.dumps(evidence, default=to_basic, allow_nan=False, indent=1) + "\n"
    args.output.write_text(text, encoding="utf-8")
    print(json.dumps(checks["compared"], default=to_basic))


if __name__ == "__main__":
    main()
