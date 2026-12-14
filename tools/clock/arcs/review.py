"""Orbit-only numerical review of https://github.com/kravtsovd/giza-radar-check/issues/33."""

import argparse
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


WORK = Path.cwd()
SESSIONS = {"20240916": "sep", "20241004": "oct"}
BLOCKS = (100000, 216384)
N_PULSES = 16384
C = 299792458.0
A = 6378137.0
E2 = 1 - (1 - 1 / 298.257223563) ** 2
SIDE, HEIGHT = 215.3, 136.4
LAT, LON = np.deg2rad([29.976128, 31.130589])
PHASE_LENGTH_TOP, PHASE_LENGTH_LOWER = 0.036858797794585174, 0.08074816571554078
EXAMPLE_NORTH = 82.05416552081186
EXAMPLE_SHALLOW = 10.576119627853032
DEEP = 648.0


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def ellipsoid_vector(lat, lon):
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def read_state(folder, start):
    xml = ElementTree.parse(folder / "source.xml")
    for item in xml.iter():
        item.tag = item.tag.rsplit("}", 1)[-1]
    data = xml.find("Data")
    channel = data.find("Channel")
    stride = int(data.findtext("NumBytesPVP"))
    count = int(channel.findtext("NumVectors"))
    sample_count = int(channel.findtext("NumSamples"))
    assert (folder / "pvp.bin").stat().st_size == stride * count
    section = np.memmap(
        folder / "pvp.bin", dtype=">f8", mode="r", offset=start * stride,
        shape=(N_PULSES, stride // 8),
    )
    vals = {}
    for name in ("TxTime", "TxPos", "RcvPos", "TxVel", "SRPPos", "SC0", "SCSS"):
        field = xml.find("PVP/" + name)
        left = int(field.findtext("Offset"))
        width = int(field.findtext("Size"))
        vals[name] = np.array(section[:, left:left + width], dtype=float).squeeze()
    assert not np.ptp(vals["SC0"]) and not np.ptp(vals["SCSS"])
    vals["bandwidth"] = sample_count * vals["SCSS"][0]
    vals["frequency"] = vals["SC0"][0] + 0.5 * vals["bandwidth"]
    vals["phase_sign"] = -int(xml.findtext("Global/SGN"))
    return vals


def setup(data):
    srp = data["SRPPos"].mean(axis=0)
    up = unit(srp / np.array([1.0, 1.0, 1.0 - E2]))
    tx, rx = data["TxPos"] - srp, data["RcvPos"] - srp
    mid = N_PULSES // 2
    line = -unit(tx[mid])
    axes_az = unit(np.cross(up, line))
    axes_az *= np.sign(axes_az @ data["TxVel"][mid])
    opening = np.arctan2(np.linalg.norm(np.cross(tx[0], tx[-1])), tx[0] @ tx[-1])
    az_resolution = C / data["frequency"] / (2 * opening)
    inc = np.arccos(-line @ up)
    pix_rg = C / (2 * data["bandwidth"] * np.sin(inc))
    pix_az = az_resolution / 4
    length = (SIDE + 40) * np.sqrt(2)
    n_az = int((length + 40) / pix_az) | 1
    n_rg = int((length + 60 + 1.3 * HEIGHT) / pix_rg) | 1
    assert min(n_az, n_rg) >= 8 and n_az * n_rg <= 4_000_000
    lon, lat = np.arctan2(srp[1], srp[0]), np.arcsin(up[2])
    radius = np.hypot(srp[0], srp[1])
    for _ in range(8):
        R = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        lat = np.arctan2(srp[2] + E2 * R * np.sin(lat), radius)
    altitude = radius / np.cos(lat) - A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.cross(ellipsoid_vector(lat, lon), east)
    rad = A / np.sqrt(1 - E2 * np.sin(LAT) ** 2)
    center = ellipsoid_vector(LAT, LON) * [rad + altitude, rad + altitude, rad * (1 - E2) + altitude] - srp
    axis = np.linspace(-SIDE / 2, SIDE / 2, int(round(SIDE / az_resolution)) + 1)
    return dict(tx=tx, rx=rx, vel=data["TxVel"], t=data["TxTime"], az=axes_az, up=up, center=center,
                east=east, north=north, axis=axis, az_px=pix_az, n_az=n_az,
                az_resolution=az_resolution, coefficient=data["phase_sign"] * data["frequency"] / C)


def positions(g, e, n):
    e, n = np.asarray(e), np.asarray(n)
    z = HEIGHT * (1 - np.maximum(np.abs(e), np.abs(n)) / (SIDE / 2))
    point = g["center"] + e[..., None] * g["east"] + n[..., None] * g["north"] + z[..., None] * g["up"]
    return point, z


def doppler(g, p, rows):
    transmit = unit(g["tx"][rows] - p)
    receive = unit(g["rx"][rows] - p)
    return g["coefficient"] * np.einsum("...j,j->...", transmit + receive, g["az"])


def bank(g):
    e, n = np.meshgrid(g["axis"], g["axis"])
    points, _ = positions(g, e.ravel(), n.ravel())
    ends = doppler(g, points[:, None, :], [0, N_PULSES - 1])
    bin_size = 1 / (g["az_px"] * g["n_az"])
    first_bin = int(np.ceil(np.max(np.min(ends, axis=1)) / bin_size))
    last_bin = int(np.floor(np.min(np.max(ends, axis=1)) / bin_size))
    support = last_bin - first_bin + 1
    width = int(round(1241 * support / 3655)) | 1
    sep = max(2, 2 * int(round(31 * support / 3655)))
    step = max(1, int(round(8 * support / 3655)))
    K = (support - width - sep) // step + 1
    unused = support - ((K - 1) * step + sep + width)
    central_bins = first_bin + (width - 1 + sep) // 2 + unused // 2 + step * np.arange(K)
    return central_bins * bin_size, round(K * 175 / 295), dict(
        K=K, W=round(K * 175 / 295), support=support, mask=width, sep=sep, step=step,
        first_bin=first_bin, last_bin=last_bin, bin_size_cycles_m=bin_size,
    )


def rates(g, point, looks, stride=8):
    rows = np.r_[np.arange(0, N_PULSES - 1, stride), N_PULSES - 1]
    ky = doppler(g, point, rows)
    if ky[1] < ky[0]:
        ky, rows = ky[::-1], rows[::-1]
    assert np.all(np.diff(ky) > 0)
    wanted = np.r_[0.0, looks]
    assert ky[0] <= min(wanted) and max(wanted) <= ky[-1]
    pulse = np.interp(wanted, ky, rows)
    clock = np.interp(pulse[1:], np.arange(N_PULSES), g["t"])
    mid_pos = 0.5 * (g["tx"] + g["rx"])
    xyz = np.column_stack([np.interp(pulse, np.arange(N_PULSES), x) for x in mid_pos.T])
    v = np.array([np.interp(pulse[0], np.arange(N_PULSES), v) for v in g["vel"].T])
    ref = unit(point - xyz[0])
    v_cross = unit(v - (v @ ref) * ref)
    base = (xyz[1:] - xyz[0]) @ v_cross
    radial = xyz[1:] - point
    perpendicular_range = np.linalg.norm(np.cross(radial, g["up"]), axis=1)
    deriv = np.diff(base) / np.diff(clock)
    rate = 4 * np.pi * np.r_[deriv[0], deriv] / perpendicular_range
    return clock * rate, clock, rate


def phase_integral(z):
    return np.clip(z, 0, 2.4) / PHASE_LENGTH_TOP + np.maximum(z - 2.4, 0) / PHASE_LENGTH_LOWER


def invert_integral(i):
    return (min(i, 2.4 / PHASE_LENGTH_TOP) * PHASE_LENGTH_TOP
            + max(i - 2.4 / PHASE_LENGTH_TOP, 0) * PHASE_LENGTH_LOWER)


def affine_fold(G, main):
    k = np.arange(len(G), dtype=float) - (len(G) - 1) / 2
    period = 2 * np.pi / abs(k @ G / (k @ k))
    index = round(phase_integral(main) / period)
    return invert_integral(abs(phase_integral(main) - index * period)), period, index


def north_intersection():
    geometry = {}
    for key, month in SESSIONS.items():
        g = setup(read_state(WORK / "pulse_work" / ("capella-cphd-" + month), BLOCKS[0]))
        look, W, _ = bank(g)
        geometry[key] = (g, look, W)

    def depths(n):
        out = {}
        for key, (g, look, _) in geometry.items():
            p, h = positions(g, 0.0, n)
            G = rates(g, p, look)[0]
            out[key] = affine_fold(G, h + DEEP)[0] - h
        return out

    def difference(n):
        a, b = depths(n).values()
        return a - b

    lo, hi = 70.0, 100.0
    sign = np.sign(difference(lo))
    assert sign * difference(hi) < 0
    for _ in range(36):
        mid = (lo + hi) / 2
        if sign * difference(mid) > 0:
            lo = mid
        else:
            hi = mid
    n = (lo + hi) / 2
    return dict(north_m=n, east_m=0.0, bracket_m=[70.0, 100.0], below_base_m=depths(n))


def basis(G, depth):
    phase = phase_integral(depth) * G
    return np.column_stack((np.cos(phase), np.sin(phase)))


def fit_overlap(G, main, alt, W):
    Y, X = basis(G, main), basis(G, alt)
    ix = np.arange(len(G) - W + 1)[:, None] + np.arange(W)
    x, y = X[ix], Y[ix]
    qx, rx = np.linalg.qr(x)
    qy = np.linalg.qr(y)[0]
    full_overlap = np.linalg.svd(np.linalg.qr(X)[0].T @ np.linalg.qr(Y)[0], compute_uv=False) ** 2
    proj = qx.swapaxes(-2, -1) @ y
    singular = np.linalg.svd(qx.swapaxes(-2, -1) @ qy, compute_uv=False)
    residual = np.sum((y - qx @ proj) ** 2, axis=(1, 2))
    sst = np.sum((y - y.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2))
    adj_factor = (2 * W - 1) / (2 * W - 5)
    scores = 1 - adj_factor * residual / sst
    coef = np.linalg.solve(rx, proj)
    s = np.linalg.svd(coef, compute_uv=False)
    ratio = s[:, 1] / s[:, 0]
    handed = np.sign(np.linalg.det(coef)).astype(int)
    # An opposite-determinant optimum hits rank one
    # under a non-negative determinant constraint. Singular value gives the extra residual.
    projected_s = np.linalg.svd(proj, compute_uv=False)
    constrained_bound = 1 - adj_factor * (residual + (handed < 0) * projected_s[:, 1] ** 2) / sst
    valid = ratio > 0.1
    result = dict(windows=len(x), overlap2_full=sorted(full_overlap.tolist()),
                  overlap2_windows=[float(np.min(singular) ** 2), float(np.max(singular) ** 2)],
                  any_deep_span_input_adjusted_r2_upper=float(1 - adj_factor * (1 - np.max(singular) ** 2)),
                  adjust_r2_any=[float(np.min(scores)), float(np.max(scores))],
                  axis_ratio=[float(ratio.min()), float(ratio.max())],
                  all_windows_pass_ellipse_gate=bool(np.all(valid)),
                  handedness_counts={str(i): int(np.sum(handed == i)) for i in (-1, 0, 1)},
                  fixed_positive_handed_exact_or_upper_bound=float(constrained_bound.max()),
                  filtered_best_adjusted_r2=float(scores[valid].max()) if valid.any() else None)
    return result


def circle_depth_scan(G, main, candidates, W):
    yphase = phase_integral(main) * G
    y = np.exp(1j * yphase)
    prefix_y = np.r_[0, np.cumsum(y)]
    ypower = W - np.abs(prefix_y[W:] - prefix_y[:-W]) ** 2 / W
    xphase = phase_integral(candidates)[:, None] * G
    score = {}
    for same in (True, False):
        corr = np.exp(1j * (yphase - (xphase if same else -xphase)))
        prefix = np.pad(np.cumsum(corr, axis=1), ((0, 0), (1, 0)))
        explained = np.abs(prefix[:, W:] - prefix[:, :-W]) ** 2 / W
        sse = np.maximum(W - explained, 0)
        score[same] = (1 - (2 * W - 1) / (2 * W - 5) * sse / ypower).max(axis=1)
    return score


def ellipse_depth_scan(G, main, candidates, W):
    """Match the port's window score, ellipse ratio threshold, and singular gate."""
    y = basis(G, main)
    adj_factor = (2 * W - 1) / (2 * W - 5)

    def sum_windows(series):
        prefix = np.cumsum(np.pad(series, [(0, 0)] * (series.ndim - 1) + [(1, 0)]), axis=-1)
        return prefix[..., W:] - prefix[..., :-W]

    yy = sum_windows(np.sum(y * y, axis=1))
    sums = sum_windows(y.T)
    sst = yy - np.sum(sums * sums, axis=0) / W
    yc, ys = y.T
    ccy, csy, ssy = sum_windows(yc * yc), sum_windows(yc * ys), sum_windows(ys * ys)
    orth_y = np.sqrt(ssy - csy * csy / ccy)
    output = []
    upper_bounds = []
    for depths in np.array_split(candidates, max(1, int(np.ceil(len(candidates) / 256)))):
        theta = phase_integral(depths)[:, None] * G
        c, s = np.cos(theta), np.sin(theta)
        cc, ss, cs = sum_windows(c * c), sum_windows(s * s), sum_windows(c * s)
        det = cc * ss - cs * cs
        rank_ok = det > 1e-10 * (cc + ss) ** 2
        safe_det = np.where(rank_ok, det, 1.0)
        Yc = sum_windows(c[:, None, :] * y.T[None, ...])
        Ys = sum_windows(s[:, None, :] * y.T[None, ...])
        qc_cross = Yc / np.sqrt(cc[:, None, :])
        qs_cross = (Ys - (cs / cc)[:, None, :] * Yc) / np.sqrt((safe_det / cc)[:, None, :])
        XTY = np.stack((qc_cross, qs_cross), axis=1)
        a = XTY[:, :, 0, :] / np.sqrt(ccy)
        b = (XTY[:, :, 1, :] - XTY[:, :, 0, :] * csy / ccy) / orth_y
        tr = np.sum(a * a + b * b, axis=1)
        cross_det = a[:, 0, :] * b[:, 1, :] - b[:, 0, :] * a[:, 1, :]
        max_overlap = np.minimum(1, 0.5 * (tr + np.sqrt(np.maximum(tr * tr - 4 * cross_det * cross_det, 0))))
        upper = 1 - adj_factor * (1 - max_overlap)
        upper_bounds.append(np.max(np.where(rank_ok, upper, -np.inf), axis=1))
        bc = (ss[:, None, :] * Yc - cs[:, None, :] * Ys) / safe_det[:, None, :]
        bs = (cc[:, None, :] * Ys - cs[:, None, :] * Yc) / safe_det[:, None, :]
        residual = np.maximum(yy - np.sum(bc * Yc + bs * Ys, axis=1), 0)
        singular = np.linalg.svd(np.stack((bc, bs), axis=-1).swapaxes(1, 2), compute_uv=False)
        ratio = singular[..., 1] / np.maximum(singular[..., 0], np.finfo(float).tiny)
        ok = rank_ok & (ratio > 0.1)
        score = 1 - adj_factor * residual / sst
        output.append(np.max(np.where(ok, score, -np.inf), axis=1))
    return np.concatenate(output), np.concatenate(upper_bounds)


def repeat_parent(readback, key, point):
    if point == "fixed":
        r = readback["concurrent"][0]["projections"][key]
        return {"overlap2_full": [r["min_full"], r["max_full"]],
                "overlap2_windows": [r["min_window"], r["max_window"]],
                "adjust_r2_any": [r["circular_min_adjusted"], r["circular_max_adjusted"]]}
    r = readback["north_nine_columns"][key]["scores"][0]
    return {"worst_best_adjusted_r2": r["worst_best_score"], "min_window_overlap2": r["min_window"]}


def support_filter(scores, P=8):
    positive = np.isfinite(scores) & (scores > 0)
    kept = np.zeros_like(positive)
    for start in np.where(np.convolve(positive, np.ones(P, dtype=int), mode="valid") == P)[0]:
        kept[start:start + P] = True
    return kept


def grid_row(g, looks, W, width, round_deep=False):
    row = int(np.argmin(abs(g["axis"] - EXAMPLE_NORTH)))
    mid = len(g["axis"]) // 2
    columns = mid + np.arange(-width, width + 1)
    pts, heights = positions(g, g["axis"][columns], g["axis"][row])
    alt = 0.1 + 0.5 * round((heights[width] + EXAMPLE_SHALLOW - 0.1) / 0.5)
    assert not np.ptp(heights)
    primary = heights[width] + DEEP
    if round_deep:
        primary = 0.1 + 0.5 * round((primary - 0.1) / 0.5)
    values = [fit_overlap(rates(g, p, looks)[0], primary, alt, W) for p in pts]
    scores = [s["filtered_best_adjusted_r2"] for s in values]
    keep = support_filter(np.array([float("nan") if s is None else s for s in scores]))
    return dict(row=row, columns=columns.tolist(), east_m=g["axis"][columns].tolist(),
                north_m=float(g["axis"][row]), surface_height_m=float(heights[width]),
                deep_from_surface_m=float(primary), deep_below_base_m=float(primary - heights[width]),
                shallow_from_surface_m=alt, shallow_below_base_m=float(alt - heights[width]),
                worst_best_adjusted_r2=min(s for s in scores if s is not None),
                min_window_overlap2=min(v["overlap2_windows"][0] for v in values),
                min_axis_ratio=min(v["axis_ratio"][0] for v in values),
                column_scores=scores, P8_keep=keep.tolist(), center_kept=bool(keep[width]))


def trial(day, start, readback):
    folder = WORK / "pulse_work" / ("capella-cphd-" + SESSIONS[day])
    data = read_state(folder, start)
    g = setup(data)
    look, W, bank_info = bank(g)
    p, h = positions(g, 0.0, EXAMPLE_NORTH)
    G, ts, slope = rates(g, p, look)
    fitted_alias, period, fold_index = affine_fold(G, h + DEEP)
    fixed = fit_overlap(G, h + DEEP, h + EXAMPLE_SHALLOW, W)
    rows = {str(width * 2 + 1): grid_row(g, look, W, width) for width in (4, 7)}
    both_rounded = grid_row(g, look, W, 7, round_deep=True)
    limit_positions = np.linspace(0, len(g["axis"]) - 1, 5).round().astype(int)
    stencil = g["axis"][limit_positions]
    est = max(abs(np.diff(rates(g, positions(g, e, n)[0], look)[0])).max() for e in stencil for n in stencil)
    exact_G = rates(g, p, look, 1)[0]
    position_hash = hashlib.sha256()
    for name in ("TxTime", "TxPos", "RcvPos", "TxVel", "SRPPos", "SC0", "SCSS"):
        position_hash.update(data[name].astype("<f8", copy=False).tobytes())
    entry = dict(date=day, start=start, bank=bank_info, surface_height_m=float(h),
                 orbit_source=folder.relative_to(WORK).as_posix(), grid_n=len(g["axis"]), az_px_count=g["n_az"],
                 selected_metadata_sha256=position_hash.hexdigest(),
                 xml_sha256=hashlib.sha256((folder / "source.xml").read_bytes()).hexdigest(),
                 true_local_depth_m=float(DEEP + h), alternative_local_depth_m=float(EXAMPLE_SHALLOW + h),
                 tx_clock_block_s=g["t"][[0, -1]].tolist(), local_look_clock_s=ts[[0, -1]].tolist(),
                 spacing_max_25point_limit_m=invert_integral(np.pi / est),
                 local_az_look_limit_m=invert_integral(np.pi / abs(np.diff(G)).max()),
                 fixed=fixed, grid_rows=rows, grid_row_15_with_both_depths_rounded=both_rounded,
                 closest_affine_fold_below_base_m=float(fitted_alias - h),
                 affine_fold_rounded_index=int(fold_index),
                 affine_period_lower_layer_m=period * PHASE_LENGTH_LOWER,
                 exact_pulse_sampling_stride_1=fit_overlap(exact_G, h + DEEP, h + EXAMPLE_SHALLOW, W),
                 time_origin_sensitivity={str(origin): fit_overlap(G - origin * slope, h + DEEP, h + EXAMPLE_SHALLOW, W)
                                          for origin in (float(g["t"][0]), float(ts.mean()))})
    if start == BLOCKS[0] and readback:
        entry["reported_comparison"] = {
            "fixed": repeat_parent(readback, day, "fixed"),
            "9_columns": repeat_parent(readback, day, "grid"),
        }
    return entry, (G, h, W)


def joint_maximin(xs, scans, groups):
    reported = {}
    for label, members in groups.items():
        scores = np.stack([scans[k] for k in members])
        worst = scores.min(axis=0)
        i = int(np.argmax(worst))
        reported[label] = dict(depth_m=float(xs[i]), worst_adjusted_r2=float(worst[i]),
                               finite_candidates=int(np.isfinite(worst).sum()),
                               all_positive_at_candidates=int(np.sum(worst > 0)),
                               passes={k: float(scans[k][i]) for k in members})
    return reported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    args = parser.parse_args()
    comparison = json.loads((WORK / "pulse_work" / "independent_geometry.json").read_text())
    summary = {}
    scan_grid = np.arange(801) * 0.05
    cir_scans, ell_scans, full_grid_scans = {}, {}, {}
    bound_shallow, bound_full_grid = {}, {}
    local_grid = 0.1 + np.arange(632) * 0.5
    for day in SESSIONS:
        for start in BLOCKS:
            key = f"{day}_{start}"
            summary[key], (G, h, W) = trial(day, start, comparison)
            both = circle_depth_scan(G, h + DEEP, h + scan_grid, W)
            cir_scans[key] = np.maximum(both[True], both[False])
            ell_scans[key], bound_shallow[key] = ellipse_depth_scan(G, h + DEEP, h + scan_grid, W)
            full_grid_scans[key], bound_full_grid[key] = ellipse_depth_scan(G, h + DEEP, local_grid, W)
            fixed_ell, fixed_bound = ellipse_depth_scan(G, h + DEEP, np.array([h + EXAMPLE_SHALLOW]), W)
            assert np.isclose(fixed_ell[0], summary[key]["fixed"]["filtered_best_adjusted_r2"], atol=1e-11)
            assert np.isclose(fixed_bound[0], summary[key]["fixed"]["any_deep_span_input_adjusted_r2_upper"], atol=1e-11)
            at_fix = circle_depth_scan(G, h + DEEP, np.array([h + EXAMPLE_SHALLOW]), W)
            summary[key]["strict_circle_adjusted_r2"] = {"forward": float(at_fix[True][0]), "reverse": float(at_fix[False][0])}
            for kind, scans in (("circle", cir_scans), ("ellipse", ell_scans)):
                j = int(np.argmax(scans[key]))
                summary[key][f"best_{kind}_within_0_to_40_m_below_base"] = dict(depth=float(scan_grid[j]), score=float(scans[key][j]))
    assert max(local_grid) <= min(min(d["surface_height_m"] + 300, d["spacing_max_25point_limit_m"]) for d in summary.values())
    groups = {
        "first_blocks": [k for k in summary if k.endswith(str(BLOCKS[0]))],
        "disjoint_blocks": [k for k in summary if k.endswith(str(BLOCKS[1]))],
        "all_four_blocks": list(summary),
    }
    out = dict(source=__doc__, effective_date="2026-12-13",
               pinned_port="https://github.com/gabriele-marc69/Piramidi/blob/4167c9c5a557470424ee003d0634979fcd8daec8/capella/cappela_mio.py",
               port_sections={"orbit":[2749,2797], "fit":[2649,2699], "P8":[2572,2579], "depth_limit":[2547,2558]},
               benchmark="pulse_work/independent_geometry.json", scope="No echo samples. Synthetic circular displacement at 648 m and fit to a trial depth in the port geometry.",
               notes=[
                   "The row shape and all limits follow the port's modeled pyramid surface and default file clock.",
                   "The public counterexample adjusts 648 m and the shallow trial by local pyramid height. The depth search in the port normally excludes 648 m below the base.",
                   "Doppler extrema use first and last pulses for the bank, with strict monotonicity checked at all evaluated points. The 25-point angular ambiguity limit is a spacing criterion, not a physical limit.",
                   "The rectangle masks, registration and flank subtraction were not run. The input fit is supplied directly after those hypothetical steps.",
                   "Any deep-span input bound uses centred SST <= squared input norm and the largest squared canonical correlation. Applies within each tested window, without requiring an ellipse ratio. Positive bound is permission, not a demonstrated fit.",
                   "The oriented ellipse bound imposes a nonnegative coefficient determinant in the chosen basis. Its rank-one boundary ignores b/a > 0.1. The actual port does not impose handedness.",
                   "P8 is tested at one sampled depth from the local surface. A retained 15-column run at that depth is sufficient to retain the centre under the whole-row rule.",
                   "Scans of trial alternatives are discrete, pointwise, and limited to the listed depth bands. They cannot exclude a different shallow model, other positions or a mixture with noise."
               ],
               independently_recovered_north_intersection=north_intersection(),
               fixed_input=dict(east_m=0.0, north_m=EXAMPLE_NORTH, true_below_base_m=DEEP, alternative_below_base_m=EXAMPLE_SHALLOW),
               common_shallow_circle_scan=dict(scan_below_base_m=[0, 40, 0.05], groups=joint_maximin(scan_grid, cir_scans, groups)),
               common_shallow_ellipse_scan=dict(scan_below_base_m=[0, 40, 0.05], groups=joint_maximin(scan_grid, ell_scans, groups)),
               common_shallow_any_deep_span_input_bound=dict(
                   scan_below_base_m=[0, 40, 0.05], groups=joint_maximin(scan_grid, bound_shallow, groups)),
               common_deeper_ellipse_scan=dict(scan_from_surface_m=[float(local_grid[0]), float(local_grid[-1]), 0.5],
                                               pointwise_only=True, groups=joint_maximin(local_grid, full_grid_scans, groups)),
               common_deeper_any_deep_span_input_bound=dict(
                   scan_from_surface_m=[float(local_grid[0]), float(local_grid[-1]), 0.5],
                   pointwise_only=True, groups=joint_maximin(local_grid, bound_full_grid, groups)),
               blocks=summary)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
