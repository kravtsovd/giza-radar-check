#!/usr/bin/env python3
"""Recover published Khufu SAR line overlays; no geocoding or tomogram analysis."""
# preserve raster and SAR units separately. See https://github.com/kravtsovd/giza-radar-check/issues/29

import argparse
import hashlib
import json
import os
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "1"

import pymupdf as fitz
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, label, map_coordinates, maximum_filter
from scipy.signal import fftconvolve
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "pdf_results.json"
DOI = "https://doi.org/10.3390/rs14205231"

# These bounds exclude text, dividers, color bars and the right-hand image.
# The y origin is a crop choice; absolute coordinates refer to the embedded plate.
PHOTO = {
    23: (93, 87, 1208, 965),
    29: (79, 70, 1355, 925),
    30: (80, 73, 1356, 928),
    31: (78, 79, 1330, 945),
    32: (80, 69, 1355, 915),
    33: (76, 73, 1353, 924),
    34: (0, 23, 1276, 885),
    35: (84, 66, 1336, 932),
    36: (89, 68, 1364, 914),
    37: (123, 126, 1033, 843),
    38: (76, 74, 1297, 900),
    48: (70, 83, 1220, 966),
}

# Coarse alignments from correlation of the grayscale backgrounds at 1/6 scale.
# Each seed is (reference figure, isotropic scale, x translation, y translation).
SEEDS = {
    30: (29, 1.00, 0, 0),
    32: (29, 0.95, 25.8, -3),
    33: (31, 1.00, -18, -15),
    34: (31, 1.00, -6, 9),
    35: (31, 1.00, 0, 0),
    36: (29, 0.95, 25.8, -3),
    37: (23, 0.89, 151.83, 102.27),
    48: (23, 1.00, -24, -12),
}

# Tick centers transcribed by visual inspection. A first/last printed tick is
# inside an axis and is not necessarily the corresponding end of that axis.
TABLE_AND_TICKS = {
    29: ("Eastern-side", "Vertical", (5500, 7500), (100, 700)),
    30: ("Northern side", "Horizontal", (100, 600), (100, 1000)),
    31: ("Western side", "Horizontal", (50, 550), (200, 1400)),
    32: ("Eastern side", "Horizontal", (50, 550), (200, 2000)),
    33: ("Western side", "Horizontal", (100, 700), (200, 1200)),
    34: ("Northern side", "Horizontal", (100, 900), (200, 1400)),
    35: ("Western side", "Vertical", (4500, 6500), (100, 700)),
    36: ("Eastern side", "Vertical investigation", (4600, 6000), (100, 700)),
    37: ("Northern-Southern side", "Vertical", None, None),
    38: ("Southern side", "Horizontal", (50, 500), (50, 400)),
}

NORTH = {
    23: "North points left, printed arrow in Fig. 23a. Fig. 48a uses the same compass convention.",
    29: "North is on the right-hand flank if the Northern-side assignment in Fig. 30 is correct. No geographic bearing is printed.",
    31: "North is on the left-hand flank if the Northern-side assignment in Fig. 34 is correct. No geographic bearing is printed.",
    38: "The authors identify the investigated side as south. No north arrow or independently registered geographic bearing is present in this raster.",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def photo(document, source):
    figure, xref = source["figure"], source["xref"]
    pixmap = fitz.Pixmap(document, xref)
    if (pixmap.width, pixmap.height, pixmap.n) != (source["width"], source["height"], source["channels"]):
        raise ValueError(f"Figure {figure}: image dimensions or channels changed")
    if digest(pixmap.samples) != source["pixels"] or digest(document.xref_stream_raw(xref)) != source["raw_stream"]:
        raise ValueError(f"Figure {figure}: raw or decoded image hash changed")
    array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, pixmap.n)
    left, top, right, bottom = PHOTO[figure]
    return array[top:bottom, left:right, :3]


def yellow_points(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0).astype(np.int16)
    mask = (r >= 175) & (g >= 160) & (b <= 125) & (np.minimum(r, g) - b >= 60)
    components, count = label(mask, structure=np.ones((3, 3)))
    if not count:
        return np.empty((0, 2))
    sizes = np.bincount(components[mask])
    rows, columns = np.nonzero(components == sizes.argmax())
    return np.column_stack((columns, rows))


def fit_line(points):
    center = points.mean(axis=0)
    _, _, directions = np.linalg.svd(points - center, full_matrices=False)
    unit = directions[0] * (1 if directions[0, 0] >= 0 else -1)
    along = np.sum((points - center) * unit, axis=1)
    across = np.sum((points - center) * np.array([-unit[1], unit[0]]), axis=1)
    ends = center + np.array([along.min(), along.max()])[:, None] * unit
    return ends, center, unit, float(np.percentile(abs(across), 95))


def trace(figure, rgb):
    points = yellow_points(rgb)
    if len(points) < 500:
        raise ValueError(f"Figure {figure}: expected a visible yellow line")
    if figure not in (23, 37):
        ends, _, _, thickness = fit_line(points)
        return ends, len(points), [thickness], None

    x, y = points.T
    knot_x = np.median(x[y <= y.min() + 4])
    left, c_left, u_left, w_left = fit_line(points[x < knot_x - 16])
    right, c_right, u_right, w_right = fit_line(points[x > knot_x + 16])
    steps = np.linalg.solve(np.column_stack((u_left, -u_right)), c_right - c_left)
    intersection = c_left + steps[0] * u_left
    marked_apex = [(float(x[y <= y.min() + 4].min())), float(y.min()), float(x[y <= y.min() + 4].max())]
    return np.vstack((left[0], intersection, right[-1])), len(points), [w_left, w_right], marked_apex


def texture(rgb):
    gray = rgb[:, :, 0].astype(np.float32) / 255
    gray = gaussian_filter(gray, 2.1)[::3, ::3]
    annotation = (rgb.max(axis=2) - rgb.min(axis=2) > 25) | (rgb.min(axis=2) > 244)
    usable = ~maximum_filter(annotation, size=23)[::3, ::3]
    return gaussian_filter(gray, 0.8) - gaussian_filter(gray, 3.1), usable


def register(ref_rgb, rgb, scale, dx, dy):
    target, target_usable = texture(rgb)
    reference, reference_usable = texture(ref_rgb)
    ys, xs = np.mgrid[5:reference.shape[0]-5:3, 5:reference.shape[1]-5:3]
    points = np.column_stack((xs.ravel(), ys.ravel()))
    vals = reference[ys, xs].ravel().astype(float)
    seed_t = np.array((dx, dy)) / 3
    predicted = (points - seed_t) / scale
    good = reference_usable[ys, xs].ravel() & np.all((predicted > 7) & (predicted < np.array(target.shape[::-1]) - 8), axis=1)
    stride = ((xs.ravel() // 18) + (ys.ravel() // 18)) % 3
    center = np.array(reference.shape[::-1]) / 2

    def mapping(p):
        # Inverse affine mapping, from reference texture to target texture.
        linear = np.eye(2) / scale + p[2:].reshape(2, 2) / 100
        translation = (center - seed_t) / scale + p[:2] - linear @ center
        return linear, translation

    def score(p, testing):
        select = good & ((stride == 0) if testing else (stride != 0))
        reference_values = vals[select]
        matrix, offset = mapping(p)
        samples = np.einsum("ij,kj->ik", points[select], matrix) + offset
        allowed = map_coordinates(target_usable, samples.T[::-1], order=0, prefilter=False)
        reference_values = reference_values[allowed]
        values = map_coordinates(target, samples[allowed].T[::-1], order=1, prefilter=False)
        numer = np.sum((values - values.mean()) * (reference_values - reference_values.mean()))
        denom = np.linalg.norm(values - values.mean()) * np.linalg.norm(reference_values - reference_values.mean())
        return float(numer / denom)

    result = minimize(
        lambda p: 1 - score(p, testing=False),
        np.zeros(6),
        method="Powell",
        bounds=[(-7, 7)] * 2 + [(-3, 3)] * 4,
        options={"maxiter": 18, "xtol": .002, "ftol": 1e-7},
    )
    inverse, offset = mapping(result.x)
    linear = np.linalg.inv(inverse)
    return linear, -linear @ offset * 3, {
        "fit_ncc": round(score(result.x, False), 4),
        "validation_tiles_ncc": round(score(result.x, True), 4),
        "converged": bool(result.success),
    }


def cross_background_score(first, second):
    """Look for one shared texture under coarse rotations, reflection and scale."""
    def shrink(rgb):
        channel = gaussian_filter(rgb[:, :, 0].astype(np.float32) / 255, 2)[::8, ::8]
        return gaussian_filter(channel, 1) - gaussian_filter(channel, 3)

    ref, other = shrink(first), shrink(second)
    shape = tuple(np.maximum(ref.shape, other.shape))
    center = (np.array(shape) - 1) / 2
    other_center = (np.array(other.shape) - 1) / 2
    minimum_overlap = .40 * min(ref.size, other.size)
    ref_mask = (ref != 0).astype(np.float32)
    best = (0, 0, False, 0)
    # This is a rejection test for confident shared-raster matches, not geocoding.
    for angle in range(-180, 180, 10):
        radians = np.deg2rad(angle)
        c, s = np.cos(radians), np.sin(radians)
        for reflect in (False, True):
            flip = -1 if reflect else 1
            rotation = np.array([[c * flip, -s], [s * flip, c]])
            for scale in (.70, .80, .90, 1., 1.10, 1.20):
                inverse = rotation.T / scale
                current = affine_transform(other, inverse, other_center - inverse @ center, shape, order=1)
                reverse = current[::-1, ::-1]
                current_mask = (reverse != 0).astype(np.float32)
                numer = fftconvolve(ref, reverse)
                den_a = fftconvolve(ref * ref, current_mask)
                den_b = fftconvolve(ref_mask, reverse * reverse)
                overlaps = fftconvolve(ref_mask, current_mask)
                good = overlaps >= minimum_overlap
                ncc = numer[good] / np.sqrt(np.maximum(den_a[good] * den_b[good], 1e-12))
                if len(ncc) and ncc.max() > best[0]:
                    best = (float(ncc.max()), angle, reflect, scale)
    return dict(
        maximum_coarse_texture_ncc=round(best[0], 4),
        trial_angle_degrees_in_yx_array_order=best[1],
        trial_array_reflection=best[2],
        trial_scale=best[3],
    )


def optional_white_traces(rgb, linear, translation):
    # Tight author-visible ROIs avoid red arrows/legend edges and the bright cap.
    roi = ((476, 329, 536, 558), (744, 300, 790, 519))
    x0, y0 = PHOTO[48][:2]
    results = []
    for number, (x1, y1, x2, y2) in enumerate(roi, start=1):
        patch = rgb[y1 - y0:y2 - y0, x1 - x0:x2 - x0]
        ys, xs = np.nonzero(patch.min(axis=2) >= 245)
        pts = np.column_stack((xs + x1, ys + y1))
        trace_points, _, _, width = fit_line(pts)
        if width > 8:
            raise ValueError("Figure 48: a white-line ROI included external marks")
        common = np.einsum("ij,kj->ik", trace_points - [x0, y0], linear) + translation + PHOTO[23][:2]
        results.append({
            "line": number,
            "color": "white",
            "native_plate_visible_window": metrics(trace_points),
            "reference_plate_visible_window": metrics(common),
            "extent_note": "Bright cap partly merges with the white top tip; upper endpoint is clipped to the selected visible window.",
        })
    return results


def metrics(points):
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    angles = np.degrees(np.arctan2(steps[:, 1], steps[:, 0]))
    return {
        "endpoints_xy": points.round(2).tolist(),
        "branch_lengths_px": lengths.round(2).tolist(),
        "total_length_px": round(float(lengths.sum()), 2),
        "branch_angles_degrees_clockwise_from_right": angles.round(2).tolist(),
    }


def segment_comparison(first, second):
    a, b = first[0], first[-1]
    c, d = second[0], second[-1]
    unit = (b - a) / np.linalg.norm(b - a)
    along = np.array([np.sum((c - a) * unit), np.sum((d - a) * unit)])
    normal = np.array([-unit[1], unit[0]])
    return {
        "left_to_left_and_right_to_right_endpoint_separation_px": np.linalg.norm(
            first[[0, -1]] - second[[0, -1]], axis=1
        ).round(2).tolist(),
        "azimuth_range_plane_normal_offsets_px": np.sum((second[[0, -1]] - a) * normal, axis=1).round(2).tolist(),
        "overlap_along_first_chord_px": round(float(max(0, min(np.linalg.norm(b - a), along.max()) - max(0, along.min()))), 2),
    }


def main(pdf, manifest, output):
    source = json.loads(manifest.read_text())["journal"]
    with pdf.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != source["sha256"]:
        raise ValueError("The journal PDF does not match the supplied source manifest")
    rows = {row["figure"]: row for row in source["figures"] if row["figure"] in PHOTO}
    grids, records, registered = {}, {}, {}
    with fitz.open(pdf) as document:
        images = {f: photo(document, row) for f, row in rows.items()}
        for f, rgb in images.items():
            ref, scale, dx, dy = SEEDS.get(f, (f, 1, 0, 0))
            if f == ref:
                linear, t = np.eye(2), np.zeros(2)
                scores = None
            else:
                linear, t, scores = register(images[ref], rgb, scale, dx, dy)
                if scores["validation_tiles_ncc"] < (.55 if f == 48 else .68):
                    raise ValueError(f"Figure {f}: background alignment was below the acceptance floor")
            matrix = np.column_stack((linear, t))
            record = {
                "source": rows[f],
                "left_crop_xyxy": PHOTO[f],
                "reference_figure": ref,
                "crop_to_reference_crop_xy_affine": matrix.round(8).tolist(),
                "background_registration": scores,
                "raster_rotation_degrees_clockwise_taken_from_polar_decomposition": round(float(np.degrees(np.arctan2(linear[1, 0] - linear[0, 1], linear[0, 0] + linear[1, 1]))), 4),
            }
            records[str(f)] = record
            grids.setdefault(str(ref), {"figures": [], "north": NORTH[ref]})["figures"].append(f)
            if f == 48:
                record["white_traces"] = optional_white_traces(rgb, linear, t)
                record["note"] = "The two actual traces are white. The yellow graphics are legend borders."
                continue

            points, count, thickness, apex = trace(f, rgb)
            reg = np.einsum("ij,kj->ik", points, linear) + t
            registered[f] = reg
            record["native_plate"] = metrics(points + np.array(PHOTO[f][:2]))
            record["reference_plate"] = metrics(reg + np.array(PHOTO[ref][:2]))
            record["yellow_mask_points"] = count
            record["orthogonal_half_width_px_95pct"] = np.round(thickness, 2).tolist()
            if apex is not None:
                x0, y0 = PHOTO[f][:2]
                record["visible_apex_top_row_band_plate_xmin_y_xmax"] = [apex[0] + x0, apex[1] + y0, apex[2] + x0]
                record["apex_note"] = "The bend is the intersection of the two fits and is not constrained to fall on a yellow pixel."
            if f in TABLE_AND_TICKS:
                side, orient, horizontal, vertical = TABLE_AND_TICKS[f]
                record["table5"] = {"looking_direction": side, "orientation": orient}
                record["right_printed_ticks"] = {
                    "azimuth_depth_pixel": horizontal,
                    "range_depth_pixel": vertical,
                }

    comparisons = {}
    for i, j in ((29, 30), (31, 35), (23, 37), (23, 29), (23, 31), (29, 31), (23, 38), (29, 38), (31, 38)):
        comparisons[f"{i}_vs_{j}"] = cross_background_score(images[i], images[j])

    result = {
        "source": {"doi": DOI, "pdf": pdf.name, "pdf_sha256": sha, "xref_manifest": manifest.name},
        "coordinate_system": "Pixel centers in the published embedded raster; x right, y down, zero based. Angles clockwise from +x. Endpoints listed by increasing x. Neither endpoints nor raster distances are physical ground coordinates or scene pixel units.",
        "trace_extraction": "Largest eight-connected component of saturated yellow; rejects color fringes on the printed marker 1. Endpoints are PCA centerline extremes of that component.",
        "registration": "Per background family, stage 1 grayscale texture correlation and stage 2 bounded six-parameter affine fit with disjoint validation tiles. No accepted global registration between distinct SAR viewing backgrounds. Left panel axes do not print scene tick values.",
        "groups": grids,
        "same_and_cross_background_texture_search": comparisons,
        "figures": records,
        "candidate_repetitions": {
            "29_vs_36": segment_comparison(registered[29], registered[36]),
            "31_vs_33": segment_comparison(registered[31], registered[33]),
            "23_vs_37": {
                "distance_between_corresponding_left_apex_right_vertices_px": np.linalg.norm(registered[23] - registered[37], axis=1).round(2).tolist(),
                "in_reference": 23,
            },
        },
        "interpretation": [
            "Figures 29, 30, 32 and 36 share a background. Figures 31, 33, 34 and 35 share a different background. Figures 23, 37 and 48 share a third background. Figure 38 is registered only to its own raster.",
            "Figures 23 and 37 encode two yellow legs and a central bend, so the row for 37 is not a single straight raster segment.",
            "Table 5 labels the viewing side and assigns a qualitative orientation. It does not publish image indices, absolute rotations, start/end coordinates, track/sensor IDs or inter-panel transforms.",
            "Figures 31 and 33 use the same looking-direction/orientation labels but investigate different positions. In figure 38 the horizontal label is not a horizontal raster trace.",
            "Right ticks are only printed index labels, and the left crops are re-rendered with varying scale. Similar left traces such as 29 and 36 do not have the same right azimuth-depth tick ranges. There is no documented calibration here to compare right-axis ticks directly with the recovered raster lengths.",
        ],
    }
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("khufu_lines.json"))
    args = parser.parse_args()
    main(args.pdf, args.manifest, args.output)
