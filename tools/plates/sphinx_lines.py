#!/usr/bin/env python3
"""Measure three red map strokes in full-frame pixels of 28.jpg.

Run "python tools/plates/sphinx_lines.py IMAGE_FOLDER". Supply 25.jpg, 28.jpg and 33.jpg.
Prints JSON to stdout. Use --controls-only to inspect registration alone.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "MKL_NUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
    os.environ[variable] = "1"

import cv2
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

PAGE = "https://archaeologicalrescue.org/giza/secondsphinx/"
BASE = Path(__file__).resolve().parent
FRAMES = ("25", "28", "33")
FIT = [(1030, 575), (1450, 870), (1824, 728), (2140, 988), (2400, 725),
       (1020, 1475), (1425, 1640), (1520, 1995), (2440, 1690)]
HOLDOUT = [(1260, 750), (1970, 1255), (2570, 1290), (1448, 1760), (2400, 1920)]
PANELS = {"25": (2067, 1464, 3060, 2362), "28": (732, 354, 2731, 2156),
          "33": (0, 212, 3306, 2177)}
GUESSES = {
    "25": ((2243, 1761), [[0.595, 0.002], [-0.003, 0.495]], 31),
    "33": ((880, 954), [[1.277, 0.137], [-0.102, 1.176]], 58),
}
PATCHES = (31, 45)
THRESHOLDS = (75, 95, 115)


def load_maps(proof):
    manifest = json.loads((BASE / "sphinx_plan.json").read_text())["pictures"]
    panels, sources = {}, {}
    for frame in FRAMES:
        name = f"{frame}.jpg"
        raw = (proof / name).read_bytes()
        entry = manifest[name]
        if hashlib.sha256(raw).hexdigest() != entry["sha256"] or len(raw) != entry["bytes"]:
            raise ValueError(f"Manifest mismatch: {name}")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if list(image.shape[:2][::-1]) != entry["size"]:
            raise ValueError(f"Image dimensions mismatch: {name}")
        x0, y0, x1, y1 = PANELS[frame]
        panels[frame] = image[y0:y1, x0:x1].copy()
        sources[frame] = {"file": name, **entry, "panel_xyxy": PANELS[frame]}
    return panels, sources


def red_mask(panel, threshold):
    blue, green, red = np.moveaxis(panel.astype(np.int16), 2, 0)
    return (red >= 150) & (red - green >= threshold) & (red - blue >= threshold)


def clean_gray(panel):
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    red = cv2.dilate(red_mask(panel, 75).astype(np.uint8), np.ones((3, 3), np.uint8))
    return cv2.inpaint(gray, red, 3, cv2.INPAINT_TELEA)


def match_points(frame, gray, half_width):
    anchor, jacobian, radius = GUESSES[frame]
    jacobian = np.asarray(jacobian)
    inverse = np.linalg.inv(jacobian)
    half_x, half_y = np.maximum(6, np.floor(half_width * np.linalg.norm(jacobian, axis=1))).astype(int)
    reference_origin = np.array(PANELS["28"][:2])
    origin = np.array(PANELS[frame][:2])
    rows = []
    for ref in map(np.array, FIT + HOLDOUT):
        offset = ref - reference_origin - inverse @ [half_x, half_y]
        template = cv2.warpAffine(
            gray["28"], np.column_stack((inverse, offset)), (2 * half_x + 1, 2 * half_y + 1),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        expected = np.rint(anchor + jacobian @ (ref - [1246, 1064]) - origin).astype(int)
        x0, y0 = np.maximum(0, expected - [half_x + radius, half_y + radius])
        x1, y1 = expected + [half_x + radius + 1, half_y + radius + 1]
        window = gray[frame][y0:y1, x0:x1]
        corr = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, peak = cv2.minMaxLoc(corr)
        x, y = peak
        subpixel = np.zeros(2)
        at_edge = x == 0 or y == 0 or x == corr.shape[1] - 1 or y == corr.shape[0] - 1
        if not at_edge:
            for axis, (before, after) in enumerate(
                ((corr[y, x - 1], corr[y, x + 1]), (corr[y - 1, x], corr[y + 1, x]))
            ):
                curvature = before + after - 2 * score
                if curvature < 0:
                    subpixel[axis] = (before - after) / (2 * curvature)
        source = origin + [x0 + x + half_x, y0 + y + half_y] + subpixel
        rows.append({"reference_xy": ref.tolist(), "source_xy": source.tolist(),
                     "ncc": score, "peak_at_search_edge": at_edge})
    return rows


def fit(source, reference, model):
    if model == "affine":
        coefficients = np.linalg.lstsq(
            np.column_stack((source, np.ones(len(source)))), reference, rcond=None
        )[0]
        return coefficients.T
    src = source[:, 0] + 1j * source[:, 1]
    dst = reference[:, 0] + 1j * reference[:, 1]
    centered = src - src.mean()
    scale_rotation = np.vdot(centered, dst - dst.mean()) / np.vdot(centered, centered)
    offset = dst.mean() - scale_rotation * src.mean()
    a, b = scale_rotation.real, scale_rotation.imag
    return np.array([[a, -b, offset.real], [b, a, offset.imag]])


def transform(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]


def registration(gray):
    diagnostics, matrices = {}, {}
    for half in PATCHES:
        diagnostics[half], matrices[half] = {}, {}
        for frame in GUESSES:
            rows = match_points(frame, gray, half)
            src = np.asarray([row["source_xy"] for row in rows])
            dst = np.asarray(FIT + HOLDOUT)
            diagnostics[half][frame] = {"fit": rows[:len(FIT)], "holdouts": rows[len(FIT):]}
            matrices[half][frame] = {}
            for model in ("similarity", "affine"):
                primary = np.arange(len(FIT))
                matrix = fit(src[primary], dst[primary], model)
                variants = [matrix]
                for omitted in primary:
                    subset = primary[primary != omitted]
                    variants.append(fit(src[subset], dst[subset], model))
                matrices[half][frame][model] = variants
                errors = np.linalg.norm(transform(src, matrix) - dst, axis=1)
                holdout = errors[len(FIT):]
                diagnostics[half][frame][model] = {
                    "source_to_reference": matrix.tolist(),
                    "fit_errors_px": errors[:len(FIT)].tolist(),
                    "holdout_errors_px": holdout.tolist(),
                    "holdout_rms_px": float(np.sqrt(np.mean(holdout ** 2))),
                    "holdout_max_px": float(holdout.max()),
                }
    return diagnostics, matrices


def stroke(frame, panel, threshold):
    mask = red_mask(panel, threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        raise ValueError(f"No red stroke in {frame} at threshold {threshold}")
    component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    points = np.column_stack(np.where(labels == component))[:, ::-1].astype(float)
    center = points.mean(axis=0)
    centered = points - center
    _, vectors = np.linalg.eigh(centered.T @ centered)
    direction = vectors[:, -1]
    projection = centered[:, 0] * direction[0] + centered[:, 1] * direction[1]
    ends = center + np.outer([projection.min(), projection.max()], direction)
    orthogonal = centered[:, 1] * direction[0] - centered[:, 0] * direction[1]
    return ends + PANELS[frame][:2], {
        "pixel_count": len(points),
        "orthogonal_rms_px": float(np.sqrt(np.mean(orthogonal ** 2))),
        "projected_length_px": float(np.ptp(projection)),
    }


def ordered(points):
    return points[np.lexsort((points[:, 1], points[:, 0]))]


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def measure_pair(first, second):
    a, b = first
    c, d = second
    u, v = b - a, d - c
    determinant = cross(u, v)
    angle = math.degrees(math.atan2(abs(determinant), abs(u @ v)))
    if determinant == 0:
        raise ValueError("Parallel strokes have no unique finite intersection")
    t = cross(c - a, v) / determinant
    s = cross(c - a, u) / determinant
    return np.array([angle, *(a + t * u), t, s])


def geometry(panels, models, matrices, controls_only):
    if controls_only:
        return {}
    extracted = {threshold: {frame: stroke(frame, panels[frame], threshold)
                             for frame in FRAMES} for threshold in THRESHOLDS}
    identity = np.eye(2, 3)
    hull = cv2.convexHull(np.asarray(FIT, np.float32))
    pairs = tuple(itertools.combinations(FRAMES, 2))
    segments, crossings, separation = [], [], []
    for patch in PATCHES:
        left = matrices[patch]["25"][models["25"]]
        right = matrices[patch]["33"][models["33"]]
        for threshold in THRESHOLDS:
            for a, b in itertools.product(left, right):
                mapping = {"25": a, "28": identity, "33": b}
                endpoints = {frame: ordered(transform(extracted[threshold][frame][0], mapping[frame]))
                             for frame in FRAMES}
                intersections = {f"{i}-{j}": measure_pair(endpoints[i], endpoints[j])
                                 for i, j in pairs}
                xy = [arr[1:3] for arr in intersections.values()]
                spread = max(np.linalg.norm(a - b) for a, b in itertools.combinations(xy, 2))
                segments.append(endpoints)
                crossings.append(intersections)
                separation.append(float(spread))
    base = {frame: ordered(transform(extracted[95][frame][0], identity if frame == "28" else
                                     matrices[31][frame][models[frame]][0])) for frame in FRAMES}

    def bounds(values):
        return {"min": np.min(values, axis=0).tolist(), "max": np.max(values, axis=0).tolist()}

    def support(point):
        return cv2.pointPolygonTest(hull, tuple(map(float, point)), True)

    trace_results = {}
    for frame, ends in base.items():
        trace_results[frame] = {
            "endpoints_xy_px": ends.tolist(),
            "length_in_frame_28_px": float(np.linalg.norm(ends[1] - ends[0])),
            "endpoint_control_hull_signed_distances_px": (
                None if frame == "28" else [support(p) for p in ends]
            ),
            "source_stroke_checks": {t: extracted[t][frame][1] for t in THRESHOLDS},
            "endpoint_xy_bounds_px": bounds([variant[frame] for variant in segments]),
        }
    crossing_results = {}
    for i, j in pairs:
        key = f"{i}-{j}"
        angle, x, y, t, s = measure_pair(base[i], base[j])
        crossing_results[key] = {
            "angle_deg": angle,
            "xy_px": [x, y],
            "segment_fractions": {i: t, j: s},
            "inside_both_visible_segments": bool(0 <= t <= 1 and 0 <= s <= 1),
            "angle_below_5_deg": bool(angle < 5),
            "intersection_control_hull_signed_distance_px": support((x, y)),
            "bounds_in_order_angle_x_y_fraction_first_fraction_second":
                bounds([variant[key] for variant in crossings]),
        }
    nominal_xy = [np.asarray(p["xy_px"]) for p in crossing_results.values()]
    similarity = {
        frame: ordered(transform(extracted[95][frame][0], identity if frame == "28" else
                                 matrices[31][frame]["similarity"][0]))
        for frame in FRAMES
    }
    return {
        "traces": trace_results,
        "crossings": crossing_results,
        "max_pairwise_separation_of_crossings_px": {
            "nominal": float(max(np.linalg.norm(a - b) for a, b in itertools.combinations(nominal_xy, 2))),
            **bounds(separation),
        },
        "sensitivity": {
            "runs": len(segments),
            "patch_half_widths_reference_px": PATCHES,
            "red_chroma_thresholds": THRESHOLDS,
            "fit_variants_per_frame": "Full fit and each single fit point omitted",
            "range_type": "Sensitivity to tested choices, not a confidence interval",
        },
        "similarity_model_diagnostic_only_angle_xy_fractions": {
            f"{i}-{j}": measure_pair(similarity[i], similarity[j]).tolist() for i, j in pairs
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images",type=Path)
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    panels, sources = load_maps(args.images)
    gray = {frame: clean_gray(panel) for frame, panel in panels.items()}
    diagnostics, matrices = registration(gray)
    models = {}
    for frame in GUESSES:
        primary = diagnostics[31][frame]
        ratio = primary["similarity"]["holdout_rms_px"] / primary["affine"]["holdout_rms_px"]
        models[frame] = "similarity" if ratio <= 1.25 else "affine"
    result = {
        "source_page": PAGE,
        "source_manifest": "sphinx_plan.json",
        "sources": sources,
        "software": {"opencv": cv2.__version__, "numpy": np.__version__, "threads": cv2.getNumThreads()},
        "reference": "28.jpg full-frame pixels. Top-left pixel center (0,0), x right, y down.",
        "conventions": [
            "Endpoints ordered by x, then y. Fractions are signed along the visible centerline.",
            "Intersections are on infinite lines. Fractions in [0,1] are on visible segments.",
            "Angles are undirected and acute or right. Negative hull distances indicate extrapolation.",
            "Pixel registration of shared imagery, with no ground georeferencing.",
        ],
        "baseline_models": models,
        "registration_by_reference_patch_half_width": diagnostics,
        **geometry(panels, models, matrices, args.controls_only),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

