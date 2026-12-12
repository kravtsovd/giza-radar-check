#!/usr/bin/env python3
"""Replay fixed-mask display geometry scoring. Requires FFmpeg, NumPy and SciPy."""

import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen

for variable in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA256 = "5004defb3ea261a9657a19378d62ef46672f08874200b4001f7ca628900bf063"
HALLS = ("hall_left", "hall_middle", "hall_right")
TRIANGLE = ("triangle_edge_left_to_apex", "triangle_edge_apex_to_right", "triangle_base")
ROAD = ("reference_road_in_art_only_context",)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def use_video(source, fetch):
    path = ROOT / source["file"]
    if fetch and not path.exists():
        for suffix in ("", source["cache_query_fallback"]):
            try:
                with urlopen(source["url"] + suffix, timeout=20) as response:
                    data = response.read(2_000_001)
                if checksum(data) == source["sha256"]:
                    with path.open("xb") as stream:
                        stream.write(data)
                    break
            except OSError:
                continue
    if not path.exists() or checksum(path.read_bytes()) != source["sha256"]:
        raise SystemExit("Expected public video is missing or has a different SHA-256. Use --fetch.")
    return path


def frame(path, timestamp):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "info", "-threads", "1",
        "-i", str(path), "-filter_threads", "1",
        "-vf", f"select='gte(t,{timestamp})',showinfo", "-frames:v", "1",
        "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], capture_output=True, check=True)
    pts = float(re.search(rb"pts_time:([\d.]+)", result.stderr).group(1))
    return np.frombuffer(result.stdout, np.uint8).reshape(616, 880, 3), pts, checksum(result.stdout)


def cut(image, box):
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


def delta_report(delta):
    return {
        "mean_absolute_channel_difference": float(np.mean(delta)),
        "p95_absolute_channel_difference": float(np.percentile(delta, 95)),
        "fraction_of_pixels_with_any_channel_delta_gt_16": float(np.mean(delta.max(axis=-1) > 16)),
    }


def alignment(art, clean, protocol):
    tiles = []
    exposed = []
    for box in protocol["registration_background_tiles_xyxy"]:
        patch = cut(art, box)
        x0, y0, x1, y1 = box
        scores = np.empty((7, 7))
        for dx, dy in product(range(-3, 4), repeat=2):
            other = cut(clean, [x0 + dx, y0 + dy, x1 + dx, y1 + dy])
            difference = patch - other
            scores[dy + 3, dx + 3] = np.mean(difference * difference)
        iy, ix = np.unravel_index(scores.argmin(), scores.shape)
        if not (0 < ix < 6 and 0 < iy < 6):
            raise RuntimeError("A registration estimate hit the search boundary.")

        def refine(left, middle, right):
            return 0.5 * (left - right) / (left + right - 2 * middle)

        dx = float(ix - 3 + refine(*scores[iy, ix - 1:ix + 2]))
        dy = float(iy - 3 + refine(*scores[iy - 1:iy + 2, ix]))
        tiles.append({
            "tile_xyxy": box,
            "clean_sample_shift_xy_px": [dx, dy],
            "magnitude_px": math.hypot(dx, dy),
            "integer_mse_best": float(scores[iy, ix]),
            "integer_mse_identity": float(scores[3, 3]),
        })
        exposed.append(np.abs(patch - cut(clean, box)).reshape(-1, 3))
    ref = np.median(cut(clean, protocol["off_gray_reference_xyxy"]), axis=(0, 1))
    witness = cut(clean, protocol["off_art_witness_xyxy"])
    off_residual = float(np.percentile(np.abs(witness - ref), 95))
    on_residual = float(np.percentile(np.abs(cut(art, protocol["off_art_witness_xyxy"]) - ref), 95))
    maximum = max(tile["magnitude_px"] for tile in tiles)
    outside = delta_report(np.concatenate(exposed))
    return {
        "tiles": tiles,
        "max_shift_magnitude_px": maximum,
        "gray_background_median_rgb": ref.tolist(),
        "off_panel_witness_abs_rgb_delta_p95": off_residual,
        "opaque_panel_witness_abs_rgb_delta_p95": on_residual,
        "exposed_art_vs_clean": outside,
        "eligible": maximum <= 1 and outside["p95_absolute_channel_difference"] <= 8 and off_residual <= 5,
    }


def hsv(image):
    red, green, blue = image.transpose(2, 0, 1) / 255
    value = np.maximum.reduce([red, green, blue])
    chroma = value - np.minimum.reduce([red, green, blue])
    divisor = np.where(chroma == 0, 1, chroma)
    hue = np.where(value == red, (green - blue) / divisor,
                   np.where(value == green, (blue - red) / divisor + 2,
                            (red - green) / divisor + 4))
    return np.mod(hue * 60, 360), chroma / np.where(value == 0, 1, value), value


def analysis_domain(protocol):
    raster = np.zeros((616, 880), dtype=bool)
    cut(raster, protocol["raster_bounds_xyxy"])[:] = True
    for box in protocol["editor_exclusions_xyxy"]:
        cut(raster, box)[:] = False
    return raster, distance_transform_edt(raster) > 9.5


def pixel_coordinates(xy, shape):
    rounded = np.floor(xy + 0.5).astype(int)
    height, width = shape
    in_frame = ((rounded >= 0) & (rounded < [width, height])).all(axis=1)
    return rounded[in_frame], in_frame


def get_valid(xy, domain):
    coordinates, in_frame = pixel_coordinates(xy, domain.shape)
    valid = in_frame.copy()
    valid[in_frame] = domain[coordinates[:, 1], coordinates[:, 0]]
    return valid


def mask_samples(protocol, raster, interior):
    samples = {}
    for name, endpoints in protocol["centerlines_xy"].items():
        start, stop = np.array(endpoints, dtype=float)
        length = math.dist(start, stop)
        bins = math.ceil(length)
        xy = start + (np.arange(bins)[:, None] + 0.5) * (stop - start) / bins
        samples[name] = {
            "length_px": length,
            "centers": xy,
            "visible": get_valid(xy, raster),
            "scoreable": get_valid(xy, interior),
        }
    return samples


def hits_for(xy, distance, radius):
    pixels, in_frame = pixel_coordinates(xy, distance.shape)
    if not in_frame.all():
        raise RuntimeError("Scored sample escaped the frame.")
    return distance[pixels[:, 1], pixels[:, 0]] <= radius


def coverage(hits):
    return {"hit_samples": int(hits.sum()), "scored_samples": int(hits.size),
            "fraction": float(hits.mean()) if hits.size else None}


def measure_traces(samples, distance, delta):
    traces = {}
    for name, trace in samples.items():
        kept = trace["scoreable"]
        points = trace["centers"][kept]
        hits = hits_for(points, distance, 6)
        full_hits = kept.copy()
        full_hits[kept] = hits
        edges = np.flatnonzero(np.diff(np.r_[False, full_hits, False]))
        run = int(np.max(edges[1::2] - edges[::2], initial=0))
        pixels, _ = pixel_coordinates(points, distance.shape)
        traces[name] = {
            "illustrated_length_px": trace["length_px"],
            "full_path_samples": len(full_hits),
            "center_visible_samples": int(trace["visible"].sum()),
            "longest_contiguous_hit_samples": run,
            "longest_contiguous_hit_fraction_of_scored": run / len(hits) if len(hits) else None,
            **coverage(hits),
        }
        if len(pixels):
            traces[name]["art_on_off_at_scored_centers"] = delta_report(delta[pixels[:, 1], pixels[:, 0]])
    return traces


def poses(protocol):
    control = protocol["controls"]
    hall = np.array(protocol["centerlines_xy"]["hall_middle"])
    along = (hall[1] - hall[0]) / math.dist(*hall)
    normal = np.array([-along[1], along[0]])
    for axis, direction in (("hall_axis", along), ("hall_normal", normal)):
        for step in control["parallel_translation_step_multipliers_px"]:
            dx, dy = step * direction
            yield axis, float(dx), float(dy), 0
    xs = range(control["grid_translation_px"]["dx"][0], control["grid_translation_px"]["dx"][1] + 1,
               control["grid_translation_px"]["dx"][2])
    ys = range(control["grid_translation_px"]["dy"][0], control["grid_translation_px"]["dy"][1] + 1,
               control["grid_translation_px"]["dy"][2])
    for dx, dy, angle in product(xs, ys, control["grid_angles_deg"]):
        distance = math.hypot(dx, dy)
        if distance == 0:
            if angle != 0:
                yield "rotation_at_author_pivot", dx, dy, angle
            continue
        region = "near" if distance <= control["near_threshold_px"] else "far"
        motion = "rotated" if angle else "unrotated"
        yield f"grid_{region}_{motion}", dx, dy, angle


def groups_for(samples):
    grouped = {}
    for name, keys in (("halls", HALLS), ("visible_triangle", TRIANGLE), ("road_context", ROAD)):
        points = [samples[key]["centers"][samples[key]["scoreable"]] for key in keys]
        n_by_trace = [len(part) for part in points]
        lengths = [samples[key]["length_px"] for key in keys]
        # Midpoint bins have a slightly different arclength per sample on each trace.
        weights = np.repeat([length / len(samples[key]["centers"]) for key, length in zip(keys, lengths)],
                            n_by_trace)
        grouped[name] = (np.concatenate(points), n_by_trace, weights)
    return grouped


def group_values(name, hits, sizes, weights):
    if name == "halls":
        hit_counts = [int(chunk.sum()) for chunk in np.split(hits, np.cumsum(sizes)[:-1])]
        fractions = [hits / size for hits, size in zip(hit_counts, sizes)]
        return min(fractions), hit_counts
    return float(np.average(hits, weights=weights)), None


def compare_controls(protocol, groups, interior, distance):
    baseline = {name: group_values(name, hits_for(xy, distance, 6), sizes, weights)
                for name, (xy, sizes, weights) in groups.items()}
    counts = defaultdict(lambda: defaultdict(dict))
    tested = defaultdict(int)
    best = defaultdict(dict)
    pivot = np.array(protocol["controls"]["pivot_xy"])
    rotations = {}
    for family, dx, dy, angle in poses(protocol):
        tested[family] += 1
        if angle not in rotations:
            theta = math.radians(angle)
            cos, sin = math.cos(theta), math.sin(theta)
            matrix = np.array([[cos, sin], [-sin, cos]])
            rotations[angle] = {name: (xy - pivot) @ matrix + pivot for name, (xy, _, _) in groups.items()}
        for name, (_, sizes, weights) in groups.items():
            if name not in counts[family]:
                counts[family][name] = {"eligible": 0, "at_least_author_score": 0}
                if name == "halls":
                    counts[family][name].update({"at_least_author_on_every_hall": 0, "majority_on_every_hall": 0})
            xy = rotations[angle][name] + [dx, dy]
            if not get_valid(xy, interior).all():
                continue
            value, per_trace = group_values(name, hits_for(xy, distance, 6), sizes, weights)
            tally = counts[family][name]
            tally["eligible"] += 1
            benchmark, author_counts = baseline[name]
            tally["at_least_author_score"] += int(value >= benchmark - 1e-12)
            if name == "halls":
                tally["at_least_author_on_every_hall"] += int(all(a >= b for a, b in zip(per_trace, author_counts)))
                tally["majority_on_every_hall"] += int(value >= 0.5)
            if name not in best[family] or value > best[family][name]["score"]:
                best[family][name] = {"score": value, "dx_dy_px": [dx, dy], "clockwise_deg": angle}
                if per_trace is not None:
                    best[family][name]["hits_by_hall"] = per_trace
    def combined(selected_families):
        sums = {name: defaultdict(int) for name in groups}
        for family in selected_families:
            for name, tally in counts[family].items():
                for metric, n in tally.items():
                    sums[name][metric] += n
        return dict(sums)

    return {
        "author_scores": {name: score for name, (score, _) in baseline.items()},
        "all_families": combined(tested),
        "near_grid_only": combined(family for family in tested if family.startswith("grid_near")),
        "by_family": {
            family: {"attempted": attempted, "groups": counts[family], "best": best[family]}
            for family, attempted in tested.items()
        },
    }


def score_pair(protocol, samples, raster, interior, groups, decoded, pair):
    art, art_pts, art_hash = decoded[pair["art_first_at_or_after_s"]]
    clean, clean_pts, clean_hash = decoded[pair["clean_first_at_or_after_s"]]
    art_float, clean_float = art.astype(np.float32), clean.astype(np.float32)
    report = {
        "role": pair["role"], "art_pts_s": art_pts, "clean_pts_s": clean_pts,
        "art_rgb24_sha256": art_hash, "clean_rgb24_sha256": clean_hash,
        "registration": alignment(art_float, clean_float, protocol),
    }
    if not report["registration"]["eligible"]:
        return report
    hue, saturation, value = hsv(clean)
    palette = raster & (saturation >= 0.65) & (value >= 0.45)
    distances = {cutoff: distance_transform_edt(~(palette & (hue <= cutoff)))
                 for cutoff in (145, 185, 205)}
    distance = distances[185]
    traces = measure_traces(samples, distance, np.abs(art_float - clean_float))
    triangle_vertices = np.unique(np.array([protocol["centerlines_xy"][key] for key in TRIANGLE]).reshape(-1, 2), axis=0)
    vertex_support = get_valid(triangle_vertices, interior)
    report.update({
        "warm_fraction_in_valid_raster": float(np.sum(distance == 0) / raster.sum()),
        "traces": traces,
        "triangle_vertices_xy_and_in_scored_domain": [
            [x, y, bool(valid)] for (x, y), valid in zip(triangle_vertices.tolist(), vertex_support)
        ],
        "full_triangle_assessable": bool(vertex_support.all() and all(
            traces[key]["scored_samples"] / traces[key]["full_path_samples"] >= 0.8 for key in TRIANGLE
        )),
        "controls": compare_controls(protocol, groups, interior, distance),
    })
    sensitivity = {}
    for cutoff, radius in ((145, 6), (185, 3), (185, 6), (185, 9), (205, 6)):
        sensitivity[f"hue_le_{cutoff}_radius_{radius}"] = {
            key: coverage(hits_for(trace["centers"][trace["scoreable"]], distances[cutoff], radius))
            for key, trace in samples.items()
        }
    jitter = {}
    for dx, dy in product((-1, 0, 1), repeat=2):
        if dx == dy == 0:
            continue
        jitter[f"{dx},{dy}"] = {
            name: group_values(name, hits_for(xy + [dx, dy], distance, 6), sizes, weights)[0]
            for name, (xy, sizes, weights) in groups.items()
        }
    report["sensitivity"] = sensitivity
    report["jitter_group_scores"] = jitter
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch the exact public video if missing.")
    args = parser.parse_args()
    protocol_bytes = (ROOT / "protocol.json").read_bytes()
    if checksum(protocol_bytes) != PROTOCOL_SHA256:
        raise SystemExit("Frozen protocol does not match its recorded digest.")
    protocol = json.loads(protocol_bytes)
    video = use_video(protocol["sources"]["video"], args.fetch)
    raster, interior = analysis_domain(protocol)
    samples = mask_samples(protocol, raster, interior)
    groups = groups_for(samples)
    for name, (points, _, _) in groups.items():
        if not len(points):
            raise SystemExit(f"No usable authored support for {name}.")
    decoded = {time: frame(video, time) for pair in protocol["frame_pairs"]
               for time in (pair["art_first_at_or_after_s"], pair["clean_first_at_or_after_s"])}
    off_frames = [decoded[pair["clean_first_at_or_after_s"]][0].astype(np.int16)
                  for pair in protocol["frame_pairs"]]
    review = {
        "title": "LNGS author display geometry transfer review",
        "protocol_sha256": PROTOCOL_SHA256,
        "sources": protocol["sources"],
        "command": "python3 replay.py --fetch",
        "units": "Native video display pixels and unitless fractions.",
        "score_definitions": {
            "halls": "Minimum of the three centerline coverages.",
            "visible_triangle": "Pooled coverage weighted by retained arclength. Only the scored subset is included.",
            "road_context": "Centerline coverage for the illustrated road, outside the hall criterion."
        },
        "clean_repeat_delta_on_unmasked_raster": delta_report(np.abs(off_frames[0] - off_frames[1])[raster]),
        "pairs": [score_pair(protocol, samples, raster, interior, groups, decoded, pair)
                  for pair in protocol["frame_pairs"]],
        "other_video_screening": "Video-1 inspected in a sparse contact sheet. Faint art remains visible in the sampled low-opacity frames. No transfer score was assigned to that video.",
        "reading_notes": [
            "The majority criterion applies to each hall individually. A high road score cannot substitute for a hall score.",
            "The repeat uses the same raster displayed later in the clip. Compare the digital stability of its scores only.",
            "Pose control denominators differ by test because each control must retain the same authored arcs without crossing excluded regions or image boundaries.",
            "The road and the known demonstration were inspected before the protocol. The road coverage does not identify the source of the colored band.",
            "Hue, tolerance and registration jitter checks probe this particular display only. Manual traces describe the artist's oblique rendering.",
        ],
        "limitations": protocol["limits"],
        "selection": protocol["scope"],
    }
    print(json.dumps(review, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
