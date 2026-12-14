#!/usr/bin/env python3
"""Ground-control sensitivity of the left Khufu SAR overlays, never the tomograms."""

# ground axes are conditional on landmark picks, unlike the printed raster coordinates.
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
TRACE_DATA = HERE / "khufu_lines.json"

WAYBACK = "https://www.arcgis.com/home/item.html?id=b3d3eae1f3b343729d5e4b8729d81fcc"
TILE_BASE = "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/4905/17"
BASE_SURVEY = "https://www.dashfoundation.org/downloads/archaeology/as-published/AERAGRAM16_2_GDash.pdf#page=4"
HARVARD = "https://giza.fas.harvard.edu/mapsandplans/50905/full/"
DOI = "https://doi.org/10.3390/rs14205231"

TILE_COLUMN, TILE_ROW, ZOOM = 76870, 54084, 17
MOSAIC_PIXELS = 768
A = 6378137.0
E2 = 0.0066943799901413165
CENTER_LATITUDE = math.radians(29.979175)
TILE_PIXELS = 256
MERCATOR_STEP = 2 * math.pi * A / (TILE_PIXELS * 2**ZOOM)
D = 1 - E2 * math.sin(CENTER_LATITUDE)**2
EAST_STEP = MERCATOR_STEP * math.cos(CENTER_LATITUDE) / math.sqrt(D)
NORTH_STEP = MERCATOR_STEP * math.cos(CENTER_LATITUDE) * (1 - E2) / D**1.5
BASE_LENGTH = 230.363
BASE_NORTH_BEARING = -3.9 / 60  # degrees, Dash mean casing orientation

# Here x counts south and y west on the 2022 image mosaic rotated 90 degrees CCW.
# Values are hand picks of visible extents, not surveyed locations of the features.
MAP = {
    "roundabout_sw": (695, 456, 3),
    "pit_north_center": (407, 210, 4),
    "pit_south_center": (526, 210, 4),
    "temple_court_center": (342, 178, 6),
    "road_nw_bend": (344, 480, 8),
    "road_sw_bend": (620, 482, 8),
    "north_road_fork": (252, 391, 9),
    "casing_ne_proxy": (353, 244, 8),
    "casing_se_proxy": (576, 244, 8),
    "casing_nw_proxy": (353, 466, 8),
    "casing_sw_proxy": (576, 466, 8),
}
FEATURES = {
    "roundabout_sw": "Center of circular traffic island southwest of the pyramid.",
    "pit_north_center": "Midpoint of the northerly of two narrow surface outlines parallel to the east face.",
    "pit_south_center": "Midpoint of the southerly of the same two eastern surface outlines.",
    "temple_court_center": "Center of visible square eastern temple courtyard; shadows and brightness add ambiguity.",
    "road_nw_bend": "Center of the arc where the west-side road bends near the northwest corner.",
    "road_sw_bend": "Center of the arc where the west-side road bends near the southwest corner.",
    "north_road_fork": "Northern approach road fork visible outside the pyramid shadow.",
}

# Tuple entries are (published x, published y, indicative pixel pick scatter).
# The uncertainty is an input to sensitivity tests, not an error bar from the authors.
EXTERNAL_TIES = {
    29: {
        "roundabout_sw": (270, 334, 9),
        "pit_north_center": (783, 808, 10),
        "pit_south_center": (535, 777, 10),
        "temple_court_center": (930, 883, 15),
        "road_nw_bend": (1030, 390, 20),
        "road_sw_bend": (439, 329, 18),
    },
    31: {
        "roundabout_sw": (1250, 685, 10),
        "temple_court_center": (385, 353, 15),
        "road_nw_bend": (450, 843, 18),
        "road_sw_bend": (1101, 763, 16),
    },
    23: {
        "pit_north_center": (483, 231, 11),
        "pit_south_center": (708, 203, 11),
        "temple_court_center": (324, 196, 14),
        "road_sw_bend": (990, 686, 20),
        "north_road_fork": (172, 584, 19),
    },
}
CORNER_TIES = {
    29: {
        "casing_ne_proxy": (899, 782, 30),
        "casing_se_proxy": (447, 730, 28),
        "casing_nw_proxy": (973, 415, 30),
        "casing_sw_proxy": (526, 353, 25),
    },
    31: {
        "casing_ne_proxy": (428, 464, 26),
        "casing_se_proxy": (910, 385, 30),
        "casing_nw_proxy": (486, 803, 22),
        "casing_sw_proxy": (1004, 733, 24),
    },
    38: {
        "casing_ne_proxy": (487, 110, 28),
        "casing_se_proxy": (1095, 279, 32),
        "casing_nw_proxy": (281, 702, 30),
        "casing_sw_proxy": (891, 872, 42),
    },
}
LINES = {29: (29, 30, 32, 36), 31: (31, 33, 34, 35), 23: (), 38: (38,)}

# Compare two independently picked boundaries in 38a: the south perimeter
# row extending east-west, and a straight east-side boundary parallel to N-S.
DIRECTION_TEST_38 = {
    "south_perimeter_row_eastward_xy": [[936, 845], [1111, 342]],
    "east_perimeter_edge_southward_xy": [[526, 101], [1088, 256]],
}


def mosaic_xy(rotated_xy):
    """Undo CCW rotation of the north-up tile mosaic (zero-based pixel centers)."""
    x, y = np.asarray(rotated_xy).T
    return np.column_stack((MOSAIC_PIXELS - 1 - y, x))


def lat_lon(rotated_xy):
    x, y = (mosaic_xy(rotated_xy) + [TILE_COLUMN * TILE_PIXELS + .5, TILE_ROW * TILE_PIXELS + .5]).T
    world = TILE_PIXELS * 2**ZOOM
    return np.column_stack((np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * y / world)))), x / world * 360 - 180))


def ground_en(rotated_xy):
    x, y = (np.asarray(rotated_xy) - [464.5, 355.]).T
    return np.column_stack((-y * EAST_STEP, -x * NORTH_STEP))


def surveyed_corners(keys):
    radius = BASE_LENGTH / 2
    phi = math.radians(BASE_NORTH_BEARING)
    unit_e = np.array((math.cos(phi), -math.sin(phi)))
    unit_n = np.array((math.sin(phi), math.cos(phi)))
    world = []
    for name in keys:
        quadrant = name.split("_")[1]
        east = unit_e if quadrant[1] == "e" else -unit_e
        north = unit_n if quadrant[0] == "n" else -unit_n
        world.append(radius * (east + north))
    return np.asarray(world)


def affine(src, dst):
    return np.linalg.lstsq(np.column_stack((src, np.ones(len(src)))), dst, rcond=None)[0]


def to_ground(xy, model):
    xy = np.asarray(xy)
    return np.einsum("ij,jk->ik", xy - model[2], np.linalg.inv(model[:2]))


def bearing(vec):
    east, north = np.asarray(vec).T
    return np.degrees(np.arctan2(east, north)) % 360


def line_stats(points, model):
    u, v = to_ground(points, model)
    en = v - u
    angle = float(bearing(en))
    return {
        "projected_length_m": round(float(np.linalg.norm(en)), 2),
        "axis_bearing_deg_true_north_mod_180": round(angle % 180, 2),
        "bearing_deg_in_printed_endpoint_order": round(angle, 2),
        "endpoint_difference_EN_m": en.round(2).tolist(),
        "ground_equivalent_endpoint_EN_m_relative_to_local_origin": np.vstack((u, v)).round(2).tolist(),
    }


def max_control_error(sar, world, model):
    return np.linalg.norm(to_ground(sar, model) - world, axis=1)


def supported_shape(points):
    singular_values = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    # Three nearly collinear points cannot independently constrain two directions.
    return singular_values[-1] >= 35 and singular_values[0] / singular_values[-1] < 8


def inputs(ties, surveyed=False):
    keys = list(ties)
    raw = np.array(list(ties.values()), dtype=float)
    refs = np.array([MAP[k] for k in keys], dtype=float)
    world = surveyed_corners(keys) if surveyed else ground_en(refs[:, :2])
    world_noise = np.zeros(len(keys)) if surveyed else refs[:, 2] * max(EAST_STEP, NORTH_STEP)
    return keys, raw[:, :2], raw[:, 2], world, world_noise


def validate_model(ties, surveyed=False):
    keys, sar, _, world, _ = inputs(ties, surveyed)
    model = affine(world, sar)
    if not supported_shape(world):
        raise ValueError("Need noncollinear ground references")
    holdout = {}
    for i in range(len(keys)):
        mask = np.arange(len(keys)) != i
        if not supported_shape(world[mask]):
            holdout[keys[i]] = None
        else:
            q = affine(world[mask], sar[mask])
            holdout[keys[i]] = round(float(max_control_error(sar[i:i+1], world[i:i+1], q)[0]), 2)
    error = max_control_error(sar, world, model)
    linear_inverse = np.linalg.inv(model[:2])
    screen_north = model[1]
    return model, {
        "ground_EN_with_constant_to_embedded_plate_xy": model.round(8).tolist(),
        "local_x_and_y_pixel_scale_m_on_this_assumption": np.linalg.norm(linear_inverse, axis=1).round(4).tolist(),
        "north_screen_angle_deg_clockwise_from_right": round(float(np.degrees(np.arctan2(screen_north[1], screen_north[0])) % 360), 2),
        "in_sample_rms_m": round(float(np.sqrt(np.mean(error**2))), 2),
        "leave_one_control_out_prediction_error_m": holdout,
        "controls": [
            {
                "name": k,
                "landmark": FEATURES.get(k, "Approximate ground intersection of two base edges. Identity and location obscured by radar scattering/shadow."),
                "optical_rotated_xy": [*MAP[k][:2]],
                "optical_north_up_mosaic_xy": mosaic_xy([MAP[k][:2]])[0].tolist(),
                "optical_lat_lon_deg": lat_lon([MAP[k][:2]])[0].round(8).tolist(),
                "used_local_ground_EN_m": world[i].round(3).tolist(),
                "raster_xy": list(ties[k][:2]),
                "tested_pick_scatter_image_px": [MAP[k][2], ties[k][2]],
                "in_sample_error_m": round(float(error[i]), 2),
            }
            for i, k in enumerate(keys)
        ],
        "strength": "footprint hypothesis only" if surveyed else "external surface matching",
    }


def scenario_models(ties, surveyed, rng, count=2000):
    _, sar, s_noise, world, w_noise = inputs(ties, surveyed)
    for _ in range(count):
        target = sar + rng.normal(size=sar.shape) * s_noise[:, None]
        ref = world + rng.normal(size=world.shape) * w_noise[:, None]
        if supported_shape(ref):
            yield affine(ref, target)


def sensitivity(points, models, center_bearing):
    results = [line_stats(points, model) for model in models]
    angles = np.array([a["axis_bearing_deg_true_north_mod_180"] for a in results])
    lengths = np.array([a["projected_length_m"] for a in results])
    angle_change = (angles - center_bearing + 90) % 180 - 90
    return {
        "scenarios": len(results),
        "bearing_shift_deg_p05_p95_around_primary": np.percentile(angle_change, [5, 95]).round(2).tolist(),
        "projected_length_m_p05_p95": np.percentile(lengths, [5, 95]).round(2).tolist(),
    }


def axial_separation(line, axis, model):
    u = np.diff(to_ground(line, model), axis=0)[0]
    v = np.diff(to_ground(axis, model), axis=0)[0]
    return round(float(np.degrees(np.arccos(np.clip(abs(np.sum(u * v)) / (np.linalg.norm(u) * np.linalg.norm(v)), 0, 1)))), 2)


def run(trace_path, destination):
    trace = json.loads(trace_path.read_text())
    rng = np.random.default_rng(20261213)
    panels, results = {}, {}
    for ref, fids in LINES.items():
        primary_ties = EXTERNAL_TIES.get(ref, CORNER_TIES.get(ref))
        primary_surveyed = ref == 38
        main, review = validate_model(primary_ties, primary_surveyed)
        panels[str(ref)] = {"primary": review}
        alternative = None
        if ref in CORNER_TIES and not primary_surveyed:
            alternative, check = validate_model(CORNER_TIES[ref], surveyed=True)
            panels[str(ref)]["alternative_footprint_proxy_check"] = check
        trials = list(scenario_models(primary_ties, primary_surveyed, rng)) if fids else []
        tests = list(scenario_models(CORNER_TIES[ref], True, rng)) if alternative is not None else []
        for number in fids:
            row = trace["figures"][str(number)]
            if row["reference_figure"] != ref:
                raise ValueError("Unexpected reference plate")
            endpoints = row["reference_plate"]["endpoints_xy"]
            result = line_stats(endpoints, main)
            result.update({
                "reference_figure": ref,
                "published_reference_plate_endpoints_xy": endpoints,
                "source_xref": row["source"]["xref"],
                "table_5": row["table5"],
                "pick_jitter_sensitivity": sensitivity(endpoints, trials, result["axis_bearing_deg_true_north_mod_180"]),
            })
            if alternative is not None:
                result["footprint_proxy_check"] = line_stats(endpoints, alternative)
                result["footprint_pick_jitter_sensitivity"] = sensitivity(endpoints, tests, result["axis_bearing_deg_true_north_mod_180"])
            if ref == 38:
                result["axial_angle_to_east_west_wall_stripe_deg"] = axial_separation(
                    endpoints, DIRECTION_TEST_38["south_perimeter_row_eastward_xy"], main)
                result["axial_angle_to_north_south_boundary_deg"] = axial_separation(
                    endpoints, DIRECTION_TEST_38["east_perimeter_edge_southward_xy"], main)
                result["status"] = "Direction supported by two exterior stripes. Length is a footprint-scaling estimate with no independent local cross-check."
            results[str(number)] = result

    angle_pairs = {}
    for i, k in [(29, 30), (31, 32), (33, 34), (30, 38)]:
        a = results[str(i)]["axis_bearing_deg_true_north_mod_180"]
        b = results[str(k)]["axis_bearing_deg_true_north_mod_180"]
        angle_pairs[f"{i}a_{k}a"] = round(abs((a - b + 90) % 180 - 90), 2)

    document = {
        "source": {
            "paper": DOI,
            "journal_pdf_sha256": trace["source"]["pdf_sha256"],
            "trace_json_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            "trace_input": trace_path.name,
            "optical_reference": WAYBACK,
            "optical_mosaic_jpeg_sha256": "7b097f275a5dd33af009a6991b13aef0b4f924bdde0421a670515bb154314e3e",
            "url_template": TILE_BASE + "/{row}/{col}",
            "tiles": {"zoom": ZOOM, "min_col": TILE_COLUMN, "max_col": TILE_COLUMN + 2, "min_row": TILE_ROW, "max_row": TILE_ROW + 2, "per_tile_pixels": TILE_PIXELS},
            "optical_release": "2022-06-29, release of basemap, individual image acquisition date not confirmed",
            "secondary_optical": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer",
            "ground_footprint_survey": BASE_SURVEY,
            "rounded_optical_footprint_side_check_EN_m": [round(222 * EAST_STEP, 2), round(223 * NORTH_STEP, 2)],
            "survey_mean_horizontal_base_side_m": BASE_LENGTH,
            "east_field_plan": HARVARD,
        },
        "reference_frame": {
            "optical_rotated_origin_description": "Local 768 x 768 mosaic of fixed Wayback tiles, rotated CCW 90 degrees. +x south and +y west.",
            "published_raster_origin": "0-based embedded PDF plate pixels, x right, y down.",
            "mosaic_mercator_m_per_pixel": MERCATOR_STEP,
            "local_m_per_optical_image_pixel_east_north": [EAST_STEP, NORTH_STEP],
            "local_origin": "Approximate base center, x=464.5 south and y=355 west in the rotated optical mosaic. On surveyed-corner models the numerical origin is the center of the idealized footprint.",
            "axis_bearings": "Axial compass bearings modulo 180 degrees. North-south lies near 0/180, east-west near 90. The painted lines have no survey direction of travel.",
        },
        "groups": panels,
        "figure38_external_direction_test_plate_pixels": DIRECTION_TEST_38,
        "results": results,
        "axial_ground_separations_deg": angle_pairs,
        "limitations": [
            "Ground positions are inferred from externally recognizable plan features, never from any right panel, tomogram, bright underground trace or scene metadata.",
            "SAR slant-range/radar layover, shadow and render resampling mean the line's ground-equivalent projection is conditional. An affine approximation can support predominant orientation and an order-of-magnitude length. It does not recover the physical length or sampling of the applied tomographic investigation line.",
            "The printed left axes contain no scene indices. These fitted local scales apply only to the left PDF rasters. They do not calibrate the printed right axes or any depth coordinate.",
            "Corner proxies are manual approximate visible surface intersections. The survey sets their spacing, not a demonstrated identity between every radiometric corner and original casing. The 38a fit is footprint-constrained. Its tiny fitting residual is not an independent accuracy check.",
            "Sensitivity ranges use the listed illustrative pick scatter (two thousand locally re-fit models), not a probabilistic survey claim. They do not cover arbitrary cross-panel misidentification or radar systematic distortion.",
            "An unavailable leave-one-out error means the remaining controls did not sufficiently span two ground axes. This matters particularly for the western-looking family, whose eastern temple control supplies leverage.",
        ],
    }
    destination.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=TRACE_DATA)
    parser.add_argument("--output", type=Path, default=HERE / "khufu_ground.json")
    options = parser.parse_args()
    run(options.input, options.output)
