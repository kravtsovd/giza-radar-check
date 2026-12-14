#!/usr/bin/env python3
"""Compare the four specified points with independently surveyed sections."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT = HERE / "survey_inputs.json"
FROZEN = HERE.parent.parent / "clock/independent_plan.json"


def read_json(path):
    return json.loads(path.read_text())


def rounding(values):
    return [round(value, 4) for value in values]


def center_shift_en(origin, site):
    """WGS84 local-linear EN displacement. At 22 m, curvature is negligible."""
    a = 6378137.0
    flattening = 1 / 298.257223563
    ecc2 = flattening * (2 - flattening)
    lat = math.radians(origin[0])
    denom = math.sqrt(1 - ecc2 * math.sin(lat) ** 2)
    m = a * (1 - ecc2) / denom ** 3
    n = a / denom
    return (
        math.radians(site[1] - origin[1]) * n * math.cos(lat),
        math.radians(site[0] - origin[0]) * m,
    )


def compass_to_architecture(east, north, theta):
    return (east * math.cos(theta) + north * math.sin(theta),
            north * math.cos(theta) - east * math.sin(theta))


def interval_distance(value, interval):
    left, right = interval
    return max(left - value, value - right, 0)


def intersection(first, second):
    lo, hi = max(first[0], second[0]), min(first[1], second[1])
    return [lo, hi] if lo <= hi else None


def passage_floor(d, p1, p2):
    d1, z1 = p1
    d2, z2 = p2
    if not min(d1, d2) <= d <= max(d1, d2):
        raise ValueError("Point outside the specified measure stations")
    return z1 + (z2 - z1) * (d - d1) / (d2 - d1)


def compare_point(row, observed, half_side, half_width, origin_en, theta):
    name, e, n, z = row
    d = half_side - n
    plan_e, plan_n = compass_to_architecture(e + origin_en[0], n + origin_en[1], theta)
    nominal_compass_e, nominal_compass_n = compass_to_architecture(e, n, theta)
    stations = observed["legon_d_south_and_z_above_base_m"]
    axis = observed["first_three_axis_e_m"]
    angle_delta = math.radians(
        observed["passage_axis_west_of_true_north_deg"]
        - observed["base_axis_west_of_true_north_deg"]
    )

    if name == "kh_camera":
        floor = stations["H"][1]
        chamber_center_n = half_side - stations["I"][0]
        chamber_north_wall_n = half_side - stations["H"][0]
        chamber_south_wall_n = chamber_north_wall_n - observed["main_chamber_width_n_s_m"]
        west = observed["main_chamber_e_west_anchor_m"]
        x_range = [west, west + observed["main_chamber_length_e_w_m"]]
        n_range = [chamber_south_wall_n, chamber_north_wall_n]
        e_mid = sum(x_range) / 2
        n_mid = chamber_center_n
        z_to_roof = [observed["main_chamber_wall_height_m"], observed["main_chamber_ridge_height_m"]]
        sources = ["Legon1989", "Petrie1883", "Holscher1912", "PerringVyse1840"]
        model = "Main chamber, walls and spring line. The gable is higher than the quoted lower roof bound."
        decision = "Survey disagreement at south wall. Above floor under Legon, inside Perring plan if centered correctly."
    else:
        station_ids, width, height, slope, sources = {
            "kh_disc": (
                ("K", "L"), "upper_passage_clear_width_m",
                "upper_sloped_clear_height_m", 26 + 28 / 60,
                ["Legon1989", "Petrie1883", "Holscher1912"],
            ),
            "kh_ing_basso": (
                ("A", "B"), "lower_passage_clear_width_m",
                "lower_sloped_clear_height_m", 21 + 40 / 60,
                ["Legon1989", "PerringVyse1840", "Holscher1912", "Becker2008"],
            ),
            "kh_orizz": (
                ("G", "H"), "upper_horizontal_clear_width_m",
                "upper_horizontal_clear_height_m", 0,
                ["Legon1989", "Petrie1883", "Holscher1912"],
            ),
        }[name]
        p1, p2 = (stations[key] for key in station_ids)
        floor = passage_floor(d, p1, p2)
        e_mid = axis + d * math.tan(angle_delta)
        x_range = [e_mid - observed[width] / 2, e_mid + observed[width] / 2]
        n_range = sorted([half_side - p1[0], half_side - p2[0]])
        n_mid = n
        z_to_roof = [observed[height], observed[height] / math.cos(math.radians(slope))]
        model = "".join(station_ids)
        decision = "Below surveyed floor" if z < floor else "Above surveyed ceiling"

    roof_bounds = [floor + height for height in z_to_roof]
    search = [z - half_width, z + half_width]
    inner_z = [floor, roof_bounds[0]]
    outer_z = [floor, roof_bounds[1]]
    dx, dn = interval_distance(e, x_range), interval_distance(n, n_range)
    abs_dx = interval_distance(plan_e, x_range)
    abs_dn = interval_distance(plan_n, n_range)

    return {
        "id": name,
        "frozen_ENz_m": row[1:],
        "reference_surveys": sources,
        "legon_segment_or_chamber": model,
        "history_center_aligned_nominal": {
            "d_south_of_north_base_m": round(d, 4),
            "east_interval_m": rounding(x_range),
            "north_interval_m": rounding(n_range),
            "z_floor_m": round(floor, 4),
            "z_roof_bound_m": rounding(roof_bounds),
            "z_point_minus_floor_m": round(z - floor, 4),
            "z_point_minus_highest_roof_m": round(z - roof_bounds[1], 4),
            "z_min_translation_into_void_at_nominal_N_m": round(interval_distance(z, outer_z), 4),
            "e_min_translation_into_void_m": round(dx, 4),
            "n_min_translation_into_void_m": round(dn, 4),
            "xy_if_frozen_offsets_are_true_east_north_m": rounding([nominal_compass_e, nominal_compass_n]),
            "xy_in_void": dx == 0 and dn == 0,
            "z_in_void": interval_distance(z, inner_z) == 0,
            "frozen_z_window_m": rounding(search),
            "frozen_z_window_overlap_with_clear_height_m": (
                rounding(intersection(search, inner_z)) if intersection(search, inner_z) else None
            ),
            "frozen_z_window_miss_even_highest_roof_m": round(
                max(search[0] - outer_z[1], outer_z[0] - search[1], 0), 4
            ),
            "local_assessment": decision,
            "illustrative_inner_ENz_for_new_control_m": rounding([e_mid, n_mid, floor + z_to_roof[0] / 2])
        },
        "frozen_global_center_as_implemented": {
            "EN_in_archaeological_axes_m": rounding([plan_e, plan_n]),
            "z": "No correction asserted for the unverified ellipsoid-to-physical-base tie.",
            "miss_east_boundary_at_nominal_n_m": round(abs_dx, 4),
            "miss_north_boundary_m": round(abs_dn, 4),
            "xy_in_void": abs_dx == 0 and abs_dn == 0,
            "note": "A passage is straight in plan. East bounds use the nominal station, which affects the column by millimetres."
        }
    }


def main():
    data = read_json(INPUT)
    frozen = read_json(FROZEN)
    observed = data["observed"]
    origin = frozen["lat_lon_side_height"][:2]
    dash = observed["dash_g2_center_lat_lon"]
    corners = observed["osm_g2_corners_nw_ne_se_sw_id_lat_lon"]
    osm = [sum(row[i] for row in corners) / len(corners) for i in (1, 2)]
    origin_in_dash = center_shift_en(dash, origin)
    theta = math.radians(observed["base_axis_west_of_true_north_deg"])
    related = data["sources"]["PerringVyse1840"]["chamber_offsets_corner_reading_m"]
    perring_s = related["south_wall_n"]
    perring_w = related["west_wall_e"]
    lower_sill = observed["legon_d_south_and_z_above_base_m"]["A"]
    upper_end = observed["legon_d_south_and_z_above_base_m"]["L"]
    measured = data["sources"]["Legon1989"]["existing_sills"]
    lower_slope = math.tan(math.radians(21 + 40 / 60))
    upper_slope = math.tan(math.radians(26 + 28 / 60))
    upper_sill_d = upper_end[0] + (upper_end[1] - measured["upper_sill_z_m"]) / upper_slope
    upper_test_d = frozen["lat_lon_side_height"][2] / 2 - frozen["known"][0][2]
    lower_test_d = frozen["lat_lon_side_height"][2] / 2 - frozen["known"][1][2]
    result = {
        "as_of": data["as_of"],
        "scope": data["scope"],
        "coordinates": data["coordinates"],
        "sources_and_transcriptions": INPUT.name,
        "sha256_frozen_file": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
        "sha256_sources": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "historical_base_frame": {
            "north_edge_from_center_m": frozen["lat_lon_side_height"][2] / 2,
            "approximation": "Uses the frozen 215.30 m nominal square for station conversion. Using Petrie's 215.26246 m moves each converted boundary 0.01877 m south.",
            "cropping": "Band intersection is continuous with no radar sampling. It is a geometry check, not a read of the test outputs.",
        },
        "geographic_shift": {
            "frozen_origin_lat_lon": origin,
            "dash_petrie_base_center_lat_lon": dash,
            "osm_corner_mean_lat_lon": osm,
            "physical_base_center_relative_to_frozen_origin_EN_dash_m": rounding(
                center_shift_en(origin, dash)
            ),
            "physical_base_center_relative_to_frozen_origin_EN_osm_m": rounding(
                center_shift_en(origin, osm)
            ),
            "frozen_origin_distance_from_dash_m": round(math.hypot(*origin_in_dash), 4),
            "osm_minus_dash_EN_m": rounding(center_shift_en(dash, osm)),
            "caution": "OSM is not cadastral. Dash is known here via its published transcription, which agrees with the independently fetched OSM way to roughly 1 m.",
        },
        "points": [compare_point(row, observed, frozen["lat_lon_side_height"][2] / 2,
                                 frozen["half_width"], origin_in_dash, theta)
                   for row in frozen["known"]],
        "perring_explicit_chamber_comparison": {
            "read_as_nearest_walls": True,
            "north_interval_m": rounding([perring_s, perring_s + related["chamber_ns"]]),
            "east_interval_m": rounding([perring_w, perring_w + related["chamber_ew"]]),
            "sources": ["PerringVyse1840", "Perring1840PlatesText"],
            "caution": "Read the textual compass offsets as distances to the nearest walls, supported by the asymmetric room location independently established by Legon and Petrie. Historical center and datum are subject to survey differences."
        },
        "sill_sensitivity": {
            "sources": ["Legon1989", "PerringVyse1840", "Holscher1912"],
            "lower_floor_at_request_using_extrapolated_sill_m": round(
                lower_sill[1] - (lower_test_d - lower_sill[0]) * lower_slope, 4
            ),
            "lower_floor_at_request_using_preserved_sill_m": round(
                measured["lower_sill_z_m"]
                - (lower_test_d + measured["lower_distance_north_of_base_m"]) * lower_slope, 4
            ),
            "upper_preserved_sill_d_from_legon_line_m": round(upper_sill_d, 4),
            "upper_floor_at_request_with_perring_angle_and_elevation_m": round(
                11.4808 - (upper_test_d - upper_sill_d) * math.tan(math.radians(25 + 55 / 60)), 4
            ),
            "caution": "For the upper sensitivity, apply Perring's slope and sill elevation after assigning the sill to the inferred Legon station. This is a same-station sensitivity check, not a separately registered survey."
        },
        "limits": [
            "Historical small passage dimensions can have mm-level repeatability without mm-level certainty for a modern absolute tie.",
            "The chamber south wall differs between Perring and Legon by about 0.77 m. The locally aligned frozen point is between their alternatives. Do not claim a precise inside/outside decision in local coordinates.",
            "Perring axis E+13.3604 differs by about 0.91 m from Petrie's tied E+12.4536. Hölscher gives E+12.45; his plan uses corrected Perring and checks portions of Petrie.",
            "Alternative inclined passage heights conservatively span the reported height and its secant correction if measured normal to the floor. The larger roof bound favors overlap. The chamber gable roof bounds are the spring line and peak.",
            "Using Legon's preserved sills instead of the extrapolated ends reproduces the reconstructed internal floors to rounding. Legon gives 11.54 m at the exposed upper sill vs Perring 11.48 m. Perring's 104 ft 10 in starts at the first covering stone. Its identity with the sill station is unverified.",
            "The historical northing/height sections constrain the excavated geometry. The exact local top of rock is incompletely surveyed. Roof fill, tunnel blockage, and dispersed debris are not resolved by these envelopes.",
            "No statistical or instrumental registration confidence interval is claimed. Reported survey disagreements are sensitivity scales. The conclusion on global XY is much larger than those discrepancies."
        ]
    }
    assert list(row["id"] for row in result["points"]) == [
        "kh_disc", "kh_ing_basso", "kh_orizz", "kh_camera"
    ]
    assert not any(row["frozen_global_center_as_implemented"]["xy_in_void"]
                   for row in result["points"])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
