#!/usr/bin/env python3
"""Independent, lightweight solid-angle and path checks for Alvarez Figs. 11-12.

The positional input is the transcription of public Figs. 8-11. The optional
JSON contains the fixed, published middle-stack registration coordinates.
No project code is imported. Source pages and assumptions are in source_ledger.md.
"""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path


APP = (15.5, 4.0, 0.0)
SIDE = 215.3
TOP = 136.4
BATTER = 1 / math.tan(math.radians(53 + 10 / 60))
POWER = 2.1
CONTROL_SCALE = 1.0019204223474762


def sightline(theta, phi):
    theta, phi = map(math.radians, (theta, phi))
    return -math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi)


def direction(east, north, rise):
    return {
        "theta": math.degrees(math.atan2(math.hypot(east, rise), north)),
        "phi": math.degrees(math.atan2(rise, -east)),
        "azimuth": math.degrees(math.atan2(east, north)) % 360,
        "zenith": math.degrees(math.atan2(math.hypot(east, north), rise)),
    }


def elevation_ray(azimuth, elevation):
    azimuth, elevation = map(math.radians, (azimuth, elevation))
    return (math.sin(azimuth) * math.cos(elevation),
            math.cos(azimuth) * math.cos(elevation), math.sin(elevation))


def rock_segment(origin, ray, center=(0.0, 0.0, 0.0), side=SIDE, top=TOP, batter=BATTER,
                 allow_below_base=False):
    """Clip a ray by the four sloping faces and by the flat top and base.

    The base is treated as open to underlying bedrock for Khafre rays below
    grade. For the foreground oblique examples use this as an ideal extension.
    """
    e, n, z = (a - b for a, b in zip(origin, center))
    ue, un, uz = ray
    lo = 0.0 if allow_below_base else max(0.0, -z / uz)
    hi = (top - z) / uz
    for position, component in ((e, ue), (n, un)):
        for sign in (-1, 1):
            rate = sign * component + batter * uz
            room = side / 2 - sign * position - batter * z
            if rate > 0:
                hi = min(hi, room / rate)
            elif rate < 0:
                lo = max(lo, room / rate)
            elif room < 0:
                return 0.0
    return max(0.0, hi - lo)


def dense(extra_stone, rock):
    return 1 - (1 + extra_stone / rock) ** (-POWER)


def air(air_length, solid_length):
    return (1 - air_length / solid_length) ** (-POWER) - 1


def vintage_aperture(ray):
    e, n, z = ray
    ew, ns = abs(e / z), abs(n / z)
    width_e = min(6 - ew, 7.5 - 5 * ew)
    width_n = 6 - 5 * ns
    return z * max(0.0, width_e) * max(0.0, width_n) * 0.3048 ** 2


def chamber_ray_upper_bound():
    # Extremal side slopes occur at projected corners of an axis-aligned box.
    # Thus the shortest vertical stone path over the whole angular footprint
    # occurs for a corner ray. Use the full room height to bound every chord.
    dims = (10.47, 5.24, 5.84)
    models = []
    for north, anchor in product((0.0, 2.0), ("center", "floor")):
        height = dims[2]
        center_up = 40.0 + (height / 2 if anchor == "floor" else 0.0)
        corners = product(
            (-dims[0] / 2, dims[0] / 2),
            (north - dims[1] / 2, north + dims[1] / 2),
            (center_up - height / 2, center_up + height / 2),
        )
        paths = []
        for e, n, z in corners:
            norm = math.sqrt((e - APP[0]) ** 2 + (n - APP[1]) ** 2 + (z - APP[2]) ** 2)
            ray = ((e - APP[0]) / norm, (n - APP[1]) / norm, (z - APP[2]) / norm)
            paths.append(rock_segment(APP, ray) * ray[2])
        models.append({
            "north_m": north, "anchor": anchor, "min_vertical_rock_path_m": min(paths),
            "upper_bound_on_deficit_any_ray": dense(height, min(paths)),
        })
    return models


def control(data):
    with data.open(newline="") as file:
        patches = [
            row for row in csv.DictReader(file)
            if 14 <= int(row["row"]) <= 16 and 5 <= int(row["col"]) <= 9
        ]
    entries = []
    for item in patches:
        row, col = (int(item[key]) for key in ("row", "col"))
        baseline, observed = (int(item[key]) for key in ("predicted", "observed"))
        theta, phi = 46.5 + 3 * row, 46.5 + 3 * col
        ray = sightline(theta, phi)
        vertical_length = rock_segment(APP, ray) * ray[2]
        dense_count = int(item["chamber_illustration"])

        def inferred_fraction(rounded_z):
            changed = (math.sqrt(rounded_z ** 2 + 4 * observed) - rounded_z) ** 2 / 4
            return 1 - changed / (CONTROL_SCALE * baseline)

        fractions = [inferred_fraction(dense_count + delta) for delta in (-0.5, 0, 0.5)]
        inferred_length = [vertical_length * ((1 - frac) ** (-1 / POWER) - 1)
                           for frac in fractions]
        entries.append({
            "row_col": [row, col], "theta_phi_deg": [theta, phi], "vertical_path_m": vertical_length,
            "observed": observed, "baseline": baseline, "printed_figure11": dense_count,
            "dense_fraction_rounding_low_mid_high": fractions,
            "vertical_stone_equivalent_rounding_low_mid_high_m": inferred_length,
            "predicted_max_5_84_m_at_bin_center": dense(5.84, vertical_length),
            "simple_geometric_aperture_m2": vintage_aperture(ray),
            "fitted_north_multiplier": 1 + 0.15 * ray[1],
            "rounded_panel_difference": dense_count - int(item["printed_deviation"]),
        })
    assert len(entries) == 15

    def centroid(weights):
        theta, phi = [
            sum(w * v["theta_phi_deg"][i] for w, v in zip(weights, entries)) / sum(weights)
            for i in range(2)
        ]
        east, north, up = sightline(theta, phi)
        return {"theta_deg": theta, "phi_deg": phi,
                "at_40m_world_east_north": [APP[0] + east / up * 40, APP[1] + north / up * 40]}

    return {
        "all_patch_cells": entries,
        "rounded_panel_centroid": centroid([v["rounded_panel_difference"] for v in entries]),
        "implied_count_deficit_centroid":
            centroid([v["baseline"] * v["dense_fraction_rounding_low_mid_high"][1] for v in entries]),
        "axis_target_40m": direction(-APP[0], -APP[1], 40),
        "code_north_2_target_40m": direction(-APP[0], 2 - APP[1], 40),
        "whole_room_ray_bounds": chamber_ray_upper_bound(),
    }


def casing():
    # Approximate picks from the 300 dpi Fig. 12 crop supplied alongside this script.
    # Each row gives marker x, measured y, and aerial-survey curve y in pixels.
    picks = {
        "north_to_south": [(336, 149, 174), (361, 123, 154), (387, 107, 146),
                           (412, 136, 139), (437, 173, 134), (464, 146, 129),
                           (488, 94, 128), (514, 152, 132), (539, 160, 142)],
        "west_to_east": [(290, 545, 573), (316, 553, 567), (341, 516, 566),
                         (366, 560, 565), (392, 535, 563), (418, 569, 565),
                         (443, 568, 571), (468, 595, 586), (495, 618, 595)],
    }
    axes = {
        "north_to_south": ((198, 451, 704), ((46, 233), (907, 223)), 48.1),
        "west_to_east": ((202, 456, 710), ((50, 665), (910, 654)), 48.0),
    }
    result = {}
    for label, sample in picks.items():
        (tick_60, tick_90, tick_120), ((left, zero_left), (right, zero_right)), pixels_per_m = axes[label]
        values = []
        for x, y_muon, y_survey in sample:
            angle = 90 + 60 * (x - tick_90) / (tick_120 - tick_60)
            zero = zero_left + (zero_right - zero_left) * (x - left) / (right - left)
            values.append({
                "angle_deg": round(angle, 1),
                "muon_effective_range_change_m": round((zero - y_muon) / pixels_per_m, 2),
                "survey_extra_slant_m": round((zero - y_survey) / pixels_per_m, 2),
            })
        result[label] = values
    return result


def other_landmarks():
    # Petrie p.83, Sec.55 gives King's Chamber extents in inches.
    kings_center = ((305.1 - 107.7) / 2 * 0.0254, -(330.6 + 537.0) / 2 * 0.0254,
                    (1692.55 + 1922.65) / 2 * 0.0254)
    kings_copy = direction(*(pos - det for pos, det in zip(kings_center, APP)))

    # An illustrative later west pose. The active-plane height was not reported.
    # Use both a corner and a ridge roof height for the near-horizontal ray.
    west = []
    for elevation in (20, 35, 45):
        ray = elevation_ray(270, elevation)
        exit_distance = rock_segment((15.2, 4.4, -2.15), ray, allow_below_base=True)
        chords = [min((15.2 - 1.19) / abs(ray[0]), (roof - 1.4) / ray[2])
                  for roof in (5.24, 6.84)]
        west.append({
            "elevation_deg": elevation, "west_air_chord_m_with_wall_to_ridge_roof": chords,
            "uniform_pyramid_exit_distance_m": exit_distance,
            "illustrative_air_excess_range": [air(chord, exit_distance) for chord in chords],
        })

    khufu_center = (13165.8 * 0.0254, 13931.6 * 0.0254, -10.0)
    bearing = direction(khufu_center[0] - APP[0], khufu_center[1] - APP[1], 1)["azimuth"]
    northeast = []
    for elevation in (5, 8, 10, 12, 15):
        ray = elevation_ray(bearing, elevation)
        foreground = rock_segment(APP, ray)
        shadow = rock_segment(APP, ray, center=khufu_center, side=230.35, top=138.5,
                              batter=1 / math.tan(math.radians(51 + 52 / 60)))
        northeast.append({
            "elevation_deg": elevation, "bearing_deg": bearing,
            "foreground_khafre_rock_m": foreground, "added_khufu_rock_m": shadow,
            "idealized_shadow_fractional_loss": dense(shadow, foreground),
        })
    return {"khufu_room_center_local_e_n_height_m": kings_center,
            "king_room_if_transplanted_to_same_relative_khafre_position": kings_copy,
            "west_phase_ii_chord_scenarios": west, "northeast_phase_ii_shadow_scenarios": northeast}


def clipped_stack(report):
    result = {}
    for name, case in report["cases"].items():
        low, high, bottom, top = case["box"]
        e, n = ((y + x) / 2 for x, y in zip(low, high))
        rise = (bottom + top) / 2
        aimed = direction(e - APP[0], n - APP[1], rise)
        rec = []
        for label, ray in (("vertical", (0.0, 0.0, 1.0)),
                           ("box_center", sightline(aimed["theta"], aimed["phi"]))):
            enter, depart = 0.0, math.inf
            for x, lo, hi, component in zip(APP, low, high, ray):
                rate = component / ray[2]
                if rate == 0:
                    if not lo <= x <= hi:
                        depart = 0.0
                    continue
                near, far = sorted(((lo - x) / rate, (hi - x) / rate))
                enter, depart = max(enter, near), min(depart, far)
            traversed = [max(0.0, min(hi, depart) - max(lo, enter)) for lo, hi in case["layers"]]
            solid_vertical = rock_segment(APP, ray) * ray[2]
            rec.append({"ray": label, "per_layer_vertical_air_m": traversed,
                        "total_vertical_air_m": sum(traversed), "vertical_rock_m": solid_vertical,
                        "vintage_fractional_excess": air(sum(traversed), solid_vertical)})
        result[name] = rec
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcription", type=Path)
    parser.add_argument("--registered", type=Path, help="Independent middle-stack geometry and results")
    args = parser.parse_args()
    result = {"fig11_40m_simulation": control(args.transcription),
              "fig12_digitized_examples": casing(), "geometric_landmarks": other_landmarks()}
    if args.registered:
        result["registered_middle_stack_rays"] = clipped_stack(json.loads(args.registered.read_text()))
    assert math.isclose(rock_segment(APP, (0.0, 0.0, 1.0)), (SIDE / 2 - APP[0]) / BATTER)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
