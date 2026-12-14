"""Reproduce the comparison without network access or image-processing dependencies."""

import argparse
from json import dumps, loads
from math import floor as round_down, pi
from pathlib import Path
from statistics import mean

# floor slabs and wall bases have different datums in the published surveys.
HERE = Path(__file__).resolve().parent
INCH_M = 0.0254


def m(inches):
    return round(inches * INCH_M, 6)


def m_range(inches, datum=0):
    return [m(z - datum) for z in inches]


def z_range(local_edges, floor_z):
    return [local_edges[0] + floor_z[0], local_edges[-1] + floor_z[-1]]


def calculate(raw):
    pet = raw["petrie"]
    smyth = raw["smyth"]
    claims = raw["malanga"]
    pr = raw["perring"]
    mr = raw["maragioglio_rinaldi"]
    floor = pet["room_entrance_floor_in"]
    floor_z = pet["actual_room_floor_in_above_pavement"]
    base_z = pet["granite_wall_base_in_above_pavement"]
    roof_z = pet["room_ceiling_underside_in_above_pavement"]
    air_m = claims["napoli_air_height_m"]
    water_hyp_m = claims["cirie_coffer_height_m"]
    width_m, length_m = claims["napoli_horizontal_dimensions_m"]
    ideal_height_m = claims["cirie_chamber_height_m"]
    exact_pi_height = pi**3 / width_m
    exact_pi_rim = pi / 3
    water_z = [z - air_m / INCH_M for z in roof_z]
    nominal_water_m = m(mean(water_z) - floor)
    nominal_clearance_m = m(mean(roof_z) - floor)
    speed_m_s = 1130 * 0.3048

    local_edges_in = {
        "north_sill": smyth["north_sill_in_west_and_east"],
        "north_crown": [smyth["north_crown_in"]] * 2,
        "south_sill": [smyth["south_sill_in"]] * 2,
        "south_damaged_mouth_crown": [smyth["south_damaged_mouth_crown_in"]] * 2,
        "south_inner_crown_drawn_by_maragioglio_rinaldi": [
            (mr["south_sill_m"] + mr["south_inner_section_height_drawn_m"]) / INCH_M
        ] * 2,
        "intact_coffer_rim_if_level_on_floor": [pet["coffer_outer_height_in"]] * 2,
        "coffer_lid_rebate_if_level_on_floor": [
            pet["coffer_outer_height_in"] - pet["coffer_lid_rebate_depth_in"]
        ] * 2,
    }

    edges = {}
    for key, local in local_edges_in.items():
        bounds = z_range(local, floor_z)
        edges[key] = {
            "m_relative_to_local_support": m_range(local),
            "possible_elevation_in_above_pavement": [round(z, 4) for z in bounds],
            "possible_m_relative_to_petrie_floor_1692p8_in": m_range(bounds, floor),
            "nominal_surface_minus_feature_if_local_floor_equals_1692p8_in_m": [
                round(nominal_water_m - z, 6) for z in reversed(m_range(local))
            ],
            "overlap_with_water_plane_elevation_ignoring_instrument_uncertainty": (
                max(bounds[0], water_z[0]) <= min(bounds[-1], water_z[-1])
            ),
        }

    report = {
        "architectural_datums": {
            "floor_relief_m": m(floor_z[1] - floor_z[0]),
            "roof_relief_m": m(roof_z[1] - roof_z[0]),
            "main_ceiling_from_entrance_floor_reference_nominal_m": m(mean(roof_z) - floor),
            "main_ceiling_from_entrance_floor_reference_full_roof_range_m": m_range(roof_z, floor),
            "main_ceiling_from_actual_floors_cross_extrema_m": [
                m(roof_z[0] - floor_z[1]), m(roof_z[1] - floor_z[0])
            ],
            "wall_base_below_floor_reference_m": [m(floor - z) for z in reversed(base_z)],
            "main_ceiling_from_wall_base_petrie_course_height_nominal_m": m(pet["wall_height_in"]),
            "main_ceiling_from_wall_base_cross_extrema_m": [
                m(roof_z[0] - base_z[1]), m(roof_z[1] - base_z[0])
            ],
            "actual_floor_clear_height_independent_smyth_m": m_range(smyth["clear_heights_in"]),
            "actual_floor_clear_height_smyth_reported_mean_m": m(smyth["reported_mean_clear_height_in"]),
            "actual_floor_clear_height_perring_rounded_m": m(pr["ceiling_height_in"]),
            "cirie_minus_petrie_floor_clear_height_nominal_m": round(ideal_height_m - m(mean(roof_z) - floor), 6),
            "cirie_minus_petrie_wall_height_nominal_m": round(ideal_height_m - m(pet["wall_height_in"]), 6),
            "implied_zero_for_cirie_vertical_dimension_in_above_pavement": [
                round(z - ideal_height_m / INCH_M, 4) for z in roof_z
            ],
        },
        "reading_napoli_by_cirie": {
            "exact_pi_cubed_divided_by_5p234_m": round(exact_pi_height, 9),
            "exact_pi_over_3_m": round(exact_pi_rim, 9),
            "difference_exact_formula_m": round(exact_pi_height - exact_pi_rim, 9),
            "difference_displayed_numbers_m": round(ideal_height_m - water_hyp_m, 6),
            "difference_using_page15_max_fill_m": round(ideal_height_m - claims["cirie_maximum_water_m"], 6),
            "air_if_1p047m_above_petrie_actual_floor_nominal_m": round(m(mean(roof_z) - floor) - water_hyp_m, 6),
            "air_if_1p047m_above_petrie_wall_base_nominal_m": round(m(pet["wall_height_in"]) - water_hyp_m, 6),
            "air_if_1p047m_above_petrie_actual_floor_full_roof_range_m": [
                round(m(z - floor) - water_hyp_m, 6) for z in roof_z
            ],
            "air_if_1p047m_above_smyth_floor_mean_m": round(m(smyth["reported_mean_clear_height_in"]) - water_hyp_m, 6),
        },
        "actual_water_elevation_implied_by_4p877_m_air": {
            "computed_in_above_pavement": [round(z, 5) for z in water_z],
            "m_above_entrance_floor_reference_roof_midpoint": nominal_water_m,
            "m_above_entrance_floor_reference_roof_range": m_range(water_z, floor),
            "m_above_entrance_floor_reference_add_petrie_roof_0p6_in_envelope": m_range(
                [water_z[0] - pet["absolute_elevation_reported_plusminus_in"],
                 water_z[1] + pet["absolute_elevation_reported_plusminus_in"]], floor
            ),
            "m_above_all_local_floors_cross_extrema": [
                m(water_z[0] - floor_z[1]), m(water_z[1] - floor_z[0])
            ],
            "m_above_wall_base_cross_extrema": [
                m(water_z[0] - base_z[1]), m(water_z[1] - base_z[0])
            ],
            "m_above_wall_base_petrie_nominal_course_height": round(m(pet["wall_height_in"]) - air_m, 6),
            "m_above_smyth_floor_reference_mean_clear_height": round(m(smyth["reported_mean_clear_height_in"]) - air_m, 6),
        },
        "edge_comparison": edges,
        "alternative_shaft_centers": {
            "smyth_north_actual_mouth_midheight_m": m(mean([smyth["north_crown_in"], mean(smyth["north_sill_in_west_and_east"])])),
            "mr_south_drawn_throat_midheight_m": mr["south_sill_m"] + mr["south_inner_section_height_drawn_m"] / 2,
            "miatello_mr_midpoints_difference_from_1p047m_mm": [
                round(1000 * (water_hyp_m - edge), 1)
                for edge in raw["miatello"]["shaft_center_from_floor_m_south_north"]
            ],
        },
        "open_passage": {
            "route_threshold_estimate_m_above_entrance_reference_east_and_west_step_lips": m_range(
                pet["grand_gallery_step_face_in_above_pavement_east_and_west"], floor
            ),
            "water_4p877_m_air_over_both_lips_at_roof_midpoint_m": [
                round(nominal_water_m - z, 6)
                for z in m_range(pet["grand_gallery_step_face_in_above_pavement_east_and_west"], floor)
            ],
            "room_door_threshold_m_above_entrance_floor_reference": m(pet["end_passage_floor_in"] - floor),
            "granite_leaf_sill_to_underside_m_smyth": m(smyth["granite_leaf_underside_above_passage_floor_in"]),
            "perring_king_chamber_passage_height_m": m(pr["entrance_passage_height_in"]),
            "gallery_face_to_north_end_approx_vertical_drop_m": m(
                mean(pet["grand_gallery_step_face_in_above_pavement_east_and_west"])
                - pet["top_of_ascending_passage_floor_in_above_pavement"]
            ),
        },
        "calculator_cross_check": {
            "fixed_sound_speed_m_s_in_calculator": round(speed_m_s, 6),
            "modes_at_that_speed_hz": {
                "0,1,0": round(speed_m_s / (2 * length_m), 3),
                "0,2,0": round(speed_m_s / length_m, 3),
                "1,0,0": round(speed_m_s / (2 * width_m), 3),
                "0,0,1_with_4p877m": round(speed_m_s / (2 * air_m), 3),
                "0,0,1_with_actual_floor_dry_nominal": round(speed_m_s / (2 * nominal_clearance_m), 3),
            },
            "spacing_percent_displayed_for_first_32p9_hz_row": round_down(1000 * (1 - 16.5 / 32.9)) / 10,
            "nominal_fill_above_which_first_vertical_mode_exceeds_32p9_m": round(nominal_clearance_m - width_m, 6),
        },
    }
    assert round(exact_pi_height - exact_pi_rim, 3) == air_m
    assert report["open_passage"]["water_4p877_m_air_over_both_lips_at_roof_midpoint_m"][1] > 0.9
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    # Survey readings, URLs and edition digests are in this file.
    record = loads((HERE / "zed_water_inputs.json").read_text(encoding="utf8"))
    output = calculate(record["inputs"])
    result = dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf8")
    else:
        print(result, end="")


if __name__ == '__main__':
    main()

