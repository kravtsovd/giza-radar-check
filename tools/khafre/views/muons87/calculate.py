"""Geometry of reported down-going muography stations in Khafre.

Run with python3. Results use the historic base datum, not GPS elevations.
The calculation determines ray access only. It does not model detection power.
"""

import json
from math import atan2, degrees, hypot, radians, tan


# Alvarez et al. (1970), pp. 834 and 839; Legon (1989), Table II, pp. 30-32.
BASE_HALF_WIDTH_M = 107.65
BELZONI_FLOOR_Z_M = -3.55
LOWER_CHAMBER_FLOOR_Z_M = -15.34
LOWER_PASSAGE_B_TO_E_FLOOR_Z_M = -12.90
LOWER_PASSAGE_E_SOUTH_OF_NORTH_BASE_M = 38.90
ALVAREZ_NORTH_M = 4.0
ALVAREZ_EAST_M = (13.5, 15.5, 15.6)
ALVAREZ_SEARCH_HALF_ANGLE_DEG = 35


def round_number(value):
    return round(value, 3)


def minimum_cone_entry_rise(horizontal_distance, half_angle_degrees):
    return horizontal_distance / tan(radians(half_angle_degrees))


def maximum_elevation(target_z, floor_z, minimum_horizontal_distance):
    rise = target_z - floor_z
    if rise <= 0:
        return None
    return round_number(degrees(atan2(rise, minimum_horizontal_distance)))


def main():
    lower_station_north_min = BASE_HALF_WIDTH_M - LOWER_PASSAGE_E_SOUTH_OF_NORTH_BASE_M
    alvarez_origin = []
    for east_m in ALVAREZ_EAST_M:
        distance = hypot(east_m, ALVAREZ_NORTH_M)
        rise = minimum_cone_entry_rise(distance, ALVAREZ_SEARCH_HALF_ANGLE_DEG)
        alvarez_origin.append({
            "detector_east_m": east_m,
            "detector_north_m": ALVAREZ_NORTH_M,
            "horizontal_distance_to_base_center_m": round_number(distance),
            "minimum_rise_above_effective_detector_for_base_axis_m": round_number(rise),
            "lowest_cone_entry_z_on_base_axis_if_detector_at_floor_m": round_number(BELZONI_FLOOR_Z_M + rise),
        })

    output = {
        "datum": "Legon's historical base. Positive z is above base.",
        "visibility_rule": "Backtrack the incoming down-going muon from detector to sky. Its z can only increase.",
        "minimum_z_m_at_known_installation_sites_using_floor_as_lower_bound": {
            "Belzoni_chamber": BELZONI_FLOOR_Z_M,
            "north_lower_subsidiary_chamber": LOWER_CHAMBER_FLOOR_Z_M,
            "lower_passage_B_to_E_reference_if_plate_in_that_segment": LOWER_PASSAGE_B_TO_E_FLOOR_Z_M,
        },
        "alvarez_cone": {
            "exact_search_half_angle_deg_reported": ALVAREZ_SEARCH_HALF_ANGLE_DEG,
            "center_axis_first_crossing_point_apparatus": alvarez_origin,
            "floor_optimistic_cone_radius_m_by_base_z": [
                {"z_m": z, "radius_m": round_number((z - BELZONI_FLOOR_Z_M) * tan(radians(ALVAREZ_SEARCH_HALF_ANGLE_DEG)))}
                for z in (0, 5, 10, 20, 40)
            ],
        },
        "north_subsidiary_chamber": {
            "conservative_north_offset_lower_bound_m": round_number(lower_station_north_min),
            "floor_optimistic_max_sky_ray_elevation_above_horizon_at_base_center_deg": [
                {
                    "target_z_m": z,
                    "max_elevation_deg": maximum_elevation(z, LOWER_CHAMBER_FLOOR_Z_M, lower_station_north_min),
                }
                for z in (0, -5, -10, -12, -15, -16, -648, -2000)
            ],
            "assumptions": "The roomy B-E corridor envelope is used to give the subsidiary station the closest possible north offset. The plate is assumed at floor height and lateral offset is zero to maximize elevation. Its actual height and east offset would make this angle smaller. Below-floor points have no such incoming ray.",
        },
        "reported_nagoya_aggregate": {
            "approx_exposure_m2_day": 2.25 * 300,
            "approx_recorded_tracks_per_second_all_directions": round_number(70_000_000 / (300 * 86400)),
            "warning": "Overall recorded track rate is not counts per direction or sensitivity to a void.",
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
