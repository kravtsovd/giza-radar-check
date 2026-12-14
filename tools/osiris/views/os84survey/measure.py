"""Local measurements from the input values in evidence.json."""

import json
import math
from pathlib import Path


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b))


def calculate(evidence):
    plan = evidence["castel_plan"]
    points = plan["pixels_xy"]
    metres_per_pixel = 2 / math.hypot(*subtract(*points["scale_0_to_2_m"]))
    north_x, north_y = subtract(*reversed(points["north_arrow_tail_to_tip"]))
    arrow_length = math.hypot(north_x, north_y)
    north = (north_x / arrow_length, north_y / arrow_length)
    east = (-north[1], north[0])

    def compass_offset(end, origin):
        dx, dy = subtract(end, origin)
        return [
            round(metres_per_pixel * (axis_x * dx + axis_y * dy), 2)
            for axis_x, axis_y in (east, north)
        ]

    old_lid = points["old_lid_center"]
    coffer = points["central_coffer_center"]
    cd_start, cd_end = points["section_c_to_d"]
    cd_x, cd_y = subtract(cd_end, cd_start)
    delta_x, delta_y = subtract(old_lid, cd_start)
    cd_distance = abs(cd_x * delta_y - cd_y * delta_x) / math.hypot(cd_x, cd_y)
    old_lid_dx = subtract(old_lid, coffer)
    claim = evidence["target_as_stated"]
    elevations = plan["elevations_m"]
    depth = claim["below_lid_ft"] * 0.3048
    angle = math.radians(claim["downward_dip_deg"])
    top = sum(elevations["old_lid_top"]) / 2
    bottom = sum(elevations["bas_s3"]) / 2
    target_z = top - depth
    return {
        "plan_scale_m_per_pixel": round(metres_per_pixel, 6),
        "plain_plan_old_lid_to_coffer_m": round(math.hypot(*old_lid_dx) * metres_per_pixel, 2),
        "old_lid_relative_to_coffer_E_N_m": compass_offset(old_lid, coffer),
        "old_lid_perpendicular_distance_to_section_cd_m": round(cd_distance * metres_per_pixel, 2),
        "debris_from_old_lid_E_N_m": {
            key: compass_offset(point, old_lid)
            for key, point in points["debris_spots"].items()
        },
        "spoken_width_m": round(claim["width_ft"] * 0.3048, 4),
        "spoken_depth_below_lid_m": round(depth, 4),
        "target_from_old_lid_top_z_m": round(target_z, 3),
        "target_below_nov_1997_water_m": round(elevations["water_1997_11_20"] - target_z, 3),
        "alternative_target_from_old_lid_base_z_m": round(bottom - depth, 3),
        "alternative_target_if_nine_feet_meant_slope_distance_z_m": round(top - depth * math.sin(angle), 3),
        "vertical_drop_over_horizontal_length_m": {
            str(run): round(run * math.tan(angle), 3) for run in (1, 5, 10, 21)
        },
        "150_ft_to_m": round(150 * 0.3048, 3),
        "100_ft_to_m": round(100 * 0.3048, 3),
    }


if __name__ == "__main__":
    evidence = json.loads(Path(__file__).with_name("evidence.json").read_text())
    result = calculate(evidence)
    if "derived_geometry" in evidence and evidence["derived_geometry"] != result:
        raise SystemExit("Saved derived geometry differs from the recomputed result.")
    print(json.dumps(result, indent=2))
