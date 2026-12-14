#!/usr/bin/env python3
"""Register the AECOM project map and model borehole map independently."""

import json
import math
from statistics import mean

from register_wells import (
    KHUFU_MAST_LATLON, SURVEY_EN, fit_similarity, latlon_offset, local_to_latlon, rounded,
)

ARCHIVE = "https://web.archive.org/web/20240604094229id_/https://pdf.usaid.gov/pdf_docs/PA00HS7G.pdf"

# Native source is the AECOM PDF. These picks use 1500 px on the page's long side.
SITE_MAP = {
    "source": ARCHIVE + "#page=28",
    "figure": "3-1",
    "image_guide": "Raw page orientation, (x, y) from top left. East is up, north is left.",
    "landmarks_xy_px": {"Khufu": (403.6, 535.4), "Khafre": (497.5, 626.4),
                        "Menkaure": (597.0, 688.0)},
    "markers_xy_px": {"MW6_site_center": (727.0, 1192.5), "MW5_site_center": (375.0, 859.0)},
    "boxes_xy_px": {"MW6_site_box": (712.0, 1168.0, 742.0, 1217.0),
                    "MW5_site_box": (360.0, 834.0, 390.0, 884.0)},
}

BORINGS_MAP = {
    "source": ARCHIVE + "#page=47",
    "figure": "6-2",
    "image_guide": "Raw page orientation, (x, y) from top left. East is right, north is up.",
    "landmarks_xy_px": {"Khufu": (594.0, 408.5), "Khafre": (553.25, 449.75),
                        "Menkaure": (524.6, 495.1)},
    "markers_xy_px": {"MW6_candidate_boring_dot": (298.75, 550.15)},
    "model_corners_xy_px": {"NW": (295.5, 221.5), "SE": (767.5, 695.0)},
    "model_side_m": 4000.0,
}

RIGW_2012 = {
    "Sphinx Institute S1": ((29, 58, 30), (31, 8, 21), 7.10, 20.68, 30, 13.55),
    "Arab Contractor No.2": ((29, 58, 33), (31, 8, 21), 9.71, 24.37, 55, 14.74),
    "Nazlet El-Siman Institute S2": ((29, 58, 7), (31, 8, 42), 3.18, 19.39, 42, 16.21),
}


def oriented_point(xy, figure):
    x, y = xy
    if figure == "3-1":
        return complex(-y, -x)
    return complex(x, -y)


def calibrate(mapping, omitted=None, forced_scale=None):
    figure = mapping["figure"]
    raw = mapping["landmarks_xy_px"]
    names = [name for name in raw if name != omitted]
    pixels = [oriented_point(raw[name], figure) for name in names]
    meters = [complex(*SURVEY_EN[name]) for name in names]
    p_center, m_center, a = fit_similarity(pixels, meters)
    if forced_scale is not None:
        a *= forced_scale / abs(a)
    b = m_center - a * p_center
    return a, lambda point: a * oriented_point(point, figure) + b


def position(p):
    khafre = complex(*SURVEY_EN["Khafre"])
    separation = p - khafre
    # Survey-aligned original base approximate half sides. Sub-meter edge
    # orientation is immaterial given the photographic uncertainty.
    half_east, half_north = 107.75, 107.7
    edge = math.hypot(max(abs(separation.real) - half_east, 0),
                      max(abs(separation.imag) - half_north, 0))
    return {
        "offset_e_n_m_from_khufu": rounded((p.real, p.imag), 1),
        "wgs84_map_derived_lat_lon_deg": rounded(local_to_latlon(KHUFU_MAST_LATLON, p.real, p.imag), 5),
        "offset_e_n_m_from_khafre": rounded((separation.real, separation.imag), 1),
        "khafre_center_distance_m": round(abs(separation), 1),
        "khafre_base_edge_distance_m": round(edge, 1),
        "bearing_deg_true_from_khafre": round(math.degrees(math.atan2(separation.real, separation.imag)) % 360, 1),
    }


def analyze(mapping):
    a, register = calibrate(mapping)
    raw = mapping["landmarks_xy_px"]
    marks = mapping["markers_xy_px"]
    record = dict(mapping, meters_per_pixel=round(abs(a), 4),
                  rotation_after_axis_assignment_deg=round(math.degrees(math.atan2(a.imag, a.real)), 3))
    record["fit_errors_m"] = {
        name: round(abs(register(xy) - complex(*SURVEY_EN[name])), 1) for name, xy in raw.items()
    }
    record["positions"] = {name: position(register(xy)) for name, xy in marks.items()}
    record["leave_one_pyramid_out"] = {}
    for name, xy in raw.items():
        _, apply = calibrate(mapping, omitted=name)
        record["leave_one_pyramid_out"][name] = {
            "control_error_m": round(abs(apply(xy) - complex(*SURVEY_EN[name])), 1),
            "marker_offsets_from_three_control_fit_m": {
                mark: round(abs(apply(point) - register(point)), 1) for mark, point in marks.items()
            },
            "marker_positions": {mark: position(apply(point)) for mark, point in marks.items()},
        }
    if "boxes_xy_px" in mapping:
        record["box_positions"] = {}
        for name, (x0, y0, x1, y1) in mapping["boxes_xy_px"].items():
            record["box_positions"][name] = [
                position(register((x, y))) for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))
            ]
    if "model_corners_xy_px" in mapping:
        bounds = mapping["model_corners_xy_px"]
        width, height = (b - a for a, b in zip(bounds["NW"], bounds["SE"]))
        extent_scale = mapping["model_side_m"] / mean([width, height])
        _, extent_registration = calibrate(mapping, forced_scale=extent_scale)
        record["model_extent_scale_m_per_px"] = round(extent_scale, 4)
        record["fixed_extent_scale_fit_positions"] = {
            name: position(extent_registration(xy)) for name, xy in marks.items()
        }
    return record


def rigw_checks():
    output = {}
    for label, (lat_dms, lon_dms, depth, ground, total, reported) in RIGW_2012.items():
        lat, lon = [deg + minutes / 60 + seconds / 3600
                    for deg, minutes, seconds in (lat_dms, lon_dms)]
        east, north = latlon_offset(KHUFU_MAST_LATLON, (lat, lon))
        output[label] = dict(
            position(complex(east, north)), latitude_dms=lat_dms, longitude_dms=lon_dms,
            source="https://www.aensiweb.com/old/jasr/jasr/2013/4711-4722.pdf#page=8",
            depth_to_water_m=depth, ground_asl_m=ground, borehole_depth_m=total,
            water_asl_m_printed=reported, water_asl_m_by_subtraction=round(ground - depth, 2),
        )
    return output


def main():
    result = {
        "abs_position_scope": "Approximate figure-derived registration. No well-head survey sheet.",
        "survey_landmark_offsets_e_n_m": SURVEY_EN,
        "site_map": analyze(SITE_MAP), "borings_map": analyze(BORINGS_MAP),
        "rigw_2012_printed_well_coordinates": rigw_checks(),
        "conditional_khafre_comparison_m": {
            "aecom_khafre_base_asl_m": 70.0,
            "mw6_water_asl_m": 15.1,
            "depth_if_mw6_head_transfers_to_khafre": round(70.0 - 15.1, 1),
            "claimed_25_to_35_m_below_base_implied_asl": [70.0 - 35.0, 70.0 - 25.0],
            "implied_claim_head_above_mw6": [round(70.0 - d - 15.1, 1) for d in (35.0, 25.0)],
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
