#!/usr/bin/env python3
"""Read the published Giza Plateau map and measure ridge relief from contours."""

import argparse
import json
import math
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
SOURCE = "https://www.dashfoundation.org/downloads/archaeology/as-published/Aeragram12-2_Alignmments.pdf"
CDN_MIRROR = "https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf"
ORIGIN = (221.547, 518.045)
SCALE = ((221.547 - 69.404) / 1000, (518.045 - 441.980) / 500)
MAST_LL = (31 + 8 / 60 + 3.11209 / 3600, 29 + 58 / 60 + 45.05570 / 3600)
MAST_EN = (-0.377, 0.260)
OPTICAL_RIDGE = (31.12638875, 29.98013125)
PIN = (31.12645884070324, 29.980015453969678)
METRES_PER_DEGREE = (96505, 110852)
GRID_CHECKS = {
    "GP7": ((498855.725, 99576.900), (47.401400, 582.387817), 105.547),
    "GP8": ((499044.336, 99823.854), (76.084900, 544.801880), 101.156),
    "GP9": ((499593.613, 100154.421), (159.629601, 494.514008), 79.874),
    "GP10": ((500104.684, 100150.180), (237.386101, 495.147797), 59.070),
}
# Lines read as consecutive levels on both sides of the ridge. The absolute
# elevation of the outer closed loop is absent from the printing.
LEVELS = {224: 2, 233: 1, 180: 0, 240: -1, 246: -2, 252: -3, 256: -4}
PROFILES = (104.0, 107.0, 110.0)


def en_from_map(point):
    return [(point[0] - ORIGIN[0]) / SCALE[0], (ORIGIN[1] - point[1]) / SCALE[1]]


def map_from_en(en):
    return [ORIGIN[0] + en[0] * SCALE[0], ORIGIN[1] - en[1] * SCALE[1]]


def ll_from_map(point):
    en = en_from_map(point)
    return [MAST_LL[i] + (en[i] - MAST_EN[i]) / METRES_PER_DEGREE[i] for i in range(2)]


def map_from_ll(point):
    return map_from_en([(point[i] - MAST_LL[i]) * METRES_PER_DEGREE[i] + MAST_EN[i] for i in range(2)])


def intersections(lines, x):
    ys = []
    for kind, a, b in lines:
        if kind != "l":
            raise ValueError(f"Unexpected primitive {kind}")
        if min(a.x, b.x) <= x < max(a.x, b.x):
            ys.append(a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x))
    return sorted(ys)


def measure_profile(lines, x):
    top_crossings = intersections(lines[224], x)
    crest_y = sum(top_crossings) / 2
    bands = {}
    for path_id, relative_z in LEVELS.items():
        ys = intersections(lines[path_id], x)
        north = max(y for y in ys if y < crest_y)
        south = min((y for y in ys if y > crest_y), default=None)
        if south is not None and y_gap(south, crest_y) > 35:
            south = None
        bands[str(relative_z)] = {
            "north_south_pdf_y_pt": [round(north, 6), None if south is None else round(south, 6)],
            "north_distance_from_axis_m": round(y_gap(north, crest_y), 2),
            "south_distance_from_axis_m": None if south is None else round(y_gap(south, crest_y), 2),
            "band_width_m": None if south is None else round(y_gap(south, north), 2),
            "mapped_peak_minus_contour_m": [2 - relative_z, 3 - relative_z],
        }
    return {
        "crest_cross_section_pdf_xy_pt": [x, round(crest_y, 6)],
        "crest_cross_section_lon_lat": ll_from_map((x, crest_y)),
        "contour_crossings_by_relative_elevation_m": bands,
    }


def y_gap(a, b):
    return abs(a - b) / SCALE[1]


def analyze(source):
    with fitz.open(source) as document:
        page = document[2]
        drawings = page.get_drawings()
        lines = {row["seqno"]: row["items"] for row in drawings if row["seqno"] in LEVELS}
        assert sorted(lines) == sorted(LEVELS) and all(
            next(row for row in drawings if row["seqno"] == key)["color"][0] > .8 for key in lines
        ), "Use the author's PDF edition with original paths"
        closed = {}
        for key in (180, 233, 224):
            line = lines[key]
            assert abs(line[-1][-1] - line[0][1]) < .01
            x0, y0, x1, y1 = next(row for row in drawings if row["seqno"] == key)["rect"]
            closed[str(LEVELS[key])] = {
                "path_id": key,
                "path_bounds_pdf_points": [x0, y0, x1, y1],
                "outline_vertices_pdf_points": [[round(v.x, 6), round(v.y, 6)] for _, v, _ in line],
                "west_east_and_north_south_span_m": [
                    round((x1 - x0) / SCALE[0], 2), round((y1 - y0) / SCALE[1], 2)
                ],
                "bounding_box_center_lon_lat": ll_from_map(((x0 + x1) / 2, (y0 + y1) / 2)),
            }

    check_results = {}
    for tag, (grid_en, plot, z) in GRID_CHECKS.items():
        en = en_from_map(plot)
        error = [en[0] + 500000 - grid_en[0], en[1] + 100000 - grid_en[1]]
        check_results[tag] = {
            "published_gpmp_e_n_m": grid_en, "map_pdf_xy_pt": plot,
            "east_north_residual_m": [round(value, 3) for value in error],
            "radial_residual_m": round(math.hypot(*error), 3),
            "survey_station_elevation_m_alexandria": z,
            "distance_from_ridge_midpoint_m": round(math.hypot(*[
                en[k] - en_from_map(map_from_ll(OPTICAL_RIDGE))[k] for k in range(2)
            ]), 1),
        }

    return {
        "surface_source_pdf": SOURCE,
        "readable_author_mirror_pdf": CDN_MIRROR,
        "surface_pdf_page_one_based": 3,
        "interval_evidence": "AERA Object Typology map 1, printed p. 5; Lehner MHR terrain model.",
        "contour_interval_m": 1,
        "grid_origin_pdf_xy_pt": ORIGIN,
        "grid_labels_and_pdf_positions": {
            "E499000_x_pt": 69.404, "E500000_x_pt": 221.547,
            "N100000_y_pt": 518.045, "N100500_y_pt": 441.980,
        },
        "pdf_points_per_m_east_north": SCALE,
        "wgs84_mast_lon_lat": MAST_LL,
        "wgs84_mast_gpmp_e_n_offset_m": MAST_EN,
        "control_station_checks_not_used_to_fit": check_results,
        "optical_midpoint_lon_lat": OPTICAL_RIDGE,
        "optical_midpoint_pdf_xy_pt": map_from_ll(OPTICAL_RIDGE),
        "piras_pin_lon_lat": PIN,
        "piras_pin_pdf_xy_pt": map_from_ll(PIN),
        "ridge_loops_by_relative_elevation_m": closed,
        "cross_ridge_profiles": [measure_profile(lines, x) for x in PROFILES],
        "limits": {
            "height_interval": "Mappable crest between upper printed contour and the next hypothetical level.",
            "vertical_control": "Survey station heights are listed for context. No base elevation assigned to ridge map.",
            "horizontal_control": "Internal GPMP map checks and independent optical correspondence. Small plot residuals are not ground-survey accuracy.",
            "surface": "The contours describe the visible terrain at the mapping epoch. They give no buried bedrock elevation.",
            "vector_line_width_m": round(0.634 / SCALE[0], 2),
            "optical_registration_allowance_m": 10,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, default=HERE / "work-ag12-mirror.pdf")
    args = parser.parse_args()
    print(json.dumps(analyze(args.pdf), indent=2))


if __name__ == "__main__":
    main()
