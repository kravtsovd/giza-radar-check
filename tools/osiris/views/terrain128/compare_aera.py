#!/usr/bin/env python3
"""Digitize the 2011 AERA causeway and compare its contours to the mesh."""

import argparse
import hashlib
import json
from pathlib import Path

import fitz
import numpy as np

from measure_surface import HERE, MAST_EN, MAST_LL, METRES_PER_DEGREE, SURVEY_STATIONS, make_path, survey_ll

SOURCE = "https://www.dashfoundation.org/downloads/archaeology/as-published/Aeragram12-2_Alignmments.pdf#page=3"
SMALL_MIRROR = "https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf"
PAGE_ORIGIN = np.array([221.547, 518.045])
PAGE_SCALE = np.array([(221.547 - 69.404) / 1000, -(518.045 - 441.980) / 500])
GPMP_ORIGIN = np.array([500000, 100000])
CAUSEWAY_PATH = 14570
SURVEY_PRINTED_MARKS = dict(
    GCF1=14685, GCF2=14687, GCF3=14689, GCF4=14691, GCF5=14693,
    GCF6=14695, GS1=14677, GP10=14741, **{"GII.1": 14705}
)
AREA = fitz.Rect(214, 570, 254, 587)


def page_coordinates(lon_lat):
    return PAGE_ORIGIN + ((lon_lat - MAST_LL) * METRES_PER_DEGREE + MAST_EN - GPMP_ORIGIN) * PAGE_SCALE


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def intersection(start, step, a, b, *, limit_start_ray=True):
    edge = b - a
    denom = cross(step, edge)
    if abs(denom) < 1e-10:
        return None
    u = cross(a - start, edge) / denom
    v = cross(a - start, step) / denom
    if 0 <= v < 1 and (not limit_start_ray or 0 <= u <= 1):
        return u
    return None


def causeway_edges(positions, edge_vectors, polygon):
    samples = []
    for i, (x, normal) in enumerate(zip(positions, edge_vectors)):
        cuts = [intersection(x, normal, a, b, limit_start_ray=False)
                for a, b in zip(polygon, polygon[1:] + polygon[:1])]
        cuts = sorted(v for v in cuts if v is not None)
        if len(cuts) != 2:
            raise ValueError(f"Unexpected causeway intersections at P{i}")
        south, north = cuts
        samples.append({"P": i, "pdf_xy_pt": x.tolist(), "edges_as_cross_track_offsets_m": [south, north],
                        "surface_class_by_offset_m": {d: ("within mapped causeway" if south <= d <= north
                            else "north of mapped causeway" if d > north else "south of mapped causeway")
                            for d in (-10, -5, 0, 5, 10)}})
    return samples


def contour_crossings(drawings, first, last):
    crossings = []
    for path in drawings:
        if path["color"] is None or path["color"][0] < .8 or not path["rect"].intersects(AREA):
            continue
        for item in path["items"]:
            if item[0] != "l":
                continue
            a, b = np.array(item[1]), np.array(item[2])
            if max(a[0], b[0]) < AREA.x0 or min(a[0], b[0]) > AREA.x1:
                continue
            t = intersection(first, last - first, a, b)
            if t is not None:
                crossings.append((t * 249, path["seqno"]))
    return sorted(crossings)


def negative_track_comparison(mesh, crossings):
    track = mesh["profiles"]
    results = []
    for i, (p, seq) in enumerate(crossings):
        floor, frac = int(p), p - int(p)
        before = track[floor]["passes"]["-10"]["egm96_m"]
        after = track[floor + 1]["passes"]["-10"]["egm96_m"]
        results.append({"P": round(p, 5), "pdf_path_seq": seq, "aera_m_relative_to_first_contour": -i,
                        "mesh_H_egm96_m_interpolated": round(before * (1 - frac) + after * frac, 4)})
    assert len({r["pdf_path_seq"] for r in results}) == len(results)
    origin = results[0]["mesh_H_egm96_m_interpolated"]
    for row in results:
        row["mesh_relief_minus_aera_relief_m"] = round(
            row["mesh_H_egm96_m_interpolated"] - origin - row["aera_m_relative_to_first_contour"], 4
        )
    return results


def compare_plan_station_symbols(drawings):
    by_sequence = {d["seqno"]: d for d in drawings}
    checks = {}
    for station, seq in SURVEY_PRINTED_MARKS.items():
        shape = by_sequence[seq]
        box = shape["rect"]
        assert shape["fill"] is not None and 3.5 < box.width < 4
        center = np.array((box.tl + box.br) / 2)
        predicted = page_coordinates(survey_ll(SURVEY_STATIONS[station][:2]))
        delta = (center - predicted) / PAGE_SCALE
        checks[station] = {"actual_pdf_xy_pt": center.tolist(), "predicted_pdf_xy_pt": predicted.tolist(),
                           "delta_east_north_m": delta.tolist(), "radial_error_m": float(np.linalg.norm(delta))}
    return checks


def compare_mesh_slope_breaks(mesh, aera):
    result = []
    for row in mesh["transverse_surface_sections"]:
        position = row["P"]
        aera_edge = aera[position]["edges_as_cross_track_offsets_m"][1]
        track = row["mesh_cross_track_profile"]
        grades = []
        for south, north in zip(track, track[1:]):
            middle = (south["offset_m"] + north["offset_m"]) / 2
            if abs(middle - aera_edge) > 7 or "egm96_m" not in south or "egm96_m" not in north:
                continue
            grades.append((north["egm96_m"] - south["egm96_m"], middle))
        drop, offset = min(grades)
        result.append({"P": position, "aera_north_edge_offset_m": aera_edge,
                       "mesh_steepest_north_fall_offset_m": offset, "mesh_minus_aera_offset_m": offset - aera_edge,
                       "mesh_steepest_north_fall_m_per_m": round(drop, 4)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Original Dash Foundation vector PDF")
    parser.add_argument("--profile", type=Path, default=HERE / "profile.json")
    args = parser.parse_args()
    with fitz.open(args.pdf) as doc:
        drawings = doc[2].get_drawings()
    shape = next(x for x in drawings if x["seqno"] == CAUSEWAY_PATH)
    assert shape["fill"] is not None and len(shape["items"]) == 12
    vertices = [np.array(item[1]) for item in shape["items"]]
    _, paths = make_path()
    projected = {key: page_coordinates(value[:, [1, 0]]) for key, value in paths.items()}
    normal = (projected[5] - projected[-5]) / 10
    samples = causeway_edges(projected[0], normal, vertices)
    crossings = {d: contour_crossings(drawings, path[0], path[-1]) for d, path in projected.items()}
    mesh = json.loads(args.profile.read_text())
    comparison = negative_track_comparison(mesh, crossings[-10])
    result = {"source": SOURCE, "small_author_mirror": SMALL_MIRROR,
              "pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
              "pdf_grid_origin_xy_pt": PAGE_ORIGIN.tolist(), "pdf_grid_scale_east_north": PAGE_SCALE.tolist(),
              "causeway_bounds_xy_pt": [point.tolist() for point in vertices], "causeway_path_coverage": samples,
              "survey_station_symbols_not_used_to_fit": compare_plan_station_symbols(drawings),
              "contour_crossings_by_offset_m": crossings, "south_10m_track_comparison": comparison,
              "indicative_mesh_edge_checks_within_7m_of_aera": compare_mesh_slope_breaks(mesh, samples),
              "contour_label_note": "Only the relative 1 m sequence is used. The contours in this map have no elevation labels."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
