"""Recompute chamber-centred coffer positions from survey records and marks.

No project data or audio-model fit enters the historical/Dormion measurements.
Numbers are deliberately kept in their source coordinate system below.
"""

from math import atan2, degrees, hypot
from statistics import mean
import json
import numpy as np


DORMION_CROP_P296 = (761, 575, 1451, 1089)
DORMION_CROP_P300 = (72, 722, 322, 1075)
DORMION_MARKS = {
    "p296_plan_12": {
        "room": {"SE": [91, 272], "SW": [1240, 332], "NW": [1250, 899], "NE": [98, 875]},
        "coffer": {"SE": [1008, 490], "SW": [1109, 498], "NW": [1117, 749], "NE": [1015, 745]},
        "display_scale": 2,
        "crop": DORMION_CROP_P296,
        "radius_px_room": 5,
        "radius_px_coffer": 4,
        "max_unmodelled_paper_bow_m": 0.10,
    },
    "p299_plan_13": {
        "room": {"SE": [174, 930], "SW": [163, 138], "NW": [590, 122], "NE": [597, 909]},
        "coffer": {"SE": [306, 313], "SW": [302, 241], "NW": [489, 228], "NE": [492, 301]},
        "display_scale": 3,
        "crop": DORMION_CROP_P300,
        "radius_px_room": 5,
        "radius_px_coffer": 4,
        "max_unmodelled_paper_bow_m": 0.10,
    },
}
EW, NS = 10.47, 5.235
SIGNS = {"SE": (1, -1), "SW": (-1, -1), "NW": (-1, 1), "NE": (1, 1)}


def summary(north, south):
    diff = [n-s for n, s in zip(north, south)]
    midpoint = [mean(pair) for pair in zip(north, south)]
    return {
        "north_midpoint_E_N_m": list(north),
        "south_midpoint_E_N_m": list(south),
        "coffer_midpoint_E_N_m": midpoint,
        "azimuth_from_chamber_N_degrees_clockwise": degrees(atan2(*diff)),
        "axis_length_m": hypot(*diff),
    }


def six_offsets(six_offsets_in, width_in, room_in=(412.655, 206.295)):
    ne_n, nw_n, nw_w, sw_w, sw_s, se_s = six_offsets_in
    inch = 0.0254
    ew_room, ns_room = np.array(room_in) * inch
    # The yaw correction to half-width is <1 mm here.
    north = ((nw_w + 0.5 * width_in) * inch - ew_room / 2,
             ns_room / 2 - mean((ne_n, nw_n)) * inch)
    south = ((sw_w + 0.5 * width_in) * inch - ew_room / 2,
             mean((sw_s, se_s)) * inch - ns_room / 2)
    return summary(north, south)


def transform(room_px, point_px, projective):
    corners_px = np.array([room_px[p] for p in SIGNS])
    room = np.array([SIGNS[p] for p in SIGNS]) * [EW/2, NS/2]
    centre = np.mean(corners_px, axis=0)
    scale = np.ptp(corners_px, axis=0)
    corners = (corners_px - centre) / scale
    point = (np.array(point_px) - centre) / scale
    if not projective:
        affine, *_ = np.linalg.lstsq(np.c_[corners, np.ones(4)], room, rcond=None)
        return np.r_[point, 1] @ affine
    rows, values = [], []
    for (u, v), (x, y) in zip(corners, room):
        rows.extend(([u, v, 1, 0, 0, 0, -u*x, -v*x],
                     [0, 0, 0, u, v, 1, -u*y, -v*y]))
        values.extend((x, y))
    h = np.r_[np.linalg.solve(rows, values), 1].reshape(3, 3)
    result = h @ np.r_[point, 1]
    return result[:2] / result[2]


def register(mark, projective, jitter=None):
    room = {k: np.array(v) for k, v in mark["room"].items()}
    coffer = {k: np.array(v) for k, v in mark["coffer"].items()}
    if jitter is not None:
        for pts, bound in ((room, mark["radius_px_room"]), (coffer, mark["radius_px_coffer"])):
            for k in pts:
                pts[k] = pts[k] + jitter.uniform(-bound, bound, 2)
    corners = {k: transform(room, v, projective) for k, v in coffer.items()}
    n = (corners["NE"] + corners["NW"]) / 2
    s = (corners["SE"] + corners["SW"]) / 2
    return summary(n, s)


def estimated_dormion_pose():
    random = np.random.default_rng(825)
    output = {}
    for name, mark in DORMION_MARKS.items():
        fit = {method: register(mark, method == "projective")
               for method in ("affine", "projective")}
        stats = [register(mark, method == "projective", random)
                 for method in ("affine", "projective") for _ in range(128)]
        envelope = {}
        for key in ("north_midpoint_E_N_m", "south_midpoint_E_N_m", "coffer_midpoint_E_N_m"):
            samples = np.array([row[key] for row in stats])
            envelope[key] = np.round(np.stack((samples.min(axis=0), samples.max(axis=0))), 3).tolist()
        output[name] = {"readings_px": mark, "fits": fit, "finite_sensitivity_min_max_EN_m": envelope}
    return output



def rectangular_plans():
    # Perring's engraving shades the interior perimeter. Use the ink boundary
    # between the room and the exterior diagonal hatch, not the shading edge.
    records = {
        "perring_pl_III_fig_1": {
            "image": "https://qa-iiif.nypl.org/iiif/3/1527189/full/!1800,1800/0/default.jpg",
            "processing": {"crop_xyxy": [810, 780, 1110, 945], "upsample": 3},
            "room": {"SE": [823, 429], "SW": [76, 432], "NW": [72, 60], "NE": [820, 58]},
            "coffer": {"SE": [248, 310], "SW": [178, 315], "NW": [172, 151], "NE": [241, 147]},
        },
        "maragioglio_rinaldi_tav_7_fig_10": {
            "image": "https://www.cheopspyramide.de/inhalt/dokumente/extern/maragioglio_piramidi_4tav.pdf#page=8",
            "processing": {"pdftoppm_dpi": 125, "crop_xyxy": [380, 2630, 1510, 3890]},
            "room": {"SE": [108, 1093], "SW": [116, 62], "NW": [626, 64], "NE": [621, 1095]},
            "coffer": {"SE": [290, 311], "SW": [284, 210], "NW": [509, 197], "NE": [514, 301]},
        },
    }
    for mark in records.values():
        mark["fits"] = {method: register(mark, method == "projective")
                        for method in ("affine", "projective")}
    return records


def section_intervals():
    # Use the wall edge visible in both the left and right 2024 projections.
    ew = 10.481437
    figure = [
        ("IFAO2024 Fig4 looking N", 351, 68.0, 216.0, 88.5, 103.0, 1),
        ("IFAO2024 Fig4 looking S", 351, 567.0, 715.5, 679.5, 694.5, -1),
        # Perring plate IV figures 2 and 3, cropped/rotated with floor up.
        ("Perring1837 IV Fig2 looking N", 115, 31.0, 767.0, 597.0, 666.0, -1),
        ("Perring1837 IV Fig3 looking S", 110, 47.0, 784.0, 147.0, 215.5, 1),
        ("Dormion p298 cross section B.B, looking N", 590, 417.0, 657.0, 447.0, 469.5, 1),
    ]
    return [
        {"source": name, "row_px": row, "wall_edges_x_px": [a,b], "coffer_edges_x_px": [c,d],
         "polarity": sign, "coffer_center_E_m": sign * (mean((c,d))-mean((a,b))) * ew/(b-a),
         "coffer_width_projection_m": (d-c)*ew/(b-a),}
        for name, row, a,b,c,d,sign in figure
    ]


if __name__ == "__main__":
    print(json.dumps({
        "petrie_floor": six_offsets([48.35, 50.06, 53.32, 56.54, 67.62, 68.06], 38.50),
        "petrie_rim": six_offsets([47.70, 48.90, 53.34, 56.50, 67.92, 68.60], 38.50),
        "smyth": six_offsets([47.70, 48.60, 53.80, 56.30, 67.90, 68.60], 38.65, (412.55, 206.30)),
        "rectangular_plans": rectangular_plans(),
        "section_intervals": section_intervals(),
        "dormion": estimated_dormion_pose(),
    }, indent=2))
