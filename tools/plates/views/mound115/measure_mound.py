#!/usr/bin/env python3
"""Register ARF's slide map and measure the surface landform, in metres."""

import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("MOUND_INPUT",HERE))
PLATES = HERE.parents[1] / "sphinx_lines.json"
BBOX = (31.1253, 29.97875, 31.1279, 29.9811)
DETAIL_SIZE = (1040, 940)
SLIDE_CROP = (732, 354, 2731, 2156)
ROTATED_SIZE = (900, 999)
# The overview dates the candidate and lets us choose controls by ground features.
SEED_SLIDE = [(56, 388), (428, 302), (873, 646), (873, 78), (714, 529)]
SEED_DETAIL = [(201, 337), (513, 264), (878, 526), (900, 62), (751, 435)]
# Tomb corners, path bends and bedrock edges. No crossing or red-line fit.
ANCHORS = [(515, 268), (554, 298), (592, 305), (688, 317), (747, 151),
           (802, 144), (833, 215), (875, 525), (901, 67), (210, 337),
           (362, 281), (478, 806), (227, 782), (759, 435), (889, 365)]
HOLDOUTS = [(576, 273), (713, 344), (792, 219), (841, 327), (704, 403)]
# Repeatable operational definitions, picked on Esri surface imagery.
FEATURES = {
    "main_west_end": (251, 394),
    "main_east_end": (621, 394),
    "whole_complex_west_tip": (176, 336),
    "whole_complex_east_foot": (720, 413),
    "main_west_north_toe": (349, 354),
    "main_west_south_toe": (349, 453),
    "main_east_north_toe": (520, 366),
    "main_east_south_toe": (520, 455),
    "main_ridge_midpoint": (435, 387),
}
PUBLIC_PIN = (29.980015453969678, 31.12645884070324)
HISTORIC_AIR = "https://gizapyramids.org/static/html/giza1936zoomify.jsp"
HISTORIC_TILES = "https://gizapyramids.org/static/images/giza1936/"
# Relate the chevron earthworks and detached tomb, away from the mound.
# Coordinates refer to the north-up 1040x800 crop described in the ledger.
HISTORIC_CONTROLS = [(307, 367), (654, 558)]
HISTORIC_MODERN_TIES = [(359, 287), (757, 437)]
HISTORIC_MOUND_PICKS = {"west_lobe": (237, 474), "east_end": (662, 471)}
ALOS_URL = ("https://opentopography.s3.sdsc.edu/raster/AW3D30/AW3D30_global/"
            "ALPSMLC30_N029E031_DSM.tif")
ASTER_URL = "https://api.opentopodata.org/v1/aster30m"


def design(points):
    return np.column_stack((points, np.ones(len(points))))


def affine(source, target):
    return np.linalg.lstsq(design(source), target, rcond=None)[0]


def ncc_pick(source_gray, target_gray, x, y, radius=11, search=16):
    from scipy.signal import correlate2d

    patch = source_gray[y-radius:y+radius+1, x-radius:x+radius+1]
    frame = target_gray[y-radius-search:y+radius+search+1, x-radius-search:x+radius+search+1]
    ones = np.ones(patch.shape)
    mean_subtracted = patch - patch.mean()
    total = correlate2d(frame, ones, mode="valid")
    total_sq = correlate2d(frame**2, ones, mode="valid")
    numerator = correlate2d(frame, mean_subtracted, mode="valid")
    variance = np.maximum(total_sq - total**2 / patch.size, 1)
    score = numerator / (np.linalg.norm(mean_subtracted) * np.sqrt(variance))
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    ix, iy = int(ix), int(iy)
    return [x + ix - search, y + iy - search], float(score[iy, ix]), (
        ix in (0, 2*search) or iy in (0, 2*search)
    )


def lonlat(point):
    x, y = point
    west, south, east, north = BBOX
    w, h = DETAIL_SIZE
    return (west + (x+.5) * (east-west)/w, north - (y+.5) * (north-south)/h)


def metric_offset(a, b):
    phi = math.radians((a[1] + b[1]) / 2)
    e2 = 0.00669437999
    rn = 6378137 / math.sqrt(1 - e2 * math.sin(phi)**2)
    rm = 6378137 * (1 - e2) / (1 - e2 * math.sin(phi)**2)**1.5
    return (rn * math.cos(phi) * math.radians(a[0]-b[0]), rm * math.radians(a[1]-b[1]))


def full_slide_to_rotated(point):
    x, y = point
    x0, y0, x1, y1 = SLIDE_CROP
    w, h = ROTATED_SIZE
    return ((y1-y-.5) * w/(y1-y0)-.5, (x-x0+.5) * h/(x1-x0)-.5)


def local_grid(image, box):
    # GeoTIFF is PixelIsArea. ModelTiepoint and ModelPixelScale describe cell edges.
    x0, y0, _, lon0, lat0, _ = image.tag_v2[33922]
    dx, dy, _ = image.tag_v2[33550]
    i0, j0, i1, j1 = box
    data = np.asarray(image.crop(box), dtype=float)
    rows = []
    for j in range(j0, j1):
        for i in range(i0, i1):
            rows.append({"ij": [i, j], "lon_lat": [lon0 + (i-x0+.5)*dx, lat0 - (j-y0+.5)*dy],
                         "height_m": int(data[j-j0, i-i0])})
    return rows


def historic_check():
    a0, a1 = [complex(*point) for point in HISTORIC_CONTROLS]
    b0, b1 = [complex(*point) for point in HISTORIC_MODERN_TIES]
    scale_rotation = (b1-b0) / (a1-a0)
    shift = b0 - scale_rotation*a0
    predicted = {}
    for label, xy in HISTORIC_MOUND_PICKS.items():
        detail = scale_rotation*complex(*xy) + shift
        predicted[label] = {"historic_xy":xy, "approx_detail_xy":[detail.real,detail.imag],
                            "approx_lon_lat":lonlat((detail.real,detail.imag))}
    return {"view":HISTORIC_AIR,"zoomify_tile_root":HISTORIC_TILES,
            "tile_level":5,"tiles_x_first_inclusive_last_exclusive":[16,23],
            "tiles_y_first_inclusive_last_exclusive":[4,11],
            "rotate_ccw_deg":90,"crop_xyxy":[260,550,1300,1350],
            "historic_controls_xy":HISTORIC_CONTROLS,"modern_controls_xy":HISTORIC_MODERN_TIES,
            "registration_scope":"Two-point visual comparison, not archival photogrammetry.",
            "historic_picks":predicted}


def relief_rows(grid):
    rows = []
    for col in range(454,457):
        top = grid[col,71]
        north = grid[col,70]
        south = grid[col,72]
        rows.append({"col":col,"crest":top,"north":north,"south":south,
                     "crest_minus_linear_flank_baseline_m":top-(north+south)/2})
    return rows


def main():
    transform = affine(SEED_SLIDE, SEED_DETAIL)
    backwards = np.linalg.inv(transform[:2, :].T)
    offs = -backwards @ transform[2, :]
    with Image.open(ROOT / "work-28.jpg") as original, Image.open(ROOT / "work-detail.jpg") as ref:
        rot = original.crop(SLIDE_CROP).rotate(-90, expand=True).resize(ROTATED_SIZE)
        warped = rot.transform(DETAIL_SIZE, Image.Transform.AFFINE,
                               [*backwards[0], offs[0], *backwards[1], offs[1]],
                               Image.Resampling.BILINEAR)
        gray_slide, gray_ref = (np.asarray(im.convert("L"), dtype=float) for im in (warped, ref))
    controls = []
    for role, hints in (("fit", ANCHORS), ("holdout", HOLDOUTS)):
        for x,y in hints:
            target, corr, edge = ncc_pick(gray_slide, gray_ref, x, y)
            controls.append({"role": role, "rough_xy_px": [x,y], "detail_xy_px": target,
                             "ncc": round(corr, 3), "accepted": corr >= .55 and not edge})
    fit = [c for c in controls if c["role"] == "fit" and c["accepted"]]
    x = np.array([c["rough_xy_px"] for c in fit])
    y = np.array([c["detail_xy_px"] for c in fit])
    correction = affine(x,y)

    def slide_location(point, adjust=correction):
        rough = np.array([*full_slide_to_rotated(point),1]) @ transform
        detail = np.array([*rough,1]) @ adjust
        return lonlat(detail)

    for c in controls:
        predicted = np.array([*c["rough_xy_px"],1]) @ correction
        c["residual_m"] = round(math.hypot(*metric_offset(lonlat(predicted),lonlat(c["detail_xy_px"]))),2)
    prior = json.loads(PLATES.read_text())
    crossings = {k:slide_location(v["xy_px"]) for k,v in prior["crossings"].items()}
    lines = {k:[slide_location(q) for q in v["endpoints_xy_px"]] for k,v in prior["traces"].items()}
    probes = [
        {k:slide_location(v["xy_px"],affine(np.delete(x,i,0),np.delete(y,i,0)))
         for k,v in prior["crossings"].items()} for i in range(len(fit))
    ]
    pin = PUBLIC_PIN[::-1]
    geo_features = {k:lonlat(v) for k,v in FEATURES.items()}
    ranges = {
        "main_mound_length_m": round(math.hypot(*metric_offset(geo_features["main_east_end"],
                                                              geo_features["main_west_end"])),1),
        "whole_complex_extent_m": round(math.hypot(*metric_offset(geo_features["whole_complex_east_foot"],
                                                                  geo_features["whole_complex_west_tip"])),1),
        "width_west_m": round(math.hypot(*metric_offset(geo_features["main_west_south_toe"],
                                                        geo_features["main_west_north_toe"])),1),
        "width_east_m": round(math.hypot(*metric_offset(geo_features["main_east_south_toe"],
                                                        geo_features["main_east_north_toe"])),1),
        "max_crossing_separation_m": round(max(math.hypot(*metric_offset(a,b))
                                                for a in crossings.values() for b in crossings.values()),1),
        "loo_max_crossing_displacement_m": round(max(
            math.hypot(*metric_offset(c[k],q)) for c in probes for k,q in crossings.items()),2),
        "section_lengths_m": {k:round(math.hypot(*metric_offset(*v)),1) for k,v in lines.items()},
    }
    with Image.open(ROOT / "work-alos.tif") as dem:
        native_dem = local_grid(dem, (451, 67, 461, 76))
    grid = {tuple(row["ij"]):row["height_m"] for row in native_dem}
    aster_sample = json.loads((HERE/"work-aster30m.json").read_text())["results"]
    aster_grid = {
        (math.floor((p["location"]["lng"]-31)*3600),
         math.floor((30-p["location"]["lat"])*3600)):p["elevation"] for p in aster_sample
    }
    result = {
        "detail_url": 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=31.1253%2C29.97875%2C31.1279%2C29.9811&bboxSR=4326&imageSR=4326&size=1040%2C940&format=jpg&f=json',
        "pixel_center_convention": "zero-based pixel center, x right y down",
        "slide_fit": {"initial_affine":transform.tolist(),"refinement_affine":correction.tolist(),
                      "control_matches":controls,"basename":"28.jpg"},
        "public_pin_lon_lat": pin, "features_detail_xy_px":FEATURES,
        "features_lon_lat":geo_features,"width_length_and_fit":ranges,
        "line_endpoints_lon_lat":lines, "crossings_lon_lat":crossings,
        "crossing_offsets_from_public_pin_e_n_m": {
            k:[round(a,1) for a in metric_offset(v,pin)] for k,v in crossings.items()},
        "historic_aerial_check":historic_check(),
        "alos_dsm_url":ALOS_URL, "alos_dsm_cells":native_dem,
        "alos_cross_ridge_relief_checks_m":relief_rows(grid),
        "aster": {"endpoint":ASTER_URL,"interpolation":"bilinear",
                  "sampled_points_and_response_m":aster_sample,
                  "cross_ridge_relief_checks_m":relief_rows(aster_grid)},
        "conditional_free_slope_geometry": {
            "assumed_angle_of_repose_deg":[30,45],
            "height_range_m_for_width_25_to_27_m":[
                round(25/2*math.tan(math.radians(30)),1),
                round(27/2*math.tan(math.radians(45)),1),
            ],
            "required_width_m_for_20_m_relief_at_45_or_30_deg":[
                round(40/math.tan(math.radians(45)),1),
                round(40/math.tan(math.radians(30)),1),
            ],
        },
    }
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
