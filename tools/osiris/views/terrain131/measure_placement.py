#!/usr/bin/env python3
"""Reproject published placement marks and compare the Osiris entrance ties."""

import argparse
import html
import json
import math
import re
from pathlib import Path

import numpy as np


BASE = np.array([[31.13380073, 29.97589267], [31.13527728, 29.97554280]])
HEIGHTS = np.array([75.855, 61.905])
PIXELS = np.array([[40164, 14140], [40359, 13381]])
METRES_PER_DEGREE = np.array([96505.0, 110852.0])
LENGTH = 147.685
DELTA = (BASE[1] - BASE[0]) * METRES_PER_DEGREE
ALONG = DELTA / np.linalg.norm(DELTA)
NORTH = np.array([-ALONG[1], ALONG[0]])
GPMP_MAST_EN = np.array([499999.623, 100000.260])
GPMP_MAST_LL = np.array([31 + 8 / 60 + 3.11209 / 3600, 29 + 58 / 60 + 45.05570 / 3600])
GPMP_STATIONS = np.array([[499961.36, 99635.91], [500103.86, 99597.12]])
# EPSG:3857 raster mosaic adds tiles east and south from level 19, row 216348, column 307487.
OPTICAL_ORIGIN = np.array([307487, 216348]) * 256
TILE_LEVEL = 19
WORLD_PIXELS = 2 ** (TILE_LEVEL + 8)

SOURCES = {
    'frozen_line': 'https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json',
    'canini_protocol_package': 'https://www.accadradinuovo.com/Lab/giza_sar/sette_filtri/linea_intera/line_test_3dec_en.zip',
    'canini_trace_history': 'https://www.accadradinuovo.com/Lab/giza_sar_verifica.html',
    'author_x50': 'https://live.staticflickr.com/65535/55674462159_8f3d9ea5d6_h.jpg',
    'author_x50_2hz': 'https://www.flickr.com/photos/manu_seyfzadeh/55689472546/',
    'author_x33_shifted_overlay': 'https://www.flickr.com/photos/manu_seyfzadeh/55672882447/',
    'author_side': 'https://live.staticflickr.com/65535/55673968501_bcedd8fc41_o.jpg',
    'author_overhead': 'https://live.staticflickr.com/65535/55674148774_0c839ab5a6_o.jpg',
    'arf_pins': 'https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris-Shaft-Line-1-1024x599.jpg',
    'arf_model': 'https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html',
    'arf_overview': 'https://archaeologicalrescue.org/biondi-validation/#osiris',
    'optical_tiles': 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{row}/{column}',
    'goodman_table': 'https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations',
    'aera': 'https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf#page=3',
    'aera_ll_tie': 'https://www.aeraweb.org/wp-content/uploads/2019/10/AG19_1.pdf#page=19',
    'hirayama_moriya': 'https://tamagawa.repo.nii.ac.jp/record/226/files/5_2017_153-171.pdf#page=4',
    'castel_hawass': 'https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=11',
    'skinner_simpson_photo': 'https://www.bibliotecapleyades.net/piramides/tumba_osiris/v11.jpg',
    'skinner_simpson_captions': 'https://www.bibliotecapleyades.net/piramides/tumba_osiris/shafted.htm',
    'abbas_causeway_plan': 'https://www.jofamericanscience.org/journals/am-sci/am0802/026_8148am0802_168_174.pdf#page=3',
}

# Use distant shaft centres to tie the pin image, leaving out both pins and the Osiris approach.
PICK_PAIRS = {
    'north rectangular cut': [[554, 228], [47, 242]],
    'southwest cut': [[562, 476], [28, 452]],
    'southeast cut': [[737, 455], [180, 460]],
    'small pale square on strip west': [[682.5, 324.5], [148, 347.5]],
    'small square on strip east': [[899, 361], [331.5, 406]],
}
AUTHOR_PIN_TIPS = {'GCF5': [141.0, 216.0], 'GCF6': [821.0, 300.5]}
X50_AXIS_TICKS = [[0, 267.0], [20, 385.5], [40, 504.0], [60, 622.5],
                 [80, 741.5], [100, 860.0], [120, 978.5], [140, 1097.5]]
OPTICAL_PORTAL = [233.5, 424.0]
OPTICAL_TRENCH_SOUTH = [232.5, 442.0]
OPTICAL_ENCLOSURE_ROOF = [237.0, 410.5]
# Castel's north arrow and route line in the 1400 px Magick/Poppler page 11 raster.
CASTEL_ARROW = [[513, 427], [599, 412]]
CASTEL_TUNNEL = [[318, 534], [728, 532]]
# Hirayama and Moriya, page 4 rendered with pdftoppm -scale-to 1300.
HISTORICAL_BAR = [[216, 487], [332, 487]]
HISTORICAL_SOUTH_ENTRANCE = [252.5, 212.2]
HISTORICAL_SHAFT = [251.8, 190.4]
FROZEN_EXTERNAL_COMPARISONS = {
    'AERA_cross_track_causeway_edges_S_N_by_P_m': {
        '0': [-17.5364, -7.7054], '120': [-12.7966, -3.5127],
        '143': [-12.3275, -2.9643], '148': [-12.2414, -2.8489],
    },
    'HD3D_cross_track_slope_break_by_P_m': {'120': -2.5, '128': 0.5, '134': -0.5, '140': -1.5, '148': 1.5},
    'worst_native_image_residual_azimuth_range_px': [0.6595855, 0.9220653],
}


def to_lon_lat(pixel):
    x, y = np.asarray(pixel) + OPTICAL_ORIGIN
    return np.array([x / WORLD_PIXELS * 360 - 180,
                     math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / WORLD_PIXELS))))])


def to_pixel(point):
    lon, lat = point
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2
    return np.array([(lon + 180) / 360, y]) * WORLD_PIXELS - OPTICAL_ORIGIN


def position(point):
    local = (point - BASE[0]) * METRES_PER_DEGREE
    return {'lon_lat': point.tolist(), 'mosaic_xy_px': to_pixel(point).tolist(),
            'P': float(local @ ALONG * LENGTH / np.linalg.norm(DELTA)),
            'cross_track_N_m': float(local @ NORTH)}


def tie_author_image():
    pairs = np.asarray(list(PICK_PAIRS.values()))
    source = pairs[:, 0, 0] + 1j * pairs[:, 0, 1]
    dest = pairs[:, 1, 0] + 1j * pairs[:, 1, 1]

    def fit(ids):
        z = source[ids]
        w = dest[ids]
        a = np.vdot(z - z.mean(), w - w.mean()) / np.vdot(z - z.mean(), z - z.mean())
        b = w.mean() - a * z.mean()
        return a, b

    ids = np.arange(len(pairs))
    a, b = fit(ids)
    local_m_per_pixel = np.linalg.norm((to_lon_lat([0, 1]) - to_lon_lat([0, 0])) * METRES_PER_DEGREE)
    out = {'pick_pairs_arf_then_esri_px': PICK_PAIRS, 'author_pin_tips_px': AUTHOR_PIN_TIPS,
           'scale': abs(a), 'clockwise_deg': math.degrees(np.angle(a)), 'fit_residual_m': {}, 'leave_one_out_m': {}, 'pins': {}}
    for index, name in enumerate(PICK_PAIRS):
        out['fit_residual_m'][name] = abs(a * source[index] + b - dest[index]) * local_m_per_pixel
        c, d = fit(ids[ids != index])
        out['leave_one_out_m'][name] = abs(c * source[index] + d - dest[index]) * local_m_per_pixel
    for i, (name, (x, y)) in enumerate(AUTHOR_PIN_TIPS.items()):
        pixel = a * complex(x, y) + b
        world = to_lon_lat([pixel.real, pixel.imag])
        out['pins'][name] = position(world)
        out['pins'][name]['pin_minus_author_endpoint_EN_m'] = ((world - BASE[i]) * METRES_PER_DEGREE).tolist()
    return out


def local_routes():
    portal_ll = to_lon_lat(OPTICAL_PORTAL)
    axis = np.diff(CASTEL_TUNNEL, axis=0)[0]
    cardinal = np.diff(CASTEL_ARROW, axis=0)[0]
    bearing = math.degrees(math.atan2(axis[1], axis[0]) - math.atan2(cardinal[1], cardinal[0]))
    east, north = np.sin(np.deg2rad(bearing)), np.cos(np.deg2rad(bearing))
    historical_shift = np.asarray(HISTORICAL_SHAFT) - HISTORICAL_SOUTH_ENTRANCE
    historical_m = 50 * historical_shift / (HISTORICAL_BAR[1][0] - HISTORICAL_BAR[0][0]) * [1, -1]
    # Both calculations tie on the image-derived portal. Their architectural sources are independent of that image.
    return {
        'optical_portal': position(portal_ll),
        'optical_outer_trench_end': position(to_lon_lat(OPTICAL_TRENCH_SOUTH)),
        'optical_adjacent_enclosure': position(to_lon_lat(OPTICAL_ENCLOSURE_ROOF)),
        'optical_uncertainty_m_heuristic': 3,
        'Hirayama_Fig_2_picks_px': {'page_width': 921, 'bar_50m': HISTORICAL_BAR, 'south_arrow_tip': HISTORICAL_SOUTH_ENTRANCE, 'shaft_symbol': HISTORICAL_SHAFT},
        'Hirayama_Fig_2_portal_to_shaft_EN_m': historical_m.tolist(),
        'Hirayama_Fig_2_tied_shaft': position(portal_ll + historical_m / METRES_PER_DEGREE),
        'Castel_Fig_1_picks_px': {'page_width': 1400, 'north_arrow': CASTEL_ARROW, 'passage_axis_parallel': CASTEL_TUNNEL},
        'Castel_true_bearing_deg': bearing,
        'Castel_text_portal_to_opening_m': 10.30,
        'Castel_Hawass_tied_shaft': position(portal_ll + 10.30 * np.array([east, north]) / METRES_PER_DEGREE),
        'conditional_shaft_uncertainty_m_heuristic': 4,
    }


def author_model(path):
    page = html.unescape(path.read_text(encoding='utf-8'))
    data = json.loads(re.search(r'<script[^>]+data-geometry[^>]*>(.*?)</script>', page, re.S).group(1))
    frame = data['coordinate_frame']
    origin = np.array([frame['longitude_deg'], frame['latitude_deg']])
    registration = data['registration']

    def from_local(local):
        return position(origin + np.asarray(local)[:2] / METRES_PER_DEGREE)

    out = {'frame_note': frame['registration_status'], 'origin_GPMP_EN_m': [frame['origin_easting_m'], frame['origin_northing_m']], 'registration': registration,
           'point_35355_floor': from_local(registration['south']['EN_m']),
           'point_35160_edge': from_local(registration['north']['EN_m']),
           'shaft_A_center': from_local(registration['shaft_A_center_EN_m']), 'meshes': {}}
    for mesh in data['meshes']:
        vertices = np.asarray(mesh['vertices_m'])
        p = [from_local(v) for v in vertices]
        out['meshes'][mesh['name']] = {'level': mesh['level'], 'vertex_mean': from_local(vertices.mean(axis=0)),
             'P_range': [min(x['P'] for x in p), max(x['P'] for x in p)],
             'cross_track_N_range_m': [min(x['cross_track_N_m'] for x in p), max(x['cross_track_N_m'] for x in p)]}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('author_html', type=Path, help='Download the public interactive model HTML first')
    args = parser.parse_args()
    axis_m, axis_px = np.asarray(X50_AXIS_TICKS).T
    screen_fit = np.polyfit(axis_m, axis_px, 1)
    picks = {}
    for p in (0, 120, 143, 148):
        point = BASE[0] + (BASE[1] - BASE[0]) * p / LENGTH
        picks[str(p)] = {'lon_lat': point.tolist(), 'ellipsoid_height_m': float(HEIGHTS[0] + np.diff(HEIGHTS)[0] * p / LENGTH),
                         'radar_azimuth_range_px': np.rint(PIXELS[0] + (PIXELS[1] - PIXELS[0]) * p / LENGTH).astype(int).tolist(),
                         'optical_mosaic_xy_px': to_pixel(point).tolist(),
                         'author_X50_range_only_axis_x_px': float(np.polyval(screen_fit, p)),
                         'nominal_minus_148_equal_intervals_m': float(p * (1 - LENGTH / 148)),
                         'position_if_equal_intervals_lon_lat': (BASE[0] + (BASE[1] - BASE[0]) * p / 148).tolist()}
    gpmp_in_wgs84 = GPMP_MAST_LL + (GPMP_STATIONS - GPMP_MAST_EN) / METRES_PER_DEGREE
    optical = local_routes()
    model = author_model(args.author_html)
    for key in ('Hirayama_Fig_2_tied_shaft', 'Castel_Hawass_tied_shaft'):
        optical[key]['delta_from_author_shaft_P_and_cross_m'] = [optical[key][field] - model['shaft_A_center'][field]
                                                                for field in ('P', 'cross_track_N_m')]
    print(json.dumps({'as_of_utc': '2026-12-14', 'sources': SOURCES, 'nominal_P': picks,
                      'note': 'Latitude and longitude use local affine interpolation over 148 m. Exact 3D Earth-centred chord interpolation changes plan coordinates by under 1 mm.',
                      'line_azimuth_deg': math.degrees(math.atan2(*ALONG)), 'author_x50_axis_ticks_m_x_px': X50_AXIS_TICKS,
                      'GPMP_minus_author_EN_m': ((gpmp_in_wgs84 - BASE) * METRES_PER_DEGREE).tolist(),
                      'existing_map_and_mesh_reference': FROZEN_EXTERNAL_COMPARISONS,
                      'arf_image_tie': tie_author_image(), 'physical_route': optical, 'author_model': model}, indent=2))


if __name__ == '__main__':
    main()

