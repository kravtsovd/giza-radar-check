#!/usr/bin/env python3
"""Audit the Osiris route using the north rim, masonry edge and archival images."""
import itertools
import json
import math

import numpy as np


SOURCES = {
    'excavation_plan': 'https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=11',
    'excavation_section': 'https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=13',
    'AERA_vector_map': 'https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf#page=3',
    'survey_notebook': 'https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations',
    'Hassan_p19_Khufu': 'https://gizamedia.rc.fas.harvard.edu/images/MFA-images/Giza/GizaImage/full/library/hassan_giza_10.pdf#page=28',
    'aerial_catalog': 'https://gizapyramids.org/static/html/air.jsp',
    'aerial_1936': 'https://gizapyramids.org/static/html/khafre1936zoomify.jsp',
    'aerial_1999': 'https://gizapyramids.org/static/html/giza1999zoomify.jsp',
    'esri': 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{row}/{column}',
    'north_looking_photo': 'https://www.towers-online.co.uk/graphics/v6.jpg',
    'original_photo_caption': 'https://www.towers-online.co.uk/pages/shafted.htm',
    'frozen_X50_line': 'https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json',
    'comparison_model': 'https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html',
}
P0 = np.array([31.13380073, 29.97589267])
P_ENDPOINT = np.array([31.13527728, 29.97554280])
METRES_PER_DEGREE = np.array([96505, 110852])
CHORD = (P_ENDPOINT - P0) * METRES_PER_DEGREE
EASTWARD = CHORD / np.linalg.norm(CHORD)
NORTHWARD = np.array([-EASTWARD[1], EASTWARD[0]])
LENGTH = 147.685

# None of these five landmarks are in the portal, enclosure or roof alignment being assessed.
CONTROL_NAMES = ['north rectangular quarry', 'west cut south of the causeway', 'east cut south of the causeway',
                 'small square on the causeway to the west', 'small square on the causeway to the east']
MODERN_ESRI_PX = np.array([[47,242],[28,452],[180,460],[148,347.5],[331.5,406]])
ARCHIVAL_CROPS = {
    '1936': {'identifier': 'khafre_causeway', 'zoom': 4, 'crop_origin_xy': [100,1570],
             'px': [[406,191],[130,187],[148,376],[286,327],[240,563]]},
    '1999': {'identifier': 'giza1999', 'zoom': 5, 'crop_origin_xy': [1700,2850],
             'px': [[747,169],[578,147],[575,264],[666,243],[622,389]]},
}
ESRI_ORIGIN = np.array([307487,216348]) * 256
ESRI_SIZE = 2 ** 27
AERA_P143_CROSS = {'north': -2.96429, 'south': -12.32746}
PLAN_1600_PX = {'bar_2m': [[519,549],[734,550]], 'axis_up_passage': [[360,609],[830,607]],
                'north_arrow': [[587,488],[684,472]], 'b_line': [[946,613],[946.5,766]],
                'a_line': [[835,608],[835,764]],
                'shaft_rim': [[1084,433],[1286,422],[1306.5,648],[1108.5,670]]}
SECTION_1500_PX = {'bar_10m': [[498,1261],[764,1261]], 'south_construction_edge_x': 338.5,
                    'vertical_shaft_opening_left_right_x': [375.6,425.7], 'outer_roof_edge_x': 312.5}
V6_PX = {'horizontal_parallel_bars': [[(33,143),(440,71)],[(115,300),(455,284)],[(117,415),(465,422)]],
          'vertical_parallel_bars': [[(448,76),(474,479)],[(288,124),(277,410)],[(369,97),(357,413)],[(230,0),(200,275)]],
          'cage_front_panel': [(117,415),(465,422)], 'clear_north_daylight_width': [(529,399),(588,399)]}
STRIP_FEATURES = {'1936_and_1999_narrow_dark_linear_edge': [-6.2, -5.1],
                  '1936_and_1999_north_dark_scar_rise': [-1.1, 0.7],
                  '1936_and_1999_rectangular_feature_approx_centroid': [145.4, -17.7],
                  'approx_north_scar_extent_P': [136, 155]}


def plan_coords(p, offset):
    en = p / LENGTH * CHORD + offset * NORTHWARD
    return (P0 + en / METRES_PER_DEGREE).tolist()


def coord_from_pixels(xy):
    x, y = (ESRI_ORIGIN + np.asarray(xy)) / ESRI_SIZE
    y_rad = math.atan(math.sinh(math.pi * (1 - 2*y)))
    return np.array([x * 360 - 180, math.degrees(y_rad)])


def photo_registration():
    target = np.c_[MODERN_ESRI_PX, np.ones(len(MODERN_ESRI_PX))]
    origin = coord_from_pixels([240,360])
    pixel_ground = np.linalg.norm((origin - coord_from_pixels([240,361])) * METRES_PER_DEGREE)
    for crop in ARCHIVAL_CROPS.values():
        source = np.asarray(crop['px'])
        affine, *_ = np.linalg.lstsq(target, source, rcond=None)
        inv = np.linalg.inv(affine[:2])
        res = (target @ affine - source) @ inv * pixel_ground
        leave_one_out = []
        for i in range(len(source)):
            keep = np.arange(len(source)) != i
            fit = np.linalg.lstsq(target[keep], source[keep], rcond=None)[0]
            r = (target[i] @ fit - source[i]) @ np.linalg.inv(fit[:2])
            leave_one_out.append(float(np.linalg.norm(r) * pixel_ground))
        crop['modern_ESRI_xy1_to_crop_xy_affine'] = affine.tolist()
        crop['residual_per_control_m'] = np.linalg.norm(res, axis=1).tolist()
        crop['leave_one_out_m'] = leave_one_out
    return {'modern_origin_z_row_col': [19, 216348, 307487], 'modern_control_xy': MODERN_ESRI_PX.tolist(),
            'names': CONTROL_NAMES, 'images': ARCHIVAL_CROPS}


def masonry_tie():
    points = {name: np.asarray(xy, dtype=float) for name, xy in PLAN_1600_PX.items()}
    center = points['shaft_rim'].mean(axis=0)
    b = points['b_line'].mean(axis=0)
    pixels_per_m = np.linalg.norm(np.diff(points['bar_2m'], axis=0)) / 2
    along_vec = np.diff(points['axis_up_passage'], axis=0)[0]
    along_vec /= np.linalg.norm(along_vec)
    b_a = float((b - points['a_line'].mean(axis=0)) @ along_vec / pixels_per_m)
    shift = float((center - b) @ along_vec / pixels_per_m)
    north_fig = np.diff(points['north_arrow'], axis=0)[0]
    north_fig /= np.linalg.norm(north_fig)
    compass_e = np.array([-north_fig[1], north_fig[0]])
    world = np.array([along_vec @ compass_e, along_vec @ north_fig])
    transverse_shift = float(shift * (world @ NORTHWARD))
    section = SECTION_1500_PX
    section_pixels_per_m = np.diff(section['bar_10m'], axis=0)[0][0] / 10
    sec_shift = (np.mean(section['vertical_shaft_opening_left_right_x']) - section['south_construction_edge_x']) / section_pixels_per_m
    cases = {'AERA_southern_polygon': AERA_P143_CROSS['south'], 'narrow_archival_line': -5.7,
             'outer_modern_break_south_of_road': -20.0}
    return {'fig1_picks_px': PLAN_1600_PX, 'fig2_picks_px': section, 'shaft_center_on_fig1_px': center.tolist(),
            'fig1_b_to_A_parallel_m': shift, 'fig1_a_to_b_parallel_m': b_a,
            'fig2_edge_to_shaft_m': float(sec_shift), 'minimum_north_passage_trace_beyond_shaft_center_m': float((1383 - center[0]) / pixels_per_m),
            'fig1_bearing_deg': math.degrees(math.atan2(*world)), 'x50_cross_track_north_shift_m': transverse_shift,
            'candidate_route_edges_cross_m': cases,
            'candidate_shaft_if_edges_are_b_m': {key: val + transverse_shift for key,val in cases.items()},
            'edge_b_required_if_shaft_at_minus2_minus11': [-2-transverse_shift, -11-transverse_shift]}


def vanishing_point(segments):
    lines = np.array([np.cross([*a,1],[*b,1]) for a,b in segments], dtype=float)
    lines /= np.linalg.norm(lines[:,:2], axis=1)[:,None]
    return np.linalg.lstsq(lines[:,:2], -lines[:,2], rcond=None)[0]


def north_image_scale():
    mid = np.array([320,240])
    h_bar = V6_PX['horizontal_parallel_bars']
    v_bar = V6_PX['vertical_parallel_bars']

    def get_scale(h, v):
        a, b = vanishing_point(h)-mid, vanishing_point(v)-mid
        f = math.sqrt(-a@b)
        axis = np.cross([*a, f],[*b, f])
        axis = axis / np.linalg.norm(axis) * np.sign(axis[2])

        def plane_depth_per_width(px):
            rays = np.c_[np.asarray(px)-mid, np.repeat(f, 2)]
            rays /= (rays @ axis)[:,None]
            return 1 / np.linalg.norm(np.diff(rays, axis=0))

        return f, plane_depth_per_width(V6_PX['cage_front_panel']), plane_depth_per_width(V6_PX['clear_north_daylight_width'])

    f, gate, door = get_scale(h_bar,v_bar)
    subsets = [get_scale(a,b) for a,b in itertools.product(itertools.combinations(h_bar,2), itertools.combinations(v_bar,3))]
    cam_scenarios = {str(width): width*door - 2.2*gate - 1.25 for width in (.65,.85,1.0,1.2,1.4,1.5)}
    return {'picks_in_original_640_480_photo': V6_PX, 'focal_length_px_fit': f,
            'leave_one_bar_out_focal_length_px_extrema': [min(i[0] for i in subsets),max(i[0] for i in subsets)],
            'depth_per_meter_physical_width': {'gate_panel': gate, 'north_aperture': door},
            'conditional_given_2_2m_panel_and_1_25m_center_setback': cam_scenarios,
            'required_aperture_given_north_exit_offset_0_9_m': {str(shaft): ((.9-shaft)+2.2*gate+1.25)/door for shaft in (-2,-11)},
            'limits': 'Door opening width and position, cage width, and cage-to-shaft setback are unmeasured. Same crosswise plane orientation and centred principal point are assumptions.'}


def main():
    survey = masonry_tie()
    survey['candidate_AERA_tied_shaft_lon_lat_at_P143'] = plan_coords(143, survey['candidate_shaft_if_edges_are_b_m']['AERA_southern_polygon'])
    print(json.dumps({'as_of_utc': '2026-12-14', 'sources': SOURCES,
          'original_coordinate_convention': {'P0_and_GCF6_lon_lat': [P0.tolist(),P_ENDPOINT.tolist()],
               'GCF6_at_P': LENGTH, 'positive_cross_track': 'north'},
          'historical_optical_registration': photo_registration(), 'strip_manual_feature_ranges': STRIP_FEATURES,
          'archaeological_masonry_edge_tie': survey, 'north_view_sensitivity_only': north_image_scale()}, indent=2))


if __name__ == '__main__':
    main()
