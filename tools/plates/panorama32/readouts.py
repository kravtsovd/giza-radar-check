"""Derive reported rows and place conditional reference levels on the panorama."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
MARKS = {
    'arrow_tip_on_panorama': [483.5, 463.5],
    'main_zoom_doublet_left': [665, 411],
    'main_zoom_doublet_right': [711, 415],
    'zoom_lower_stripe_elongated_peak': [514, 520],
    'zoom_lower_small_peak': [542, 578],
    'zoom_far_right_peak': [1144, 471],
    'zoom_late_dark_band_left_edge': [1020, 600],
    'zoom_late_dark_band_right_edge': [1090, 600],
}
ZOOM_CROP_CORNERS = [[111, 162], [1257, 771]]
PDF_LEFT_AXIS = [[100, 85.5], [200, 159.5], [300, 233.5], [400, 307.5], [500, 381.5], [600, 454.7]]
GROUND_HYPOTHESES = {
    'slide_peripheral_top_extent': 210,
    'upper_central_bright_band': 294,
}


def pixel_map(xy, model):
    sx, tx, sy, ty = model
    x, y = xy
    return [sx*x + tx, sy*y + ty]


def plot_edges_near(pdf, x):
    raw = pdf[:, round(x), :].astype(int)
    plot_mask = (raw[:,2] - raw[:,0] > 28) & (raw[:,2] > 47)
    bounds = np.flatnonzero(plot_mask)
    return int(bounds[0]), int(bounds[-1])


def main():
    matches = json.loads((HERE/'registration.json').read_text())['registrations']
    zoom_pan = matches['zoom-to-panorama']['map_sx_tx_sy_ty']
    pan_pdf = matches['panorama-to-abstract']['map_sx_tx_sy_ty']
    video_map = matches['video-zoom-to-video-panorama']['map_sx_tx_sy_ty']
    axis_vals, axis_y = np.array(PDF_LEFT_AXIS).T
    axis = np.polyfit(axis_y, axis_vals, 1)
    pdf = np.asarray(Image.open(HERE/'pdf7-000.jpg').convert('RGB'))
    left_head, left_foot = plot_edges_near(pdf, 24)
    rows = {}
    for key, pt in MARKS.items():
        pan_pt = pt if key == 'arrow_tip_on_panorama' else pixel_map(pt, zoom_pan)
        pdf_pt = pixel_map(pan_pt, pan_pdf)
        local_top, local_bottom = plot_edges_near(pdf, pdf_pt[0])
        fraction = (pdf_pt[1] - local_top) / (local_bottom - local_top)
        normalised_y = left_head + fraction*(left_foot-left_head)
        rows[key] = {
            'marked_xy': pt, 'panorama_124_xy': pan_pt, 'abstract_embedded_image_xy': pdf_pt,
            'displayed_axis_index_left_linear': float(np.polyval(axis, pdf_pt[1])),
            'displayed_axis_index_with_top_bottom_edge_linear_correction': float(np.polyval(axis, normalised_y)),
            'local_plot_edges_pdf_y': [local_top, local_bottom],
        }
    arrow_row = MARKS['arrow_tip_on_panorama'][1]
    scenarios = {}
    for name, zero in GROUND_HYPOTHESES.items():
        m_per_px = 648.0 / (arrow_row - zero)
        scenarios[name] = {'assumed_zero_row': zero, 'implied_m_per_image_px': m_per_px,
                           'inferred_row_600m_below_arrow': arrow_row + 600.0/m_per_px}
    strength_count = sum(n['strong_train_count']+n['strong_holdout_count'] for n in matches.values())
    all_count = sum(n['train_count']+n['holdout_count'] for n in matches.values())
    result = {
        'mappings_successful_with_median_holdout_r_above_0_65': sum(
            rec['median_holdout_ncc'] >= .65 for rec in matches.values()
        ),
        'mappings_attempted': len(matches),
        'strong_patches': strength_count,
        'patches_tested': all_count,
        'zoom_factor_relative_to_panorama_xy': [1/zoom_pan[0], 1/zoom_pan[2]],
        'zoom_factor_video_xy': [1/video_map[0], 1/video_map[2]],
        'zoom_crop_in_panorama': [pixel_map(pt,zoom_pan) for pt in ZOOM_CROP_CORNERS],
        'marks': rows,
        'axis_reading': {
            'visible_pdf_tick_labels_and_pixel_rows': PDF_LEFT_AXIS,
            'axis_units': None, 'fitted_tick_units_per_image_row': axis.tolist(),
            'tick_row_visual_error_approx_px': 2,
            'note': 'No units or geological vertical datum on this image. Left-axis labels measure a printed ordinate. Edge-based row normalization is a sensitivity check under simple linear warp, not a surveyed coordinate transform.',
        },
        'conditional_examples_only': scenarios,
    }
    (HERE/'readouts.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['mappings_successful_with_median_holdout_r_above_0_65'], result['mappings_attempted'],
          result['strong_patches'], result['patches_tested'])
    for name, record in rows.items():
        print(name, np.round(record['panorama_124_xy'],2),
              np.round(record['abstract_embedded_image_xy'],2),
              round(record['displayed_axis_index_left_linear'],1),
              round(record['displayed_axis_index_with_top_bottom_edge_linear_correction'],1))
    print(result['conditional_examples_only'])


if __name__ == '__main__':
    main()
