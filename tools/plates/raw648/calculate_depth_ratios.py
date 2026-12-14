"""Test alternative readings of the pixel ratio, leaving physical calibration unspecified."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image

from measure_registration import apply


HERE = Path(__file__).resolve().parent
OBSERVATIONS = HERE / 'observations.json'
REFERENCE_HEIGHT_M = 137.0
CLAIM_M = 648.0


def depth_ratio(apex_y, ground_y, landing_y):
    return REFERENCE_HEIGHT_M * (landing_y - ground_y) / (ground_y - apex_y)


def bounding_ratio(apex, ground, landing, errors):
    combinations = itertools.product(
        *[(row - error, row + error) for row, error in zip((apex, ground, landing), errors)]
    )
    values = [depth_ratio(*elements) for elements in combinations]
    return [min(values), max(values)]


def case(apex, ground, landing, errors):
    return {
        'apex_y': apex, 'ground_y': ground, 'landing_y': landing,
        'depth_equivalent_m': depth_ratio(apex, ground, landing),
        'illustrative_pixel_pick_bounds_m': bounding_ratio(apex, ground, landing, errors),
        'pixel_pick_halfwidths': list(errors),
        'required_ground_y_for_648': (REFERENCE_HEIGHT_M * landing + CLAIM_M * apex)
        / (REFERENCE_HEIGHT_M + CLAIM_M),
        'depth_m_per_ground_px': -REFERENCE_HEIGHT_M * (landing-apex) / (ground-apex)**2,
    }


def patch_median(image, rectangle, q):
    x0, x1, y0, y1 = rectangle
    green = image[y0:y1, x0:x1, 1]
    ys, xs = np.where(green >= np.quantile(green, q))
    return np.array([[float(np.median(xs) + x0), float(np.median(ys) + y0)]])


def main():
    obs = json.loads(OBSERVATIONS.read_text())
    reg = json.loads((HERE / 'registrations.json').read_text())
    models = {(p['from'], p['to']): p for p in reg['registrations']}
    raw = np.asarray(Image.open(HERE / 'opus-80.png').convert('RGB'))
    patches = {}
    for name, rect in obs['clean_color_panel_80']['patch_boxes'].items():
        all_pts = {}
        for quantile in (0.95, 0.99, 0.999):
            point = patch_median(raw, rect, quantile)
            full = {'80': point[0].tolist()}
            for target in (82, 83, 91):
                args = models[80, target]
                for mode in ('simple', 'projective'):
                    full[f'{target}_{mode}'] = apply(args[mode], point)[0].tolist()
            all_pts[str(quantile)] = full
        patches[name] = all_pts

    wide = obs['wide_panel_91']
    drawn_apex_y = wide['annotated_apex'][1]
    drawn_ground_y = np.mean([wide['upper_frame_xy']['left'][1], wide['upper_frame_xy']['right'][1]])
    visible_apex_y = patches['visible_central_crest']['0.99']['91_simple'][1]
    cases = {}
    for name, points in patches.items():
        if name.startswith('lower_patch'):
            y = points['0.99']['91_simple'][1]
            cases[name] = {
                'sketch_apex_and_base': case(drawn_apex_y, drawn_ground_y, y, (2, 2, 4)),
                'raster_crest_and_same_sketched_base': case(visible_apex_y, drawn_ground_y, y, (3, 2, 4)),
                'sketch_apex_base_depth_equivalents_by_patch_percentile': {
                    q: depth_ratio(drawn_apex_y, drawn_ground_y, mapped['91_simple'][1])
                    for q, mapped in points.items()
                },
            }

    contrast = obs['higher_contrast_panel_83']
    alt_ground_y = contrast['black_line_centre_turn_xy_approx'][1]
    alt_crest_y = patches['visible_central_crest']['0.99']['83_simple'][1]
    alt_y = patches['lower_patch_right']['0.99']['83_simple'][1]
    contrasts = {
        'raster_crest_and_black_line_turn': case(alt_crest_y, alt_ground_y, alt_y, (4, 2, 5)),
        'drawn_apex_and_black_line_turn': case(contrast['black_line_apex_xy_approx'][1], alt_ground_y, alt_y, (3, 2, 5)),
    }
    frame = {}
    for side, (_, landing) in wide['lower_frame_xy'].items():
        ground = wide['upper_frame_xy'][side][1]
        frame[side] = case(drawn_apex_y, ground, landing, (2, 2, 2))
    brackets = {}
    for key in ('wide_panel_91', 'narrow_panel_92'):
        panel = obs[key]
        upper = panel['bracket_y']['137m']
        lower = panel['bracket_y']['648m']
        total = panel['bracket_y']['785m']
        err = panel['bracket_pick_precision_px_each']
        h, d, t = [y1 - y0 for y0, y1 in (upper, lower, total)]
        brackets[key] = {
            'lengths_px_137_648_785m': [h, d, t],
            'expected_648_length_if_137_length_held_px': CLAIM_M * h / REFERENCE_HEIGHT_M,
            'lower_bracket_equivalent_m': d * REFERENCE_HEIGHT_M / h,
            'pick_bounds_m': [
                (d - 2 * err) * REFERENCE_HEIGHT_M / (h + 2 * err),
                (d + 2 * err) * REFERENCE_HEIGHT_M / (h - 2 * err),
            ],
            'depth_inferred_from_785_bracket_minus_137_m': t * REFERENCE_HEIGHT_M / h - REFERENCE_HEIGHT_M,
        }
    values, ticks = np.array(obs['axis_panel_82']['tick_label_y_centres']).T
    y_per_tick, y_zero = np.polyfit(values, ticks, 1)
    # Convert rows on the 91 screenshot to positions on the numbered 82 axis,
    # by inverting one registered image mapping and applying the other.
    m80_to_91 = models[80, 91]['simple']
    m80_to_82 = models[80, 82]['simple']

    def local_unlabelled_axis(y91):
        y80 = (y91 - m80_to_91[5]) / (m80_to_91[4]/500) + 400
        y82 = apply(m80_to_82, np.array([[400.0, y80]]))[0, 1]
        return (y82 - y_zero) / y_per_tick

    axes = {
        'numbered_axis_units': None,
        'y_px_per_axis_unit': y_per_tick,
        'axis_numeric_zero_y': y_zero,
        'fit_rms_px': float(np.std(ticks - (values * y_per_tick + y_zero))),
        'mapped_equivalents_to_unlabelled_axis': {
            'drawn_apex': local_unlabelled_axis(drawn_apex_y),
            'visible_crest': local_unlabelled_axis(visible_apex_y),
            'drawn_ground': local_unlabelled_axis(drawn_ground_y),
            'marked_bright_patches': {
                name: local_unlabelled_axis(points['0.99']['91_simple'][1])
                for name, points in patches.items() if name.startswith('lower_patch')
            },
            'lower_bracket_tip': local_unlabelled_axis(wide['bracket_y']['648m'][1]),
        },
    }
    output = {
        'observations_sha256': hashlib.sha256(OBSERVATIONS.read_bytes()).hexdigest(),
        'reference_height_assumed_m': REFERENCE_HEIGHT_M,
        'limits': 'Every apparent metre value is conditional on selected 2D rows and a single shared linear vertical conversion. Pick bounds cover stated image reading uncertainties and do not model archaeological or SAR depth accuracy.',
        'raster_patches': patches,
        'candidate_ratios_wide': cases,
        'candidate_ratios_higher_contrast': contrasts,
        'paired_frame_corner_ratios_wide': frame,
        'dimension_arrow_ratios': brackets,
        'numbered_axis_fit': axes,
    }
    (HERE / 'depth_ratios.json').write_text(json.dumps(output, indent=2) + '\n')
    for name, results in cases.items():
        print(name,
              'wide row', round(results['sketch_apex_and_base']['landing_y'], 1),
              'diagram-based', round(results['sketch_apex_and_base']['depth_equivalent_m'], 1),
              'crest-based', round(results['raster_crest_and_same_sketched_base']['depth_equivalent_m'], 1),
              'crest base needed', round(results['raster_crest_and_same_sketched_base']['required_ground_y_for_648'], 1))
    for name, results in frame.items():
        print('frame', name, round(results['depth_equivalent_m'], 1))
    for name, results in contrasts.items():
        print('alternate base', name, round(results['depth_equivalent_m'], 1))
    for name, results in brackets.items():
        print('bracket', name, round(results['lower_bracket_equivalent_m'], 1),
              np.round(results['pick_bounds_m'], 1))
    print('unlabelled axis ticks', axes)


if __name__ == '__main__':
    main()
