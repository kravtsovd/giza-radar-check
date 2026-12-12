#!/usr/bin/env python3
"""Replay the LNGS hall-axis check from manual digitizations and the fixed video protocol."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CHECK = HERE
INPUT_HASHES = {
    'protocol.json': '5004defb3ea261a9657a19378d62ef46672f08874200b4001f7ca628900bf063',
    'review.json': 'bbc1f8eee93009d53873b9e6bac2d45c9bbe8b112bbeeb57cac15d07788988d5',
    'inspection/v2-07.png': '75cce19bd8b323122ec8cb07401d5ed0918bb2d29c78f902a7624057abdbcf30',
    'inspection/v2-13.png': '77ba12bdedc90d55f552d92b3d99493940e5b755fe43bb81880c39d2d1fc00eb',
}

# Use the widened hall walls and the first edge of an open intersection.
# The continued B end tests the other visible shoulder across that intersection.
PLANS = {
    'haffke_2011': {
        'source': 'https://arxiv.org/pdf/1101.5298v3#page=1',
        'doi': 'https://doi.org/10.1016/j.nima.2011.04.027',
        'figure': 'Figure 1, PDF page 1, embedded JPEG 788 x 451',
        'pdf_sha256': '000b93bdd31ccd789083134b4bd7b00797b8ad9abab6ac89a871a5945851c567',
        'extract': 'pdfimages -f 1 -l 1 -j source.pdf figure (figure-003.jpg)',
        'figure_sha256': 'c646a5ac3d2c9297e52e0c144173759cc0cc3ef0706b8fff05256322bcb9863b',
        'scale_bar_xy': [[621, 269], [657, 269]],
        'scale_bar_m': 25,
        'wall_width_samples_x_and_y': [[270, 290, 335], [377, 399, 210], [484, 517, 176]],
        'axes_xy': [[[280, 365.5], [280, 233.5]], [[388, 291], [388, 133]], [[500.5, 271.5], [500.5, 127]]],
        'continued_b_near_y': 316.5,
    },
    'amoruso_1997': {
        'source': 'https://www.annalsofgeophysics.eu/index.php/annals/article/download/3841/3905#page=4',
        'doi': 'https://doi.org/10.4401/ag-3841',
        'figure': 'Figure 2, printed p. 998, PDF page 4 rendered at 200 dpi (1434 x 2023)',
        'pdf_sha256': '17d3b33fcff2eb359dd07b1197c9d89c8b6168dc4a83bb42ec2f033c48850485',
        'extract': 'pdftoppm -f 4 -l 4 -r 200 -png -singlefile source.pdf page4',
        'render_size_px': [1434, 2023],
        'label_note': 'The A, B, C printed elsewhere in Figure 2 label instrument monuments. The three wide hall outlines are identified by their correspondence to the explicitly labeled Haffke plan.',
        'scale_bar_xy': [[830, 271], [1009, 271]],
        'scale_bar_m': 100,
        'wall_width_samples_x_and_y': [[557, 584, 705], [702, 731, 480], [847, 891, 460]],
        'axes_xy': [[[570.5, 736.5], [570.5, 553.5]], [[716.5, 635.5], [716.5, 420.5]], [[869, 608.5], [869, 411.5]]],
        'continued_b_near_y': 670,
    },
}
STANDALONE = [[[251, 448], [343, 408]], [[355, 469], [478, 415]], [[453, 485], [549, 441]]]
DISPLAY_CAPS = [[[249, 331], [319, 271]], [[300, 336], [386, 253]], [[348, 343], [419, 279]]]
POTENZA_LENGTH_WIDTH_M = [[100, 15], [126, 15], [100, 18]]
MODELS = ('similarity', 'affine', 'projective')
OUTER = [0, 2]


def norm(points, axis=None):
    return np.linalg.norm(points, axis=axis)


def rounded(value):
    return np.round(value, 6).tolist()


def array(values):
    return np.asarray(values, dtype=float)


def apply(matrix, points):
    xyw = np.c_[points, np.ones(len(points))] @ matrix.T
    return xyw[:, :2] / xyw[:, 2:]


def fit(model, source, target):
    """Fit four ordered endpoints. This function never receives the middle hall."""
    a = source.reshape(4, 2)
    b = target.reshape(4, 2)
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    a0, b0 = a - mean_a, b - mean_b
    matrix = np.eye(3)
    if model == 'similarity':
        u, _, vt = np.linalg.svd(a0.T @ b0)
        parity = np.diag([1, np.linalg.det(u @ vt)])
        rotation = u @ parity @ vt
        scale = ((a0 @ rotation) * b0).sum() / (a0 ** 2).sum()
        matrix[:2, :2] = (scale * rotation).T
        matrix[:2, 2] = mean_b - matrix[:2, :2] @ mean_a
    elif model == 'affine':
        matrix[:2] = np.linalg.lstsq(np.c_[a0, np.ones(4)], b0, rcond=None)[0].T
        matrix[:2, 2] += mean_b - matrix[:2, :2] @ mean_a
    else:
        scale_a = np.sqrt(2) / norm(a0, axis=1).mean()
        scale_b = np.sqrt(2) / norm(b0, axis=1).mean()
        normalize_a = np.eye(3)
        normalize_b = np.eye(3)
        normalize_a[:2] *= scale_a
        normalize_b[:2] *= scale_b
        normalize_a[:2, 2] = -scale_a * mean_a
        normalize_b[:2, 2] = -scale_b * mean_b
        equations = []
        for (x, y), (u, v) in zip(a0 * scale_a, b0 * scale_b):
            equations.extend([[x, y, 1, 0, 0, 0, -u*x, -u*y, -u], [0, 0, 0, x, y, 1, -v*x, -v*y, -v]])
        _, _, vh = np.linalg.svd(equations)
        matrix = np.linalg.inv(normalize_b) @ vh[-1].reshape(3, 3) @ normalize_a
    return matrix / matrix[2, 2]


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(delta ** 2, axis=-1))))


def scores(predicted, observed):
    direction = observed[1] - observed[0]
    axis = direction / norm(direction)
    normal = np.array([-axis[1], axis[0]])
    predicted_direction = predicted[1] - predicted[0]
    angle = np.degrees(np.arctan2(normal @ predicted_direction, axis @ predicted_direction))
    errors = predicted - observed
    return {
        'endpoint_rms_px': round(rms(errors), 6),
        'endpoint_distances_px': rounded(norm(errors, axis=1)),
        'axis_midpoint_error_px': round(float(norm(errors.mean(axis=0))), 6),
        'midpoint_along_px': round(float(errors.mean(axis=0) @ axis), 6),
        'midpoint_cross_px': round(float(errors.mean(axis=0) @ normal), 6),
        'endpoint_cross_px': rounded(errors @ normal),
        'angle_error_deg': round(float(angle), 6),
        'predicted_length_px': round(float(norm(predicted_direction)), 6),
        'observed_length_px': round(float(norm(direction)), 6),
        'length_ratio': round(float(norm(predicted_direction) / norm(direction)), 6),
    }


def plan_cases():
    for name, plan in PLANS.items():
        main = array(plan['axes_xy'])
        scale = plan['scale_bar_m'] / norm(np.diff(plan['scale_bar_xy'], axis=0)[0])
        yield name + '/shoulders', main
        continued = main.copy()
        continued[1, 0, 1] = plan['continued_b_near_y']
        yield name + '/continued_b_end', continued
        lengths = array(POTENZA_LENGTH_WIDTH_M)[:, 0] / scale
        offsets = np.c_[np.zeros(3), lengths / 2]
        centers = main.mean(axis=1)
        yield name + '/table_1_lengths_at_shoulder_midpoints', np.stack((centers + offsets, centers - offsets), axis=1)
    main = array(PLANS['haffke_2011']['axes_xy'])
    null = main.copy()
    null[1] = main[OUTER].mean(axis=0)
    yield 'haffke_2011/even_interpolation_baseline', null
    swapped = main.copy()
    swapped[OUTER] = main[OUTER[::-1]]
    yield 'haffke_2011/swapped_outer_correspondence', swapped


def predictions(protocol):
    traces = protocol['centerlines_xy']
    targets = {
        'video_protocol': array([traces['hall_left'], traces['hall_right']]),
        'video_cap_retrace': array(DISPLAY_CAPS)[OUTER],
        'standalone_art': array(STANDALONE)[OUTER],
    }
    for target_name, target in targets.items():
        cases = list(plan_cases())
        if target_name != 'standalone_art':
            cases.append(('standalone_art/same_hall_labels', array(STANDALONE)))
        for case_name, source in cases:
            for model in MODELS:
                a, b = source[OUTER], target
                matrix = fit(model, a, b)
                anchor_error = rms(apply(matrix, a.reshape(4, 2)) - b.reshape(4, 2))
                if model == 'projective':
                    assert anchor_error < 1e-7
                    hall_points = source.reshape(6, 2)
                    denominator = np.c_[hall_points, np.ones(6)] @ matrix[2]
                    assert np.all(denominator * denominator[0] > 0), 'Projective pole in hall span'
                result = {
                    'target': target_name,
                    'plan_or_control': case_name,
                    'model': model,
                    'outer_anchor_rms_px': round(anchor_error, 6),
                    'predicted_b_xy': rounded(apply(matrix, source[1])),
                }
                yield result, matrix, source, target


def digitization_sensitivity(model, source, target, observed, plan_px):
    rng = np.random.default_rng(2718)
    metrics = []
    for _ in range(512):
        noisy_source = source + rng.uniform(-plan_px, plan_px, source.shape)
        noisy_target = target + rng.uniform(-3, 3, target.shape)
        noisy_observed = observed + rng.uniform(-3, 3, observed.shape)
        matrix = fit(model, noisy_source[OUTER], noisy_target)
        sample = scores(apply(matrix, noisy_source[1]), noisy_observed)
        metrics.append([sample[key] for key in ('endpoint_rms_px', 'axis_midpoint_error_px', 'angle_error_deg', 'length_ratio')])
    return dict(zip(('endpoint_rms_px', 'axis_midpoint_error_px', 'angle_error_deg', 'length_ratio'),
                    rounded(np.percentile(metrics, [5, 50, 95], axis=0).T)))


def physical_geometry(plan):
    axes = array(plan['axes_xy'])
    widths = np.diff(array(plan['wall_width_samples_x_and_y'])[:, :2], axis=1)[:, 0]
    assert np.all(widths > 0)
    centers = axes.mean(axis=1)
    scale = plan['scale_bar_m'] / norm(np.diff(plan['scale_bar_xy'], axis=0)[0])
    lengths = norm(axes[:, 1] - axes[:, 0], axis=1) * scale
    return {
        'metres_per_figure_px': round(float(scale), 6),
        'hall_order': ['A', 'B', 'C'],
        'shoulder_lengths_m': rounded(lengths),
        'continued_b_length_m': round(float((plan['continued_b_near_y'] - axes[1, 1, 1]) * scale), 6),
        'sampled_plan_widths_m': rounded(widths * scale),
        'adjacent_lateral_axis_spacings_m': rounded(np.diff(centers[:, 0]) * scale),
        'b_axis_midpoint_from_a_c_midpoint_page_up_m': round(float((centers[OUTER, 1].mean() - centers[1, 1]) * scale), 6),
    }


def art_geometry(axes):
    vectors = axes[:, 1] - axes[:, 0]
    angles = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    return {
        'axis_lengths_px': rounded(norm(vectors, axis=1)),
        'angles_from_pixel_x_toward_pixel_y_deg': rounded(angles),
        'angle_span_deg': round(float(np.ptp(angles)), 6),
    }


def assessable_fraction(points, protocol):
    # Pixel footprint only. The color observable belongs to the separate review.
    along = (np.arange(200) + 0.5) / 200
    samples = points[0] + along[:, None] * (points[1] - points[0])
    x, y = samples.T
    left, top, right, bottom = protocol['raster_bounds_xyxy']
    valid = (left <= x) & (x < right) & (top <= y) & (y < bottom)
    for left, top, right, bottom in protocol['editor_exclusions_xyxy']:
        valid &= ~((left <= x) & (x < right) & (top <= y) & (y < bottom))
    return float(valid.mean())


def read_verified(name):
    data = (CHECK / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT_HASHES[name]:
        raise ValueError(f'Unexpected bytes in {name}')
    return data


def run(predict_only):
    protocol = json.loads(read_verified('protocol.json'))
    computed = list(predictions(protocol))
    if predict_only:
        return [result for result, *_ in computed]

    traces = protocol['centerlines_xy']
    observed = {'video_protocol': array(traces['hall_middle']),
                'video_cap_retrace': array(DISPLAY_CAPS[1]), 'standalone_art': array(STANDALONE[1])}
    results = []
    for result, _, source, target in computed:
        target_name = result['target']
        known_b = observed[target_name]
        predicted_b = array(result['predicted_b_xy'])
        result.update(scores(predicted_b, known_b))
        case = result['plan_or_control']
        if target_name == 'video_protocol' and case.endswith(('/shoulders', '/continued_b_end')) and result['model'] != 'similarity':
            result['digitization_q05_q50_q95'] = digitization_sensitivity(result['model'], source, target, known_b, 2)
        if target_name.startswith('video_'):
            result['b_fraction_inside_clean_raster_excluding_guides'] = assessable_fraction(predicted_b, protocol)
        results.append(result)

    prior_review = json.loads(read_verified('review.json'))
    for filename in INPUT_HASHES:
        if filename.endswith('.png') and (CHECK / filename).exists():
            read_verified(filename)
    video_axes = [traces[key] for key in ('hall_left', 'hall_middle', 'hall_right')]
    output = {
        'title': 'Gran Sasso three-hall geometry check',
        'verdict': {
            'shape': 'The scaled publications and the illustration agree on the broad three-axis shape. The middle axis lies between the two outer axes. Its direction and lateral placement are close under affine and projective transfer.',
            'dimensions': 'The scaled plans give useful approximate spans and separations. The illustration cannot supply a unique metric scale or a precise three-hall overlay. The middle hall endpoint match depends on what counts as the end at an open junction.',
            'video_holdout': 'For the fixed video traces, two plan figures and affine or projective fits give B endpoint RMS errors of 14.7 to 16.3 px using the first shoulder. Extending the open end gives 4.2 to 6.8 px. The alternate cap traces show the same pattern at 12.3 to 13.5 px and 3.8 to 4.7 px, respectively. These ranges are across named model and source choices.',
            'baseline': 'Simple interpolation between outer hall endpoints gives a roughly parallel B but misses its extent and offset, at 18.9 to 19.3 px RMS on the fixed video traces under affine or projective mapping. Swapping A and C is competitive in the first-shoulder projective fit. The axis test alone cannot resolve the handedness of the unlabeled picture.',
            'artwork': 'In both figures, affine and projective fits to the standalone cutaway show the same sensitivity to the open end. Transferring the standalone art directly to the video yields 6.6 to 6.9 px RMS on the fixed traces. That figure reflects landmark and depiction differences between two presentations of the same recognizable cutaway.',
            'raster': 'Predicted B points for both plan contours are inside the exposed color panel at the fixed pose. This confirms pixel availability only. The fit has no color data and gives no evidence of hall recovery from the raster.',
        },
        'scope': 'Three scientific hall axes only. Positions are figure or video pixels. Metres describe relative geometry read from the plan scale bars.',
        'replay': 'Run python3 plan.py from tools/lngs. The display coordinates come from the pinned protocol and manual traces. Two image digests document the archived manual reads. If the PNGs are present, their digests are checked. Add --predict to emit the held-out predictions without scoring.',
        'coordinate_convention': 'Zero-based pixel coordinates, x right, y down. Each axis is ordered from the page-lower or visually near end to the other end. Plan axes run page-up and are treated as parallel. The long wall sample at one cross-section represents plan width. No compass bearing is used.',
        'sources_and_digitization': {
            'plans': PLANS,
            'length_crosscheck': {
                'facility_overview': 'https://www.lngs.infn.it/en/lngs-overview/',
                'overview_nominal_length_width_m': [100, 20],
                'chapter': 'https://doi.org/10.1007/978-3-319-68646-2_16',
                'open_table_1_transcript': 'https://www.academia.edu/36351777/Monitoring_and_maintenance_of_customized_structures_for_underground_environments_The_case_of_Gran_Sasso_National_Laboratory',
                'table_1_hall_length_width_m_abc': POTENZA_LENGTH_WIDTH_M,
            },
            'art': {
                'url': protocol['sources']['standalone_illustration'],
                'author_context': protocol['sources']['author_page'],
                'source_sha256': 'e587b67f4a92467926dba1108e1771592aca4c38463321c55f9d13b333f81731',
                'size_px': [632, 633],
                'axes_xy_left_middle_right': STANDALONE,
                'trace_description': 'Manual centers of near and far rendered hall caps. Visible equipment and cutaway walls have height in an oblique drawing. The center on the visible cap is approximate.'
            },
            'video': {
                'url': protocol['sources']['video']['url'],
                'input_files_sha256': INPUT_HASHES,
                'size_px': [880, 616],
                'protocol_axes_xy_left_middle_right': video_axes,
                'cap_retrace_axes_xy_left_middle_right': DISPLAY_CAPS,
                'trace_description': 'Existing opaque-frame traces are primary. The alternate manual read uses visible cap centers on v2-07.png. v2-13.png displays the underlying color panel with the illustration off.',
            },
        },
        'test_design': {
            'holdout': 'B is excluded from all fits. The left and right drawn halls are assigned to A and C before scoring. The fit uses both endpoints of each outer hall. This is a retrospective geometric holdout. B was visible in the supplied materials.',
            'transforms': 'Orientation-preserving similarity has 4 parameters. Affine has 6 and keeps parallel lines parallel. Projective has 8 with four exact anchors and can converge parallel lines. Outer residuals measure anchor fit only.',
            'assumptions': 'Use the first shoulder of the widened outline at junctions. Extend the open B end to the other visible shoulder as a sensitivity. Apply the independently published Table 1 lengths around the measured midpoints as a second sensitivity. Use the simple average of corresponding outer endpoints and interchange A and C as alternatives.',
            'axis_tip_and_center_scores': 'Compare ordered endpoints and their arithmetic mean in display space. Along and cross errors are signed relative to the observed near-to-far axis. An angular or lateral agreement can coexist with a large longitudinal miss.',
            'jitter': 'Fixed seed 2718 and 512 independent uniform perturbations, +/-2 source image pixels per coordinate and +/-3 target pixels per coordinate. All three halls are perturbed while A and C alone are refit. Quantiles describe this assumed tracing jitter and omit systematic projection and landmark uncertainty.',
            'prediction_only_sha256_before_scoring': '3bfcad7576da9f5ae902a11098e7ab2af1fe00f5f449834a7316fdd72b3c1244',
            'art_transfer': 'The standalone-to-video comparison uses the same four outer landmarks as a positive comparison for the oblique rendering. It does not estimate camera or radar geometry.',
        },
        'scaled_plan_geometry': {name: physical_geometry(plan) for name, plan in PLANS.items()},
        'image_axis_geometry': {
            'standalone_art': art_geometry(array(STANDALONE)),
            'video_protocol': art_geometry(array(video_axes)),
            'video_cap_retrace': art_geometry(array(DISPLAY_CAPS)),
        },
        'limits': [
            'Publication outlines are schematic. The two publications may share drawing ancestry, so they do not constitute independent surveys.',
            'Metre estimates use the printed scale bars and single cross-sections. Differences from the more specific Potenza table can reflect drawing scale and the chosen hall boundary. The continued outline includes a junction; it is not a measured clear hall length.',
            'A similarity fit gives outer residuals of about 22 pixels for the fixed video traces. Affine or projective deformation improves that fit, but the four-anchor projective model has no residual degrees of freedom on A and C.',
            'Widths in the cutaway depend on height, perspective and the exposed wall surfaces. No pixel width from the cutaway was converted to metres.',
            'This is a single, previously known illustration test. The predicted pose is conditioned on the authored art placement and the given endpoints. It cannot identify physical dimensions from the color panel or validate a detection method.',
        ],
        'raster_scope': {
            'description': 'The plan is projected onto video pixels using opaque art anchors. At the fixed predicted pose, geometric footprint coverage checks the existing raster rectangle and editor exclusions on 200 equally spaced segment midpoints. It tests availability of pixels only. Color or ridge support is outside this replay.',
            'prior_registration_readback': [
                {'role': pair['role'], 'eligible': pair['registration']['eligible'],
                 'max_tile_shift_px': pair['registration']['max_shift_magnitude_px']}
                for pair in prior_review['pairs']
            ],
        },
        'comparisons': results,
    }
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict', action='store_true', help='Emit predictions without scoring observed B.')
    args = parser.parse_args()
    print(json.dumps(run(args.predict), indent=2, allow_nan=False))
