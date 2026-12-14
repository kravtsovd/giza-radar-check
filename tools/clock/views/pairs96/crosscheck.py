"""Post-lock comparison and a stationary image-plane counterexample."""
from pathlib import Path
from collections import Counter
from statistics import median
import hashlib
import json

from power_only import search, INPUT, HERE, np

CASE_NAMES = {
    'unchanged': 'scene', 'static': 'isolated_0', '1mm': 'isolated_1', '10mm': 'isolated_10',
    'static_power_1': 'mixed_1_0', 'static_power_100': 'mixed_100_0',
    '1mm_power_1': 'mixed_1_1', '1mm_power_100': 'mixed_100_1',
    '10mm_power_1': 'mixed_1_10', '10mm_power_100': 'mixed_100_10',
}


def compare(report, original):
    by_block = {(r['block'].removesuffix('_image'), r['id']): r for r in original['rows']}
    differences = Counter()
    limits = set()
    deviations = {name: [] for name in ('absolute_frequency_hz', 'absolute_label_error_m',
                                         'relative_mixed_peak_power', 'relative_neighbor_to_central_power')}
    total = 0
    for group in ('mixed', 'isolated'):
        for case in report[group]['cases']:
            block, site = case['block'], case['site']
            original_trial = by_block[block, site]['trials'][CASE_NAMES[case['scenario']]]
            high = case['spacing_min_max_rows'][1]
            if high != original_trial['limit']:
                limits.add((block, site, high, original_trial['limit']))
            for ours, theirs in (('two_orders', 'two'), ('single_pair', 'one')):
                a, b = case['peaks'][ours], original_trial[theirs]
                total += 1
                for left, right in (('spacing_rows', 'offset'), ('location_win', 'wins'),
                                    ('height_within_two_metres', 'within_2m'), ('joint_hit', 'both'),
                                    ('rival_offset_row_col', 'neighbor_delta')):
                    differences[left] += a[left] != b[right]
                deviations['absolute_frequency_hz'].append(abs(a['frequency_hz'] - b['frequency_Hz']))
                # Independent report labels height; parent reports depth. Signs are opposite.
                deviations['absolute_label_error_m'].append(abs(a['height_error_m'] + b['label_error_m']))
                if group == 'mixed':
                    deviations['relative_mixed_peak_power'].append(abs(a['score'] / b['power'] - 1))
                deviations['relative_neighbor_to_central_power'].append(
                    abs((a['rival_score'] / a['score']) / (b['best_neighbor_power'] / b['power']) - 1))
    return {'metrics_compared': total, 'disagreements': differences, 'search_limit_differences': sorted(limits),
            'max_deviations': {name: max(values) for name, values in deviations.items()}}


def shifted(source, rows):
    """Shift a reference image without wrapping at the image edge."""
    result = np.zeros_like(source)
    if rows > 0:
        result[rows:] = source[:-rows]
    else:
        result[:rows] = source[-rows:]
    return result


def fixed_point_comb(report):
    results = []
    for case in report['mixed']['cases']:
        if case['scenario'] != '10mm_power_100':
            continue
        block, site = case['block'], case['site']
        row, col = case['centre_row_col']
        geometry = json.loads((INPUT / f'{block}_image.json').read_text())
        source = json.loads((INPUT / f'{block}_image_point.json').read_text())
        site_meta = next(s for s in source['sites'] if s['position']['id'] == site)
        with np.load(INPUT / f'{block}_image.npz', allow_pickle=False) as data:
            background = data['image'][:geometry['native_rows'], col - 17:col + 18].astype(np.complex128)
        with np.load(INPUT / f'{block}_image_point_{site}.npz', allow_pickle=False) as data:
            start = np.searchsorted(data['cols'], col - 17)
            stationary = data['images'][0, :background.shape[0], start:start + 35].astype(np.complex128)
        lowest, highest = case['spacing_min_max_rows']
        highest = min(highest, (len(background) - 1 - row - 34) // 2)
        spacings = np.arange(lowest, highest + 1)
        d = round(case['expected_spacing_rows'])
        # Four fixed scatterers, each at 25 times the reference patch power.
        # The offset is deliberately assigned for this separate identifiability test.
        comb = sum(shifted(stationary, shift) for shift in (-2 * d, -d, d, 2 * d))
        image = background + 5 * site_meta['equal_power_scale'] * comb
        result = search(image, row, 0, spacings)['two_orders']
        results.append({'block': block, 'site': site, 'assigned_spacing_rows': d,
                        'estimated_spacing_rows': result['spacing_rows'], 'location_win': result['location_win'],
                        'central_power': result['score'], 'strongest_neighbor_power': result['rival_score']})
    return results


if __name__ == '__main__':
    frozen = HERE / 'conversion.json'
    original = INPUT / 'independent_peaks.json'
    report = json.loads(frozen.read_text())
    comparison = compare(report, json.loads(original.read_text()))
    example = fixed_point_comb(report)
    finished = {'frozen_conversion_sha256': hashlib.sha256(frozen.read_bytes()).hexdigest(),
                'reference_result_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
                'reference_comparison': comparison,
                'stationary_comb': {'count': len(example),
                                    'joint_matches': sum(r['assigned_spacing_rows'] == r['estimated_spacing_rows']
                                                         and r['location_win'] for r in example),
                                    'cases': example}}
    with (HERE / 'crosscheck.json').open('x') as out:
        json.dump(finished, out, indent=2)
        out.write('\n')
    print(json.dumps({**comparison, 'stationary_comb_joint_matches': finished['stationary_comb']['joint_matches']}, indent=2))
