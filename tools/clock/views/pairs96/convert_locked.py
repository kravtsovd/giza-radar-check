"""Stage B. Translate frozen image-spacing picks using the stated two-layer clock."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
EXPECTATIONS = HERE.parents[3] / 'data/signed/port/expectations.json'
LAYER_METRES = 2.4
TOP_WAVELENGTH_METRES = 0.036858797794585174
DEEP_WAVELENGTH_METRES = 0.08074816571554078


def index(depth):
    return min(depth, LAYER_METRES) / TOP_WAVELENGTH_METRES + max(depth - LAYER_METRES, 0) / DEEP_WAVELENGTH_METRES


def depth_from_index(value):
    split = LAYER_METRES / TOP_WAVELENGTH_METRES
    if value <= split:
        return value * TOP_WAVELENGTH_METRES
    return LAYER_METRES + (value - split) * DEEP_WAVELENGTH_METRES


def geometry():
    by_site = {}
    for block in json.loads(EXPECTATIONS.read_text()):
        for model in block['models']:
            by_site[block['block'].removesuffix('_image'), model['id']] = {
                'clock_hz_per_index': model['phase_fit_nominal_hz'] / index(model['depth_m']),
                'azimuth_m_per_row': block['SLC_geometry_spacing_m_az_rg'][0],
                'slope_cycles_per_m_s': model['main_spatial_wavenumber_slope_cycles_per_m_s'],
                'nominal_hz': model['phase_fit_nominal_hz'],
                'target_height_m': model['port_target_height_m'],
                'surface_height_m': model['modeled_surface_height_m'],
                'target_depth_m': model['depth_m'],
            }
    return by_site


def convert(record, model):
    expected_distance = model['nominal_hz'] / model['slope_cycles_per_m_s']
    expected_rows = expected_distance / model['azimuth_m_per_row']
    peaks = {}
    for metric, peak in record['peaks'].items():
        distance = peak['spacing_rows'] * model['azimuth_m_per_row']
        frequency = distance * model['slope_cycles_per_m_s']
        height = model['surface_height_m'] - depth_from_index(frequency / model['clock_hz_per_index'])
        height_error = height - model['target_height_m']
        # Keep every diagnostic from the frozen quantity except the large control grid.
        peaks[metric] = {**{k: v for k, v in peak.items() if k != 'maxima_row_col_d_power'},
                         'azimuth_offset_m': distance,
                         'offset_error_rows': peak['spacing_rows'] - expected_rows,
                         'azimuth_offset_error_m': distance - expected_distance,
                         'frequency_hz': frequency,
                         'frequency_error_hz': frequency - model['nominal_hz'],
                         'conditional_height_m': height,
                         'height_error_m': height_error,
                         'height_within_two_metres': abs(height_error) <= 2,
                         'joint_hit': abs(height_error) <= 2 and peak['location_win']}
    low, high = record['spacing_min_max_rows']
    in_bounds = low <= expected_rows <= high
    return {**record, 'model': model, 'expected_spacing_rows': expected_rows,
            'expected_spacing_inside_shared_limits': in_bounds, 'peaks': peaks}


def totals(cases):
    summary = defaultdict(dict)
    for mode in ('two_orders', 'single_pair'):
        for case in cases:
            scenario = case['scenario']
            counts = summary[mode].setdefault(scenario, Counter())
            peak = case['peaks'][mode]
            counts['cases'] += 1
            counts['location_wins'] += peak['location_win']
            counts['within_two_metres'] += peak['height_within_two_metres']
            counts['joint_hits'] += peak['joint_hit']
    return summary


def classify_primary(cases):
    outcomes = defaultdict(lambda: defaultdict(list))
    for case in cases:
        outcomes[case['site']][case['scenario']].append(case['peaks']['two_orders']['joint_hit'])
    return {site: {'moving_high_joint_hits': sum(cases['10mm_power_100']),
                   'stationary_high_joint_hits': sum(cases['static_power_100']),
                   'unchanged_joint_hits': sum(cases['unchanged']),
                   'primary_repeat': (all(cases['10mm_power_100']) and not all(cases['static_power_100'])
                                      and not all(cases['unchanged']))}
            for site, cases in outcomes.items()}


if __name__ == '__main__':
    by_site = geometry()
    report = {'geometry_input_sha256': hashlib.sha256(EXPECTATIONS.read_bytes()).hexdigest()}
    for label in ('mixed', 'isolated'):
        power_path = HERE / f'power_{label}.json'
        raw = json.loads(power_path.read_text())
        report[f'power_{label}_sha256'] = hashlib.sha256(power_path.read_bytes()).hexdigest()
        cases = [convert(case, by_site[case['block'], case['site']]) for case in raw['cases']]
        report[label] = {'counts': totals(cases), 'cases': cases}
        if label == 'mixed':
            results = classify_primary(cases)
            report['primary_sites'] = results
            report['passes_three_of_four_sites'] = sum(v['primary_repeat'] for v in results.values()) >= 3
    filename = HERE / 'conversion.json'
    with filename.open('x') as out:
        json.dump(report, out, indent=2)
        out.write('\n')
    print(filename.name, hashlib.sha256(filename.read_bytes()).hexdigest())
    print(json.dumps({'mixed': report['mixed']['counts'], 'isolated': report['isolated']['counts'],
                      'primary_sites': results}, indent=2))
