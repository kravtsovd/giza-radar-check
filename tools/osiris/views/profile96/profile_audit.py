"""Post-selection Osiris diagnostics from stored registration traces and maps."""
from pathlib import Path
import json
import os

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get('X50_BASE', '.')).resolve()
LIB = HERE.parents[1]
MAPS = BASE / 'flank_work'
TAG = 'w850_b88d57'
LAYOUTS = {'F1-spatial': ('F1', 'spatial'), 'F2-spatial': ('F2', 'spatial'),
           'r66-spatial': ('r66', 'spatial'), 'F1-signed': ('F1', 'signed-component'),
           'line-mean': ('line', 'mean')}


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as item:
        return {k: item[k] for k in (keys or item.files)}


def stats(x):
    a = np.asarray(x)
    return [float(a.min()), float(np.median(a)), float(a.max())]


def profile_ranks(values, start, width):
    bands = np.convolve(values, np.ones(width), 'valid')
    target = bands[start]
    others = np.delete(bands, start)
    return {'start': start, 'width': width, 'placements': len(bands), 'mass': float(target),
            'competitors_at_least': int((others >= target).sum()), 'best_start': int(bands.argmax()),
            'best_mass': float(bands.max())}


def profile_maps():
    results = {}
    for label, (layout, rule) in LAYOUTS.items():
        source = MAPS / f'raw_{TAG}_{layout}_{rule}_map.npz'
        maps = read_npz(source, ('b0.3', 'b0.3_p5', 'b0.3_p10'))
        checks = {}
        for gate, key in [(1, 'b0.3'), (5, 'b0.3_p5'), (10, 'b0.3_p10')]:
            grid = maps[key][:, 18:]  # 0.1 + 0.05*18 = 1 m.
            values = grid.sum(axis=1, dtype=float)
            score = profile_ranks(values, 120, 29)
            score['P119_P148_mass'] = [float(values[p]) for p in (119, 148)]
            score['P148_fraction_of_target_mass'] = float(values[148] / score['mass'])
            score['margin_over_P119_147'] = float(values[148] - values[119])
            all_bands = np.convolve(values, np.ones(29), 'valid')
            score['margin_over_best_competitor'] = float(all_bands[-1] - all_bands[:-1].max())
            score['adjacent_window_profile_corr'] = float(np.corrcoef(all_bands[1:], all_bands[:-1])[0, 1])
            score['matched_width_trims'] = []
            for trim in (1, 3, 5):
                # Remove the same number of tail positions from each 29-point candidate.
                # Also reduce the allowed placements to the same 121 candidates.
                results_all = np.convolve(values, np.ones(29 - trim), 'valid')[:121]
                target = results_all[-1]
                score['matched_width_trims'].append({'trim': trim, 'width': 29 - trim,
                    'target': float(target), 'placements': len(results_all),
                    'competitors_at_least': int((results_all[:-1] >= target).sum())})
            ending = grid[148] > 0
            score['P148_lit_depths'] = int(ending.sum())
            score['P148_lit_depths_also_lit_at_P147'] = int((ending & (grid[147] > 0)).sum())
            checks[str(gate)] = score
        results[label] = checks
    return results


def spatial_median(data):
    result = data.mean(axis=1)
    for _ in range(100):
        distance = np.linalg.norm(data - result[:, None, :], axis=-1)
        weights = 1 / np.maximum(distance, 1.e-12)
        result = (weights[:, :, None] * data).sum(axis=1) / weights.sum(axis=1)[:, None]
    return result


def reference(raw, rule):
    a = raw[:, :, :2].reshape(2, 10, raw.shape[1], 2).transpose(0, 2, 1, 3)
    if rule == 'spatial':
        return (spatial_median(a[0]) + spatial_median(a[1])) / 2
    value = a.mean(axis=2)
    with np.errstate(divide='ignore'):
        return (np.exp(np.log(abs(a)).mean(axis=2)) * np.sign(value)).mean(axis=0)


def adjacent_correlation(y, trace_start, trace_stop):
    a = y[trace_start:trace_stop]
    mean = a.mean(axis=1, keepdims=True)
    v = a - mean
    norm = np.linalg.norm(v, axis=1)
    denom = norm[1:] * norm[:-1]
    r = (v[1:] * v[:-1].conj()).sum(axis=1).real / denom
    return stats(r)


def temporal(y):
    a = y - y.mean(axis=1, keepdims=True)
    transform = np.fft.fft(a, 4096, axis=1)
    acf = np.fft.ifft(abs(transform) ** 2, axis=1).real[:, :402]
    acf /= acf[:, :1]
    bands = []
    for j in (0, 1, 10, 25, 50, 100, 200, 401):
        bands.append([j, *stats(acf[120:149, j])])
    first_crossing = (acf <= 0).argmax(axis=1)
    first_crossing[first_crossing == 0] = 402
    tau = (acf * (np.arange(402) < first_crossing[:, None])).sum(axis=1) * 2 - 1
    return {'end_strip_acf_lag_min_median_max': bands,
            'end_strip_integrated_positive_ACF_lag_count_capped_401': stats(tau[120:149]),
            'P143_and_P148_positive_ACF_lag_count_capped_401': [float(tau[p]) for p in (143, 148)]}


def projection(base):
    pts = base['pts'][:149]
    spacing = base['spacing']
    geo = json.loads((LIB / 'design.json').read_text())['geo']
    step = (np.array(geo['GCF6'][3:]) - geo['GCF5'][3:]) / geo['line_m']
    metric_step = step * spacing
    rescale = base['s']
    box_probes = {}
    for size in ((24, 32), (128, 128)):
        d = abs(pts[1:] - pts[:-1])
        overlap = np.prod(np.maximum(0, np.array(size) - d) / np.array(size), axis=1)
        # Typical endpoint-strip separation at lag k, using real rounded centers.
        by_lag = {}
        for lag in (1, 2, 5, 9, 10, 28):
            d = abs(pts[120 + lag:149] - pts[120:149 - lag])
            by_lag[str(lag)] = stats(np.prod(np.maximum(0, np.array(size) - d) / np.array(size), axis=1))
        box_probes['x'.join(map(str, size))] = {'adjacent_all_overlap': stats(overlap), 'end_strip_overlap_by_lag': by_lag}
    static_distance = {}
    for depth in (9.9, 10.85, 10.95, 11.10, 12.50, 13.25, 13.55):
        equivalent = depth + (3124 / 1426 - 1) * min(2, depth)
        cycles_per_step = equivalent / rescale[143] * float(base['true_dt']) * .0807 / .0807481657
        pix = float(base['prf']) * cycles_per_step
        static_distance[str(depth)] = {'static_pair_separation_azimuth_pixels': pix,
                                       'static_pair_separation_azimuth_image_m': float(pix * spacing[0]),
                                       'cycles_per_1300_pair_window': cycles_per_step * 1300}
    return {'pixel_spacing_az_range_m': spacing.tolist(), 'step_product_az_range_native_pixels': step.tolist(),
            'step_product_az_range_m': metric_step.tolist(), 'step_product_length_m': float(np.linalg.norm(metric_step)),
            'horizontal_projection_angle_from_negative_range_to_positive_az_degrees':
                float(np.degrees(np.arctan2(metric_step[0], -metric_step[1]))),
            'P120_to_P148_product_az_range_m': ((pts[148] - pts[120]) * spacing).tolist(),
            'phase_scale_min_median_max': stats(rescale),
            'phase_scale_relative_span_percent': float(100 * np.ptp(rescale) / np.median(rescale)),
            'support_overlap': box_probes, 'if_static_interference_beat': static_distance,
            'one_dimensional_850_bin_first_null_az_pixels': float(base['prf']) / 850}


def corrected_tracks(base):
    target = base['raw'][:149, :, :2]
    stats_out = {}
    for label, (layout, rule) in LAYOUTS.items():
        if layout == 'F1':
            ref = reference(base['raw'][-20:], rule)
        elif layout == 'line':
            ref = target.mean(axis=0)
        else:
            path = MAPS / f'raw_{TAG}_{layout}.npz'
            ref = reference(read_npz(path, ('raw',))['raw'], rule)
        y = (target - ref) * base['spacing']
        val = y[..., 0] + 1j * y[..., 1]
        temporal_stats = temporal(val)
        stats_out[label] = {'raw_or_corrected': 'corrected', 'temporal': temporal_stats,
                           'adjacent_trace_correlations': {'P0-119': adjacent_correlation(val, 0, 120),
                               'P120-148': adjacent_correlation(val, 120, 149)}}
    y = target * base['spacing']
    raw = y[..., 0] + 1j * y[..., 1]
    stats_out['uncorrected'] = {'raw_or_corrected': 'original', 'temporal': temporal(raw),
                              'adjacent_trace_correlations': {'P0-119': adjacent_correlation(raw, 0, 120),
                                  'P120-148': adjacent_correlation(raw, 120, 149)}}
    return stats_out


def flank_only_gradient(base):
    """Read original references, estimate a local slope without using target scores."""
    target = base['raw'][:149, :, :2] * base['spacing']
    along = np.linspace(-74, 74, 10)
    # Contrast equal-width endpoint bands instead of fitting an endpoint alone.
    observed = target[139:149].mean(axis=0) - target[:10].mean(axis=0)
    output = {}
    for label in ('F1', 'F2', 'r66'):
        source = base['raw'][-20:] if label == 'F1' else read_npz(
            MAPS / f'raw_{TAG}_{label}.npz', ('raw',))['raw']
        refs = source[:, :, :2].reshape(2, 10, -1, 2) * base['spacing']
        predicted_slopes = (along[None, :, None, None] * refs).sum(axis=1) / (along @ along)
        # Between means of P0-9 and P139-148 the difference in mean P is 139.
        predictions = [139 * p for p in (*predicted_slopes, predicted_slopes.mean(axis=0))]
        results = {}
        for side, predicted in zip(('first', 'second', 'symmetric_mean'), predictions):
            rmse = lambda a: float(np.mean(a**2)**.5)
            results[side] = {'predicted_rms_mm': 1000 * rmse(predicted), 'target_rms_mm': 1000 * rmse(observed),
                             'target_predicted_flattened_correlation': float(np.corrcoef(predicted.ravel(), observed.ravel())[0, 1]),
                             'residual_rms_fraction_of_target': rmse(observed - predicted) / rmse(observed)}
        output[label] = results
    return output


if __name__ == '__main__':
    source = BASE / f'os_work/sweep_raw_{TAG}.npz'
    data = read_npz(source)
    report = {'source': str(source.relative_to(BASE)), 'geometry': projection(data),
              'maps': profile_maps(), 'trace_correlation': corrected_tracks(data),
              'flank_only_gradient': flank_only_gradient(data)}
    (HERE / 'profile_results.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'geometry': report['geometry']['support_overlap'],
                      'rank_p10': {k: v['10'] for k, v in report['maps'].items()},
                      'correlations': {k: v['adjacent_trace_correlations'] for k, v in report['trace_correlation'].items()}},
                     indent=2))
