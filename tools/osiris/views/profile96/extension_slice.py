"""Compare a narrow predeclared sensitivity slice on stored 149/250-position tracks."""
from pathlib import Path
import json

from profile_audit import BASE, HERE, TAG, read_npz, reference, profile_ranks, np
from scipy.ndimage import binary_opening

# The central 10.95 m was known from #38. This slice is post-selection.
DEPTH = np.round(np.arange(10.45, 11.451, .05), 2)
PAIRS = 1701
WIDTH = 1300


def rolling(values, width):
    cumulative = np.cumsum(values, axis=-1)
    sums = cumulative[..., width - 1:].copy()
    sums[..., 1:] -= cumulative[..., :-width]
    return sums


def harmonic_fit(y, phase, floating):
    """Fit the same harmonic coefficients, optionally removing the intercept."""
    h = np.exp(1j * phase)
    hsum = rolling(h, WIDTH)
    ysum = rolling(y, WIDTH)
    gram = WIDTH - abs(hsum)**2 / WIDTH if floating else WIDTH
    g = rolling(h*h, WIDTH)
    p = rolling(y*h.conj(), WIDTH)
    q = rolling(y*h, WIDTH)
    if floating:
        g -= hsum**2 / WIDTH
        p -= ysum*hsum.conj() / WIDTH
        q -= ysum*hsum / WIDTH
    det = gram*gram - abs(g)**2
    u = (gram*p - g.conj()*q) / det
    v = (gram*q - g*p) / det
    energy = rolling(abs(y)**2, WIDTH)
    sst = energy - abs(ysum)**2 / WIDTH
    error = np.maximum(0., (sst if floating else energy) - (u.conj()*p + v.conj()*q).real)
    penalty = (2*WIDTH - 2) / (2*WIDTH - 6) if floating else (2*WIDTH - 1) / (2*WIDTH - 5)
    score = 1 - penalty * np.divide(error, sst,
                      out=np.full_like(error, 2.), where=sst > 0)
    au, av = abs(u), abs(v)
    ratio = np.divide(abs(au - av), au + av, out=np.zeros_like(det), where=(au + av) > 0)
    return score, ratio


def focus_slice(data, ref, spacing, phase_scale, t, floating=False):
    value = (data[:, :, :2] - ref) * spacing
    z = value[..., 0] + 1j * value[..., 1]
    depth = DEPTH + (3124 / 1426 - 1) * 2
    cells = np.zeros((len(data), len(DEPTH), 402), dtype=np.float32)
    for i, signal in enumerate(z):
        score, ratio = harmonic_fit(signal, np.outer(depth / phase_scale[i], t), floating)
        cells[i] = np.where((score > 0) & (ratio > .30), score, 0.)
    return cells


def summary(cells):
    output = {}
    for width in (5, 10):
        stamp = cells.max(axis=2)
        free = stamp * binary_opening(stamp > 0, structure=np.ones((width, 1), bool))
        series = cells * binary_opening(cells > 0, structure=np.ones((width, 1, 1), bool))
        sync = series.max(axis=2)
        row = {}
        for name, grid in (('per_cell_best_start', free), ('synchronized_run_start', sync)):
            score = profile_ranks(grid.sum(axis=1, dtype=float), 120, 29)
            scope = grid[120:149]
            best_p, best_depth = np.unravel_index(scope.argmax(), scope.shape)
            score['end_strip_peak_position_depth_score'] = [120 + int(best_p), DEPTH[best_depth], float(scope.max())]
            score['P148_mass'] = float(grid[148].sum(dtype=float))
            if len(grid) > 149:
                masses = np.convolve(grid.sum(axis=1, dtype=float), np.ones(29), 'valid')
                score['later_strips_at_least_as_strong'] = int((masses[121:] >= score['mass']).sum())
                score['best_later_start_and_mass'] = [121 + int(masses[121:].argmax()), float(masses[121:].max())]
                score['P149_177_mass'] = float(masses[149])
            row[name] = score
        output[str(width)] = row
    return output


if __name__ == '__main__':
    main = read_npz(BASE / f'os_work/sweep_raw_{TAG}.npz')
    full = read_npz(BASE / 'extension_work/extended_F.npz', ('raw', 'pts', 'first', 'prf', 'spacing'))
    np.testing.assert_allclose(main['first'], full['first'] + 402, atol=1.e-12)
    np.testing.assert_array_equal(main['spacing'], full['spacing'])
    np.testing.assert_array_equal(main['pts'][:149], full['pts'][:149])
    np.testing.assert_array_equal(main['pts'][-20:], full['pts'][-20:])
    original = main['raw'][:149]
    extension = full['raw'][:250, 402:2103]
    t = (np.arange(PAIRS) - 850) * (2*np.pi*float(main['true_dt'])*.0807/.0807481657)
    s = main['s']
    geom = np.polyfit(np.arange(149), s, deg=2)
    extrapolated = np.polyval(geom, np.arange(250))
    model_error = float(abs(extrapolated[:149] - s).max())
    extrapolated[:149] = s
    refs = {'F1-spatial': ('F1', 'spatial'), 'F1-signed': ('F1', 'signed-component'),
            'r66-spatial': ('r66', 'spatial')}
    results = {}
    for name, (layout, rule) in refs.items():
        bank = main['raw'][-20:] if layout == 'F1' else read_npz(
            BASE / f'flank_work/raw_{TAG}_r66.npz', ('raw',))['raw']
        old_reference = reference(bank, rule)
        extended_reference = reference(full['raw'][-20:, 402:2103], rule) if layout == 'F1' else old_reference
        baseline = focus_slice(original, old_reference, main['spacing'], s, t)
        old_map = read_npz(BASE / f'flank_work/raw_{TAG}_{layout}_{rule}_map.npz', ('b0.3_p10',))['b0.3_p10']
        idx = np.rint((DEPTH - .1) / .05).astype(int)
        maxima = baseline.max(axis=2)
        gated = maxima * binary_opening(maxima > 0, structure=np.ones((10, 1), bool))
        np.testing.assert_allclose(gated, old_map[:, idx], atol=3.e-6, rtol=1.e-5)
        cells = focus_slice(extension, extended_reference, main['spacing'], extrapolated, t)
        centered = focus_slice(original, old_reference, main['spacing'], s, t, floating=True)
        results[name] = {'cached_original_alignment_max_error': float(abs(gated - old_map[:, idx]).max()),
            'old_149': summary(baseline), 'fine_clipped_149': summary(cells[:149]),
            'extended_250': summary(cells), 'original_with_intercept': summary(centered)}
    doc = {'scope': 'Post-selection 21 fixed labels around 10.95 m. Same saved pair centers and no scene reads.',
           'labels_m': DEPTH.tolist(), 'scale_quadratic_in_sample_max_error': model_error,
           'old_vs_extended_registration_overlap_rms_px': float(np.mean((original[:, :, :2] - extension[:149, :, :2])**2))**.5,
           'layout_results': results}
    (HERE / 'extension_slice_results.json').write_text(json.dumps(doc, indent=2) + '\n')
    for name, series in results.items():
        for panel in ('old_149', 'fine_clipped_149', 'extended_250', 'original_with_intercept'):
            print(name, panel, {gate: [(kind, values['best_start'], values['competitors_at_least'])
                                       for kind, values in entry.items()] for gate, entry in series[panel].items()})
