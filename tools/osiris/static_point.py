"""Analytical stationary-scene checks for OSIRIS. No acquisition input."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np

PRF = 105899.339
BINS = 850
CENTERS = np.arange(-850, 851)
PIXELS = np.arange(-64, 64)
GAPS = (1.0, 2.0, 88.57)
W = 1300
S = 2.177157729848263
DT = 0.00020497233052940857
SPACING = (0.065632, 0.097620)
CORE = np.s_[52:76, 48:80]
TAU = 2 * np.pi
GAUSSIAN = np.exp(-PIXELS**2 / 8)
PLANS = [
    ("co_range_small_gap", 300, 0, 2.0),
    ("offset_range_wide_gap", 300, 3, 88.57),
    ("first_sidelobe_small_gap", 187, 3, 2.0),
]
AMPLITUDE, PHASE = 0.5, np.pi / 4


def kernel(distance):
    x = np.asarray(distance) / PRF
    return np.sinc(BINS * x) / np.sinc(x)


def envelope(m=0, r=0):
    return kernel(PIXELS - m)[:, None] * np.exp(-(PIXELS - r)**2 / 8)


def look_pair(centers, gap, m=0, r=0, amplitude=0., phase=0.):
    frequency = np.asarray(centers)[None, :] + np.array([[-gap / 2], [gap / 2]])
    ramp = np.exp(1j * TAU / PRF * frequency[..., None] * PIXELS)[..., None]
    coefficient = amplitude * np.exp(1j * (phase - TAU * frequency * m / PRF))
    mixed = envelope() + coefficient[..., None, None] * envelope(m, r)
    return ramp * mixed, mixed


def register(tracking, pair, grid=False):
    n = pair.shape[1]
    fields = pair.reshape(2 * n, 128, 128).astype(complex, copy=False)
    return tracking.register(fields, gap=n, force_grid=grid)


def row(result):
    return dict(shift_px=result[:2].tolist(), coherence=float(result[2]),
                coarse_px=result[3:].tolist(), residual_px=(result[:2] - result[3:]).tolist())


def amplitude_similarity(pair):
    a, b = abs(pair[0]), abs(pair[1])
    return float(np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def correlation_identity(tracking, pair):
    x, y = pair[:, 0]
    fft = tracking.fft
    cross = fft.fft2(y, workers=1) * fft.fft2(x, workers=1).conj()
    direct_errors = {}
    for da, dr in [(0, 0), (5, -3)]:
        spatial = np.vdot(x, np.roll(y, (-da, -dr), axis=(0, 1)))
        transformed = fft.ifft2(cross, workers=1)[da, dr]
        direct_errors[f"{da},{dr}"] = float(abs(spatial - transformed) / abs(spatial))
    da, dr = 0.371, -0.204
    fa = fft.fftfreq(128)
    phase = np.exp(1j * TAU * (da * fa[:, None] + dr * fa[None, :]))
    shifted = fft.ifft2(fft.fft2(y, workers=1) * phase, workers=1)
    spatial = np.vdot(x, shifted)
    transformed = np.sum(cross * phase) / x.size
    direct_errors["0.371,-0.204"] = float(abs(spatial - transformed) / abs(spatial))
    checked = tracking.local(cross[None], np.array([[da, dr]]), .01, 0)[1][0]
    direct_errors["tracking.local magnitude"] = float(abs(checked / x.size - abs(spatial)) / abs(spatial))
    assert max(direct_errors.values()) < 1.e-12
    return direct_errors


def zero_lag_gradient(tracking, pair):
    """Differentiate the exact squared normalized periodic correlation."""
    x, y = pair[:, 0]
    fft = tracking.fft
    scale = abs(np.vdot(x, x) * np.vdot(y, y)) ** .5
    cross = fft.fft2(y, workers=1) * fft.fft2(x, workers=1).conj() / (scale * x.size)
    freq = 1j * TAU * fft.fftfreq(128)
    c = cross.sum()
    axes = (freq[:, None], freq[None, :])
    analytic = np.array([2 * (c.conj() * (cross * axis).sum()).real for axis in axes])
    h = .001
    def squared(step, axis):
        return abs((cross * np.exp(step * axis)).sum()) ** 2
    check = np.array([(squared(h, axis) - squared(-h, axis)) / (2 * h) for axis in axes])
    error = float(np.max(abs(analytic - check)))
    assert error < 1.e-8
    return dict(normalized_squared_gradient_per_px=analytic.tolist(),
                central_difference_max_error=error)


def single_point(tracking):
    expected = {(0, 1.): .0021, (0, 2.): .0044, (0, 88.57): -7.2006,
                (640, 1.): 0., (640, 2.): 0., (640, 88.57): 0.}
    records = []
    for (k, gap), azimuth in expected.items():
        fields, demod = look_pair([k], gap)
        normal = register(tracking, fields)[0]
        grid = register(tracking, fields, grid=True)[0]
        amplitude = register(tracking, abs(fields))[0]
        corrected = register(tracking, demod)[0]
        assert np.allclose(normal, grid, rtol=0, atol=1.e-11)
        assert np.allclose(normal[:2], [azimuth, 0.], rtol=0, atol=1.e-10)
        assert np.allclose(normal[3:], [3.75 if (k, gap) == (0, 88.57) else 0., 0.],
                           rtol=0, atol=1.e-10)
        for control in (amplitude, corrected):
            assert np.allclose(control, [0, 0, 1, 0, 0], rtol=0, atol=1.e-12)
        gradient = zero_lag_gradient(tracking, fields)
        if (k, gap) == (0, 88.57):
            assert abs(gradient["normalized_squared_gradient_per_px"][0]) > 1.e-7
        records.append(dict(zero_lag_gradient=gradient, center_Hz=k, gap_Hz=gap, normal=row(normal), forced_grid=row(grid),
                            amplitude_similarity=amplitude_similarity(fields),
                            amplitude_registration=row(amplitude), carrier_removed=row(corrected)))
    return records


def mixed_point_checks(tracking):
    columns = ("az_separation_px", "range_separation_px", "phase_rad", "gap_Hz",
               "signed_kernel_at_primary", "power_difference_l2", "core_power_difference_l2",
               "max_power_identity_error", "amplitude_similarity",
               "carrier_removed_amplitude_similarity")
    result = []
    for m in (0, PRF / BINS, 187, 300, 600):
        for r in (0, 3, 12):
            for gap in GAPS:
                for phase in (0., np.pi / 2, np.pi):
                    fields, demod = look_pair([0], gap, m, r, AMPLITUDE, phase)
                    factor = 4 * AMPLITUDE * np.sin(phase) * np.sin(np.pi * gap * m / PRF)
                    power = factor * envelope() * envelope(m, r)
                    observed = abs(fields[1, 0])**2 - abs(fields[0, 0])**2
                    error = float(np.max(abs(power - observed)))
                    assert error < 1.e-14
                    result.append([m, r, phase, gap, float(kernel(m)),
                                   float(np.linalg.norm(power)), float(np.linalg.norm(power[CORE])),
                                   error, amplitude_similarity(fields), amplitude_similarity(demod)])
    fields, demod = look_pair([0], 88.57, 300, 3, AMPLITUDE, np.pi / 2)
    _, primary = look_pair([0], 88.57)
    # Exact component subtraction needs the stipulated second point model.
    f = np.array([-88.57, 88.57]) / 2
    secondary = AMPLITUDE * np.exp(1j * (np.pi / 2 - TAU * f * 300 / PRF))
    isolated = demod - secondary[:, None, None, None] * envelope(300, 3)
    assert np.max(abs(isolated - primary)) < 1.e-15
    control = register(tracking, isolated)[0]
    assert np.allclose(control, [0, 0, 1, 0, 0], rtol=0, atol=1.e-12)
    restored = register(tracking, demod)[0]
    gradient = zero_lag_gradient(tracking, demod)
    assert np.all(np.abs(gradient["normalized_squared_gradient_per_px"]) > 1.e-7)
    assert np.all(abs(restored[:2]) > .01)
    return dict(matrix_columns=columns, phase_range_gap_matrix=result, representative=dict(
        az_separation_px=300, range_separation_px=3, gap_Hz=88.57, center_Hz=0.,
        phase_rad=np.pi / 2, relative_amplitude=AMPLITUDE,
        raw=row(register(tracking, fields)[0]),
        amplitude_only=row(register(tracking, abs(fields))[0]),
        carrier_removed=row(restored), carrier_removed_zero_lag_gradient=gradient,
        carrier_and_secondary_removed=row(control)))


def dft_banks(x50, sweep, m, r, gap):
    # Embed integer azimuth impulses in a finite array. Frequency samples are
    # x50's DTFT/ZoomFFT samples, with the same fractional starts as sweep.
    origin = 64
    scene = np.zeros((origin + m + 65, 128), dtype=complex)
    scene[origin] = GAUSSIAN
    scene[origin + m] += AMPLITUDE * np.exp(1j * PHASE) * np.exp(-(PIXELS - r)**2 / 8)
    results, banks = [], []
    for side, sign in enumerate((-1, 1)):
        start = -850 - (BINS - 1) / 2 + sign * gap / 2
        f = start + np.arange(BINS + len(CENTERS) - 1)
        spectrum, error = x50.spectrum(scene, PRF, f[0], f[-1])
        phasor = np.exp(-1j * TAU / PRF * f[:, None] * np.array([origin, origin + m]))
        explicit = phasor[:, :1] * scene[origin] + phasor[:, 1:] * scene[origin + m]
        dft_error = float(np.linalg.norm(spectrum - explicit) / np.linalg.norm(explicit))
        assert dft_error < 1.e-8
        bank = sweep.Looks((origin, 64), 0, start, spectrum, PRF, BINS)
        indices = np.array([0, 1, 850, 1700])
        predicted, _ = look_pair(CENTERS[indices], gap, m, r, AMPLITUDE, PHASE)
        observed = np.stack([bank.direct(int(j)) for j in indices]) * (PRF / BINS)
        look_error = float(np.max(abs(observed - predicted[side])))
        first_block = bank.block(0, 2) * (PRF / BINS)
        update_error = float(np.max(abs(first_block - predicted[side, :2])))
        assert max(look_error, update_error) < 1.e-8
        results.append(dict(side=sign, first_frequency_Hz=start, x50_spot_error=error,
                            zoomfft_vs_explicit_relative_error=dft_error,
                            direct_look_max_error=look_error, edge_update_max_error=update_error))
        bank.value = bank.direct(0)
        banks.append(bank)
    return results, banks


def harmonic(focus, values, phase, depth):
    score, ratio = focus.fits(values, phase, W)
    if not np.any(values):
        return dict(best_score=float(score.max()), ratio_at_best=0., best_gated=None,
                    positive_gated_windows=0, zero_trace=True)
    best = int(np.argmax(score))
    gated = np.flatnonzero((ratio > .30) & (score > 0))
    gated_best = int(gated[np.argmax(score[gated])]) if len(gated) else None
    maps, _ = focus.focus(values[None], [S], DT, W, z=np.array([depth]),
                         ratios=(.30,), positions=())
    assert abs(float(maps["open"][0, 0]) - max(0, score[best])) < 1.e-7
    gated_score = 0. if gated_best is None else score[gated_best]
    assert abs(float(maps["b0.3"][0, 0]) - gated_score) < 1.e-7
    for j in ({best} if gated_best is None else {best, gated_best}):
        reference = focus.direct(values, phase, W, j)
        assert np.allclose(reference, [score[j], ratio[j]], rtol=0, atol=1.e-7)
    def summary(j):
        return dict(start_index=j, score=float(score[j]), b_over_a=float(ratio[j]),
                    component_peak_to_peak=np.ptp(
                        np.column_stack((values.real, values.imag))[j:j+W], axis=0).tolist())
    return dict(best=summary(best), best_gated=None if gated_best is None else summary(gated_best),
                positive_gated_windows=int(len(gated)), zero_trace=False)


def full_case(tracking, focus, x50, sweep, label, m, r, gap, block):
    dft, banks = dft_banks(x50, sweep, m, r, gap)
    max_bank_error = 0.
    raw, isolated, amplitude, deramped = [], [], [], []
    grid_delta = []
    for j in range(0, len(CENTERS), block):
        k = CENTERS[j:j + block]
        prediction, _ = look_pair(k, gap, m, r, AMPLITUDE, PHASE)
        fields = np.stack([bank.block(j, len(k)) for bank in banks]) * (PRF / BINS)
        max_bank_error = max(max_bank_error, float(np.max(abs(fields - prediction))))
        reference, _ = look_pair(k, gap)
        current = register(tracking, fields)
        raw.append(current)
        isolated.append(register(tracking, reference))
        amplitude.append(register(tracking, abs(fields)))
        frequencies = k[None, :] + np.array([[-gap / 2], [gap / 2]])
        deramp = np.exp(-1j * TAU / PRF * frequencies[..., None] * PIXELS)[..., None]
        deramped.append(register(tracking, fields * deramp))
        if j == 0:
            exact = register(tracking, fields[:, :4], grid=True)
            grid_delta = np.max(abs(exact[:, :2] - current[:4, :2]), axis=1).tolist()
    raw, isolated, amplitude, deramped = map(np.concatenate, (raw, isolated, amplitude, deramped))
    assert max_bank_error < 1.e-8
    phase = TAU * CENTERS * m / PRF
    depth = S * m / (PRF * DT)
    phase_step = float(np.angle(np.exp(-1j * phase[1]) * np.exp(1j * phase[0])))
    assert abs(phase_step + TAU * m / PRF) < 1.e-13
    if r == 0:
        assert np.all(raw[:, 1] == 0)
    else:
        assert np.ptp(raw[:, :2], axis=0).min() > 0

    def evaluate(trace):
        scaled = trace[:, 0]*SPACING[0] + 1j*trace[:, 1]*SPACING[1]
        return dict(harmonic=harmonic(focus, trace[:, 0] + 1j * trace[:, 1], phase, depth),
                    harmonic_metric=harmonic(focus, scaled, phase, depth),
                    component_peak_to_peak_px=np.ptp(trace[:, :2], axis=0).tolist())
    return dict(label=label, az_separation_px=m, range_separation_px=r, gap_Hz=gap,
                phase_rad=PHASE, relative_amplitude=AMPLITUDE, pairs=len(raw),
                analytic_beat_cycles_per_center_step=m / PRF,
                analytic_nominal_unlayered_depth_m=depth,
                verified_signed_phase_step_rad=phase_step,
                focus_phase="2*pi*center_Hz*m/PRF, unlayered, lambda=0.0807 m",
                median_raw_core_coherence=float(np.median(raw[:, 2])),
                direct_dft_checks=dft, all_pair_look_max_error=max_bank_error,
                first_four_grid_shift_delta_px=grid_delta,
                raw=evaluate(raw),
                minus_isolated_reference=evaluate(raw[:, :2] - isolated[:, :2]),
                amplitude_only=evaluate(amplitude), demodulated=evaluate(deramped))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osiris-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--block", type=int, default=16, choices=(8, 16, 32))
    parser.add_argument("--quick", action="store_true", help="Skip all 1,701-pair cases")
    args = parser.parse_args()
    sys.path.insert(0, str(args.osiris_dir.resolve()))
    tracking, x50, sweep, focus = (
        importlib.import_module(name) for name in ("tracking", "x50", "sweep", "focus")
    )
    mixed, _ = look_pair([0], 88.57, 300, 3, AMPLITUDE, np.pi / 2)
    result = dict(
        title="Stationary reflector counterexamples for complex subband registration",
        status="Analytical demonstration only; zero prescribed motion; no acquisition data",
        sources=["design.json", "sweep_design.json","static_point_notes.txt"],
        prediction="Co-range null in range. Test the fundamental at m/PRF without a frequency scan. "
                   "Offset range permits two components. Gate outcomes are demonstrations.",
        constants=dict(prf_Hz=PRF, bins=BINS, center_limits_Hz=[-850, 850], center_leap_Hz=1,
                       fit_window=W, axis_units="harmonic uses pixels. harmonic_metric uses sensor spacing.",
                       spacing_az_range_m=SPACING,
                       nominal_scale_s=S, nominal_dt_s_per_Hz=DT,
                       first_kernel_null_px=PRF / BINS),
        code_sha256={name: hashlib.sha256((args.osiris_dir / name).read_bytes()).hexdigest()
                     for name in ("tracking.py", "x50.py", "sweep.py", "focus.py")},
        correlation_identity_relative_errors=correlation_identity(tracking, mixed),
        one_point=single_point(tracking), two_point=mixed_point_checks(tracking),
        demonstrations=[] if args.quick else [
            full_case(tracking, focus, x50, sweep, *plan, args.block) for plan in PLANS])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
