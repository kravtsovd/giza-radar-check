"""Historical focus and tone reference for apex-plan.json. See archived hashes in apex-picks.json."""
from scipy.fft import next_fast_len
import numpy as np
C=299792458.
def ecef(points, lat_lon):
    # analysis A height above the ellipsoid is applied before the east and north displacements.
    a = 6_378_137.0
    e2 = 6.69437999014e-3
    lat, lon = np.deg2rad(lat_lon)
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    north = np.cross(up, east)
    n = a / np.sqrt(1 - e2 * np.sin(lat)**2)
    zenith = n * up
    zenith[2] *= 1 - e2
    return zenith + np.einsum("...i,ij->...j", np.asarray(points), np.stack([east, north, up]))


def range_match(sig, geometry, points, sgn):
    """
    Fourier-interpolate the baseband delay envelope, then restore the exact carrier
    phase. Avoid complex interpolation across the high carrier's wraps.
    """
    delays = np.zeros(len(points))
    for name in ("TxPos", "RcvPos"):
        source = geometry[name]
        delays += np.linalg.norm(source - points, axis=1) - np.linalg.norm(source - geometry["SRPPos"])
    delays /= C
    sc0, scss = geometry["SC0"], geometry["SCSS"]
    if not np.isfinite(scss) or scss <= 0:
        raise ValueError(f"Unsupported frequency spacing {scss}")
    freqs = sc0 + np.arange(len(sig)) * scss
    lo, hi = np.searchsorted(freqs, [geometry["FX1"], geometry["FX2"]])
    hi = min(hi + int(hi < len(freqs) and geometry["FX2"] == freqs[hi]), len(sig))
    if hi - lo < 0.25 * len(sig):
        raise ValueError("Inconsistent usable FX band")
    taper = np.hanning(hi - lo)
    mid = (hi + lo) // 2
    fc = freqs[mid]
    nfft = next_fast_len(4 * len(sig))
    padded = np.zeros(nfft, dtype=complex)
    padded[(np.arange(lo, hi) - mid) % nfft] = sig[lo:hi] * taper * geometry["AmpSF"] / taper.sum()
    envelope = np.fft.fft(padded) if sgn == 1 else np.fft.ifft(padded) * nfft
    position = delays * nfft * scss
    if np.any(np.abs(position) >= nfft / 2):
        raise ValueError("Candidate outside unambiguous delay support")
    base = np.floor(position).astype(int)
    frac = position - base
    interpolated = envelope[base % nfft] * (1 - frac) + envelope[(base + 1) % nfft] * frac
    return interpolated * np.exp(-sgn * 2j * np.pi * fc * delays), float(fc)



def tone(look_times, series, carrier, grid, check_hz=None):
    phase = np.unwrap(np.angle(series))
    time_zero = look_times - look_times.mean()
    design = np.column_stack([np.ones(len(look_times)), time_zero])
    fit_null = np.linalg.lstsq(design, phase, rcond=None)[0]
    res = phase - np.sum(design * fit_null, axis=1)
    phase_to_mm = 1000 * C / (4 * np.pi * carrier)
    null = np.sum(res**2)

    def fit(freq):
        angle = 2 * np.pi * freq * time_zero
        matrix = np.column_stack([design, np.cos(angle), np.sin(angle)])
        coefs = np.linalg.lstsq(matrix, phase, rcond=None)[0]
        unexplained = np.sum((phase - np.sum(matrix * coefs, axis=1))**2)
        return {"frequency_hz": float(freq), "score": float(max(0, 1 - unexplained / null)) if null > 1e-16 else 0.0,
                "peak_mm": float(phase_to_mm * np.linalg.norm(coefs[2:]))}

    best = max(map(fit, grid), key=lambda result: result["score"])
    output = {**best, "concentration": float(np.abs(np.mean(np.exp(1j * res)))),
              "linear_residual_rms_mm": float(np.sqrt(np.mean(res**2)) * phase_to_mm)}
    if check_hz is not None:
        output["preset_tone"] = fit(check_hz)
    return output, res * phase_to_mm


def evaluate(values, times, carriers, grid, check_hz=None):
    weights = np.hamming(values.shape[1])
    looks = np.sum(values * weights, axis=1) / weights.sum()
    means = np.sum(times * weights, axis=1) / weights.sum()
    carrier = np.median(carriers)
    fit, res = tone(means, looks, carrier, grid, check_hz)
    median_look_amplitude = np.median(np.abs(looks))
    fit["median_look_amplitude"] = float(median_look_amplitude)
    fit["amplitude_fraction"] = float(np.mean(np.abs(looks) > 0.25 * median_look_amplitude))
    den = np.sum(np.abs(values) * weights, axis=1)
    fit["pulse_coherence"] = float(np.median(np.divide(np.abs(np.sum(values * weights, axis=1)), den,
                                                       out=np.zeros_like(den), where=den > 0)))
    split = []
    for offset in (0, 1):
        w = weights[offset::2]
        split_times = np.sum(times[:, offset::2] * w, axis=1) / w.sum()
        split_series = np.sum(values[:, offset::2] * w, axis=1) / w.sum()
        split.append(tone(split_times, split_series, carrier, grid)[0]["frequency_hz"])
    fit["split_frequency_hz"] = split
    fit["quality"] = fit["amplitude_fraction"] >= 0.8 and fit["concentration"] >= 0.45 and fit["pulse_coherence"] >= 0.65
    trace = {"look_time_s": means.tolist(), "real": looks.real.tolist(), "imag": looks.imag.tolist(),
             "linear_residual_mm": res.tolist()}
    return fit, trace


