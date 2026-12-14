"""Decode the published Schäftlarn shot and compare source and receiver timing."""

from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import struct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, correlation_lags, hilbert, stft


HERE = Path(__file__).resolve().parent
RAW = HERE / "bgr-SL-2aS_raw-ffid1000.sgy"
CORRELATED = HERE / "bgr-SL-2aS_corr-ffid1000.sgy"
GEODESY_OFFSET = (32_600_000.0, 5_300_000.0)
CHANNEL_ROLES = {121: "Pilot reference", 122: "Mass", 123: "Baseplate"}


def header_value(blob, offset, fmt):
    return struct.unpack_from(">" + fmt, blob, offset)[0]


def scale(value, scalar):
    return value / abs(scalar) if scalar < 0 else value * (scalar or 1)


def decode_ibm(data):
    words = np.frombuffer(data, dtype=">u4")
    mantissa = (words & 0xFFFFFF).astype(np.float64) / (1 << 24)
    exponent = ((words >> 24) & 0x7F).astype(np.int32) - 64
    sign = np.where(words >> 31, -1.0, 1.0)
    return np.ldexp(mantissa, exponent * 4) * sign


def read_shot(path):
    data = path.read_bytes()
    if header_value(data, 3224, "H") != 1 or header_value(data, 3504, "h") != 0:
        raise ValueError("Expected big-endian IBM floats and no extended text headers")
    textual = data[:3200].decode("cp500").split("\x00", 1)[0]
    rows = [textual[i:i + 80].rstrip() for i in range(0, len(textual), 80)]
    output = {"source_file": path.name, "sha256": hashlib.sha256(data).hexdigest()}
    output["text_header_rows"] = rows
    traces = {}
    pos = 3600
    while pos < len(data):
        h = data[pos:pos + 240]
        ns = header_value(h, 114, "H")
        dt = header_value(h, 116, "H") / 1e6
        end = pos + 240 + ns * 4
        if end > len(data):
            raise ValueError("Truncated final trace")
        channel = header_value(h, 12, "i")
        if channel in traces or header_value(h, 8, "i") != 1000:
            raise ValueError("Expected one shot and unique channel IDs")
        coord_scale = header_value(h, 70, "h")
        elev_scale = header_value(h, 68, "h")
        sx, sy, gx, gy = struct.unpack_from(">iiii", h, 72)
        year, day, hour, minute, sec, basis = struct.unpack_from(">6h", h, 156)
        clock = datetime(year, 1, 1, hour, minute, sec) + timedelta(days=day - 1)
        traces[channel] = {
            "dt_s": dt,
            "delay_s": header_value(h, 108, "h") / 1000,
            "source_station": header_value(h, 188, "i"),
            "receiver_station": header_value(h, 192, "i"),
            "time_header": clock.isoformat(),
            "time_basis_code": basis,
            "source_xyz_m": tuple(
                scale(v, coord_scale) + origin for v, origin in zip((sx, sy), GEODESY_OFFSET)
            ) + (scale(header_value(h, 44, "i"), elev_scale),),
            "receiver_xyz_m": tuple(
                scale(v, coord_scale) + origin for v, origin in zip((gx, gy), GEODESY_OFFSET)
            ) + (scale(header_value(h, 40, "i"), elev_scale),),
            "samples": decode_ibm(memoryview(data)[pos + 240:end]),
        }
        pos = end
    output["trace_count"] = len(traces)
    return output, traces


def source_ridge(trace):
    rate = 1 / trace["dt_s"]
    samples = trace["samples"]
    frequency, time, spectrum = stft(samples, fs=rate, nperseg=512, noverlap=472)
    power = np.abs(spectrum)
    candidates = np.flatnonzero((frequency >= 14) & (frequency <= 140))
    use = (time >= 1) & (time <= 11)
    best = candidates[np.argmax(power[candidates][:, use], axis=0)]
    columns = np.flatnonzero(use)
    left, center, right = [np.log(np.maximum(power[best + offset, columns], 1e-25)) for offset in (-1, 0, 1)]
    displacement = np.divide(left - right, 2 * (left - 2 * center + right))
    ridge = (best + np.clip(displacement, -0.5, 0.5)) * (rate / 512)
    slope, intercept = np.polyfit(time[use], ridge, 1)
    fit = {
        "slope_hz_per_s": float(slope),
        "intercept_hz_at_0_s": float(intercept),
        "extrapolated_hz_at_12_s": float(intercept + 12 * slope),
        "fit_interval_s": [1, 11],
        "median_absolute_residual_hz": float(np.median(np.abs(ridge - (slope * time[use] + intercept)))),
    }
    return fit, frequency, time, power


def compare_timing(raw, corr, pilot):
    dt = raw["dt_s"]
    short_n = int(0.125 / dt) + 1
    calculated = correlate(raw["samples"], pilot["samples"], method="fft")
    zero = len(pilot["samples"]) - 1
    calculated = calculated[zero:zero + short_n]
    archived = corr["samples"][:short_n]
    sample_time = np.arange(short_n) * dt
    return {
        "calculated_peak_ms": float(sample_time[np.argmax(np.abs(calculated))] * 1000),
        "archive_peak_ms": float(sample_time[np.argmax(np.abs(archived))] * 1000),
        "calculated_envelope_peak_ms": float(sample_time[np.argmax(np.abs(hilbert(calculated)))] * 1000),
        "trace_correlation_0_to_125_ms": float(np.corrcoef(calculated, archived)[0, 1]),
    }, sample_time, calculated, archived


def reference_lag(trace, pilot):
    sample_a, sample_b = trace["samples"], pilot["samples"]
    corr = correlate(sample_a, sample_b, method="fft")
    corr /= np.linalg.norm(sample_a) * np.linalg.norm(sample_b)
    ms = correlation_lags(len(sample_a), len(sample_b)) * trace["dt_s"] * 1000
    selected = np.flatnonzero(np.abs(ms) <= 100)
    peak = selected[np.argmax(np.abs(corr[selected]))]
    return {
        "strongest_polarity_agnostic_lag_ms": float(ms[peak]),
        "signed_normalized_correlation": float(corr[peak]),
    }


def main():
    raw_meta, raw = read_shot(RAW)
    corr_meta, corr = read_shot(CORRELATED)
    fits = {}
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained")
    for axis, (channel, label) in zip(axes.flat, CHANNEL_ROLES.items()):
        fit, f, t, power = source_ridge(raw[channel])
        fits[channel] = {"role": label, **fit, **reference_lag(raw[channel], raw[121])}
        band = f <= 175
        db = 20 * np.log10(np.clip(power[band] / np.max(power[band]), 1e-5, 1))
        axis.pcolormesh(t, f[band], db, shading="auto", cmap="inferno", vmin=-52, vmax=0)
        axis.plot([1, 11], np.polyval([fit["slope_hz_per_s"], fit["intercept_hz_at_0_s"]], [1, 11]),
                  color="cyan", linewidth=0.8)
        axis.set(title=f"Channel {channel} · {label}", xlabel="Record time (s)", ylabel="Frequency (Hz)")
    rows = []
    axis = axes.flat[3]
    for channel in (1, 10, 25, 50):
        row = {key: value for key, value in raw[channel].items() if key != "samples"}
        row["channel"] = channel
        row["straight_line_distance_m"] = float(np.linalg.norm(np.subtract(row["source_xyz_m"], row["receiver_xyz_m"])))
        timing, t, estimate, archive = compare_timing(raw[channel], corr[channel], raw[121])
        row.update(timing)
        rows.append(row)
        offset = len(rows) - 1
        axis.plot(t * 1000, offset + 0.43 * archive / np.max(np.abs(archive)), color="slateblue",
                  linewidth=1.4, label="Archived" if offset == 0 else None)
        axis.plot(t * 1000, offset + 0.43 * estimate / np.max(np.abs(estimate)), color="darkorange",
                  linewidth=0.8, linestyle="--", label="Recalculated" if offset == 0 else None)
    axis.set(title="Archive pulse vs. recalculated correlation", xlabel="Lag (ms)",
             yticks=range(len(rows)), yticklabels=[f'{row["straight_line_distance_m"]:.1f} m' for row in rows])
    axis.legend(loc="upper left", fontsize=7)
    figure.suptitle("Schäftlarn · ElViS VII · one uncorrelated field shot")
    figure.savefig(HERE / "bgr-shot.png", dpi=135)
    result = {
        "raw": raw_meta,
        "correlated": corr_meta,
        "source_fits": fits,
        "receivers": rows,
        "warning": "Lag peaks describe these source/receiver records. They are not independently calibrated first arrivals.",
    }
    (HERE / "bgr-shot-analysis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
