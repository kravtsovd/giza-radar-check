#!/usr/bin/env python3
"""Recompute published-figure checks from the pinned public copies.

Run: python3 replay.py
Requires: NumPy, Pillow, curl, and Poppler (pdfimages, pdftocairo).
Optional: --sources DIRECTORY with fiscante.pdf, lotti.pdf, morandi31.png.
Only temporary files are written. Output is JSON on stdout.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from xml.etree import ElementTree

import numpy as np
from PIL import Image


SOURCES = {
    "fiscante.pdf": (
        "https://strathprints.strath.ac.uk/82820/1/"
        "Fiscante_etal_IGARSS_2022_Towards_3D_synthetic_aperture_radar_echography.pdf",
        "ccd79fc8bfc7e97735597c9d21e8baada7daa92b399c232fd076c08eb0ead740",
    ),
    "lotti.pdf": (
        "https://strathprints.strath.ac.uk/95029/7/"
        "Lotti-etal-SCHM-2026-Monitoring-bridge-vibrations-via-spaceborne-SAR-micro_Doppler.pdf",
        "cb13ef4a63a332d11472a5be35519e29c73aefbe0dd396859c176f451972401e",
    ),
    "morandi31.png": (
        "https://mdpi-res.com/remotesensing/remotesensing-12-03852/article_deploy/html/"
        "images/remotesensing-12-03852-g031.png",
        "72206bb63606d4d9e66f873f34d2149560275b79554a40450f0bbade65e75d2c",
    ),
}
NUMERIC = r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
GROUND = "rgb(13.33313%, 11.764526%, 12.156677%)"
RADAR = "rgb(5.97229%, 44.818115%, 73.019409%)"


def acquire(name, work, source_dir):
    url, digest = SOURCES[name]
    if source_dir is None:
        path = work / name
        subprocess.run(
            ["curl", "-fLsS", "--max-time", "25", "--max-filesize", "8000000",
             "-o", str(path), url], check=True
        )
    else:
        path = source_dir / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return path


def fiscante_ridges(pdf, work):
    prefix = work / "image"
    subprocess.run(["pdfimages", "-f", "3", "-l", "4", str(pdf), str(prefix)], check=True)
    # Embedded rasters fill their heatmap boxes. Read the height ticks from a
    # 150 dpi render. The output unit is the plot's pixel, not the raster's.
    figures = (
        (5, 8, 1114, 1398, (1146, 50), (1370, 400)),
        (6, 10, 195, 478, (227, 50), (451, 400)),
        (7, 12, 645, 929, (677, 50), (902, 400)),
        (8, 14, 1097, 1395, (1147, 100), (1393, 600)),
    )
    results = []
    for figure, obj, top, bottom, (y1, h1), (y2, h2) in figures:
        with Image.open(work / f"image-{obj:03d}.ppm") as image:
            rgb = np.asarray(image.convert("RGB"))
        rows, cols = rgb.shape[:2]
        patch = rgb[int(rows * .05):int(rows * .35), cols // 4:3 * cols // 4]
        red, green, blue = patch.transpose(2, 0, 1)
        for cap in (80, 140, 200):
            hot = (red >= 245) & (blue <= 16) & (green <= cap)
            crossing = hot.argmax(axis=0)[hot.any(axis=0)] + int(rows * .05)
            page_y = top + (crossing + .5) * (bottom - top) / rows
            height = h1 + (page_y - y1) * (h2 - h1) / (y2 - y1)
            results.append({
                "figure": figure,
                "green_cap": cap,
                "median_height_plot_px": round(float(np.median(height)), 2),
                "p10_p90_height_plot_px": np.round(np.quantile(height, [.1, .9]), 2).tolist(),
                "columns_with_crossing": int(len(height)),
                "columns_checked": int(hot.shape[1]),
            })
    return results


def morandi_peak(png):
    with Image.open(png) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = rgb[86:1190, 244:1796].transpose(2, 0, 1)
    peaks = []
    for threshold in (15, 30, 45):
        ys, xs = np.where((blue - red > threshold) & (green - red > threshold) & (blue >= green))
        peak_y = ys.min()
        freqs = (xs[ys < peak_y + 3] + 244 - 243.5) * 1400 / 1552
        peaks.append({
            "color_threshold": threshold,
            "peak_hz": round(float(np.mean(freqs)), 3),
            "top_three_raster_rows_hz": [round(float(v), 3) for v in (freqs.min(), freqs.max())],
        })
    return peaks


def svg_curves(pdf, page, min_points):
    data = subprocess.check_output(
        ["pdftocairo", "-f", str(page), "-l", str(page), "-svg", str(pdf), "-"]
    )
    curves = {GROUND: [], RADAR: []}
    for path in ElementTree.fromstring(data).iter("{http://www.w3.org/2000/svg}path"):
        color = path.get("stroke")
        coords = path.get("d", "")
        if color not in curves or coords.count(" L ") < min_points:
            continue
        if not re.fullmatch(r"[ML\d\s.eE+-]+", coords.strip()) or coords.count(" M "):
            continue
        local = np.array([float(x) for x in re.findall(NUMERIC, coords)]).reshape(-1, 2)
        a, b, c, d, e, f = map(float, re.findall(NUMERIC, path.get("transform")))
        global_xy = np.einsum("ij,jk->ik",local,np.array([[a, b], [c, d]])) + [e, f]
        if np.all(np.diff(global_xy[:, 0]) >= -0.00001):
            curves[color].append(global_xy)
    return curves


def lotti_spectra(pdf):
    results = []
    for page, figure, duration, reported_text in ((17, 17, 7.50, .10), (19, 19, 16.54, .03)):
        curves = svg_curves(pdf, page, 15)
        ground, = curves[GROUND]
        radar, = curves[RADAR]
        # Both lines are clipped at the labeled 0 and 2.5 Hz plot axes.
        x_left, x_right = ground[[0, -1], 0]
        x_to_hz = 2.5 / (x_right - x_left)
        peak_ground, peak_radar = [(c[c[:, 1].argmin(), 0] - x_left) * x_to_hz
                                   for c in (ground, radar)]
        results.append({
            "figure": f"{figure}(d)",
            "radar_hz": round(float(peak_radar), 5),
            "ground_hz": round(float(peak_ground), 5),
            "absolute_difference_hz": round(float(abs(peak_radar - peak_ground)), 5),
            "one_over_acquisition_time_hz": round(1 / duration, 5),
            "text_residual_hz": reported_text,
        })
    return results


def lotti_velocities(pdf):
    curves = svg_curves(pdf, 18, 300)
    # Page y coordinate of the zero tick, and page points per mm/s, read from
    # y-axis tick vectors. Use the same time coordinates for both traces.
    calibrations = ((107.52695, 8.18189), (329.006864, 12.742572 / 2), (536.325486, 7.289308))
    results = []
    for index, (ground, radar, (zero, scale)) in enumerate(
        zip(curves[GROUND], curves[RADAR], calibrations, strict=True), start=1
    ):
        x_min = max(ground[0, 0], radar[0, 0])
        x_max = min(ground[-1, 0], radar[-1, 0])
        x = np.linspace(x_min, x_max, 4001)
        vg, vr = [(zero - np.interp(x, c[:, 0], c[:, 1])) / scale for c in (ground, radar)]
        rmse = np.sqrt(np.mean((vr - vg)**2))
        baseline_rmse = np.sqrt(np.mean(vg**2))
        results.append({
            "figure": f"18({chr(96 + index)})",
            "rmse_mm_s": round(float(rmse), 4),
            "zero_velocity_baseline_rmse_mm_s": round(float(baseline_rmse), 4),
            "correlation": round(float(np.corrcoef(vg, vr)[0, 1]), 4),
            "common_duration_s": round(float(2 * (x_max - x_min) / 29.495711), 4),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".replay-", dir=Path(__file__).resolve().parent) as directory:
        work = Path(directory)
        fiscante, lotti, morandi = [acquire(name, work, options.sources) for name in SOURCES]
        speed = 2000 / 3.6
        morandi_maxima = morandi_peak(morandi)
        # Experimental columns of Orgnoni et al., Tables 10 and 12.
        cesi = (0.713, 0.723, 0.790, 1.563)
        gentile = (0.703, 0.728, 0.737, 1.567)
        local_stay = (1.831, 1.904, 2.695, 2.891)
        result = {
            "fiscante_nominal_resolution_m_by_bandwidth_hz": {
                band: round(speed / (2 * band), 6) for band in (1000, 2000, 12000, 24000)
            },
            "fiscante_ridges": fiscante_ridges(fiscante, work),
            "morandi_figure_31a_maximum": morandi_maxima,
            "morandi_pylon_9_contact_controls": {
                "cesi_global_hz": cesi,
                "gentile_global_hz": gentile,
                "paired_absolute_differences_hz": [
                    round(abs(a - b), 3) for a, b in zip(cesi, gentile, strict=True)
                ],
                "gentile_local_stay_hz": local_stay,
                "plot_peak_to_highest_listed_local_mode_ratio": round(
                    morandi_maxima[1]["peak_hz"] / max(local_stay), 2
                ),
            },
            "glasgow_bridge_spectra": lotti_spectra(lotti),
            "glasgow_bridge_velocity": lotti_velocities(lotti),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
