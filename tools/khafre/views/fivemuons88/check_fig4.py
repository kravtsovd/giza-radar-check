"""Read the published vector plot in Figure 4 from arXiv:1711.01576."""

from math import hypot
from pathlib import Path

import fitz


def measure_panel(drawings, bounds, top_tick, peak_angle):
    left, right, top, zero = bounds
    peak_x = left + (right - left) * peak_angle

    markers = []
    fitted_curves = []
    for path in drawings:
        rect = path["rect"]
        if path["type"] == "f" and 0.09 <= rect.width <= 0.13 and 0.09 <= rect.height <= 0.13:
            x = (rect.x0 + rect.x1) / 2
            y = (rect.y0 + rect.y1) / 2
            if left <= x <= right and top <= y <= zero:
                markers.append((x, y))
        if (
            path["type"] == "s"
            and len(path["items"]) == 99
            and left <= rect.x0 <= rect.x1 <= right
            and top <= rect.y0 <= rect.y1 <= zero
        ):
            fitted_curves.append(path["items"])

    x, y_observed = min(markers, key=lambda marker: abs(marker[0] - peak_x))
    y_expected = []
    for curve in fitted_curves:
        for command, a, b in curve:
            assert command == "l"
            if min(a.x, b.x) <= x <= max(a.x, b.x) and a.x != b.x:
                y_expected.append(a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x))
    assert len(y_expected) == 2, y_expected

    # PDF y grows downward. The lower fitted count near the excess is the
    # background-only curve. The published Gaussian area is a separate result.
    scale = top_tick / (zero - top)
    return {
        "angle_tangent": round((x - left) / (right - left), 3),
        "plotted_observed": round((zero - y_observed) * scale),
        "background_fit": round((zero - max(y_expected)) * scale),
        "background_plus_signal_fit": round((zero - min(y_expected)) * scale),
    }


if __name__ == "__main__":
    source = Path(__file__).with_name("morishima2017.pdf")
    with fitz.open(source) as pdf:
        figure_paths = pdf[4].get_drawings()
    print("Figure 4b", measure_panel(figure_paths, (202.002, 293.523, 42.178, 103.783), 1600, 0.223))
    print("Figure 4e", measure_panel(figure_paths, (461.472, 552.992, 42.587, 103.278), 2200, 0.150))
    combined_excess = 141.3 + 167.1
    combined_error = hypot(28.3, 44.6)
    print(f"Published CEA fitted excess combined: {combined_excess:.1f} ± {combined_error:.1f} events ({combined_excess / combined_error:.2f} sigma)")
