"""Measure the printed Spoleto scale and overlays from cached video stills."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / "points.json").read_text())
FRAMES = {}
for name, desc in PLAN["frames"].items():
    path = ROOT / desc["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == desc["sha256"], path
    FRAMES[name] = np.asarray(Image.open(path).convert("RGB"), dtype=float)


def observed_ruler_cap(image, x, rows):
    """Find the midpoint of the dark vertical stem above the horizontal ink."""
    columns = np.arange(x - 4, x + 5)
    sampled_columns = np.mean(image[rows[0]:rows[1] + 1, columns], axis=(0, 2))
    darkness = 255.0 - sampled_columns
    weights = np.maximum(darkness - 75, 0)
    return float(np.average(columns, weights=weights))


def estimate_register_3460(left, right, approximate_dx, guides, guide_y):
    """Translation between duplicate raster panels using pixels away from guides."""
    image = FRAMES["3460"]
    columns = np.arange(right[0] + 8, right[1] - 8)
    for guide in guides:
        columns = columns[np.abs(columns - guide) > 8]
    rows = np.arange(*guide_y, 4)
    train = rows[rows < 520]
    test = rows[rows >= 520]
    options = []
    for dx in range(approximate_dx - 2, approximate_dx + 3):
        for dy in range(-2, 3):
            offset_left = image[train[:, None] - dy, columns[None, :] - dx]
            target_right = image[train[:, None], columns[None, :]]
            options.append((float(np.mean(np.abs(offset_left - target_right))), dx, dy))
    train_error, dx, dy = min(options)
    test_error = float(np.mean(np.abs(image[test[:, None] - dy, columns[None, :] - dx]
                                     - image[test[:, None], columns[None, :]])))
    return {"dx": dx, "dy": dy, "train_mean_abs_rgb": train_error,
            "test_mean_abs_rgb": test_error}


def observed_guides(image, preset, province, dx_dy):
    """Locate painted verticals from the median colour change or colour contrast."""
    y0, y1 = preset["guide_y"]
    picked = []
    for guess in preset["guide_search_x"]:
        indices = np.arange(guess - 5, guess + 6)
        if province == "3460_b":
            dx, dy = dx_dy
            painted = image[y0:y1, indices]
            plain = image[y0 - dy:y1 - dy, indices - dx]
            residual = np.median(np.abs(painted - plain).mean(axis=2), axis=0)
            baseline = np.percentile(residual, 20)
            weights = np.maximum(residual - baseline, 0)
            picked.append(float(np.average(indices, weights=weights)))
        else:
            # The raster is bright behind the guides near their upper ends.
            high = image[742:780, indices].mean(axis=2)
            local = (image[742:780, indices - 4].mean(axis=2)
                     + image[742:780, indices + 4].mean(axis=2)) / 2
            contrast = np.median(local - high, axis=0)
            picked.append(int(indices[np.argmax(contrast)]))
    return picked


def ratio_bounds(span_px, denominator_px, numerator_error_px, denominator_error_px):
    return [145.0 * max(0, span_px - numerator_error_px) / (denominator_px + denominator_error_px),
            145.0 * (span_px + numerator_error_px) / (denominator_px - denominator_error_px)]


panes = PLAN["panes"]
g = panes["3460_b"]
register = estimate_register_3460(panes["3460_a"]["plot_x"], g["plot_x"],
                                  g["clean_pane_approx_dx"], g["guide_search_x"], g["guide_y"])
output = {
    "method": "Divide screenshot x differences by the scale-bracket cap centre separation and multiply by 145. Numbers in metres are conditional display coordinates, not actual geographic distances. Errors are worst-case picking envelopes. Physical uncertainty is not estimated.",
    "registration_3460_a_to_b": register,
    "panes": {}
}
for name, pane in panes.items():
    image = FRAMES[pane["frame"]]
    start, stop = [observed_ruler_cap(image, x, pane["ruler_cap_sample_rows"])
                   for x in pane["ruler_centres_guess_x"]]
    bar_width = stop - start
    index_to_screen_slope, intercept = np.polyfit(PLAN["range_tick_values"], pane["range_tick_centres_x"], 1)
    metres_per_screen_pixel = 145 / bar_width
    pane_summary = {"ruler_cap_centres_x": [start, stop], "ruler_span_screen_px": bar_width,
                    "plot_reference_ruler_length_in_range_indices": bar_width / index_to_screen_slope,
                    "range_tick_fit_screen_px_per_range_index": index_to_screen_slope,
                    "range_tick_fit_x_intercept_px": intercept,
                    "conditional_m_per_range_index": metres_per_screen_pixel * index_to_screen_slope,
                    "conditional_plot_extent_m": np.diff(pane["plot_x"])[0] * metres_per_screen_pixel,
                    "conditional_m_per_screen_px": metres_per_screen_pixel}
    if "guide_search_x" in pane:
        detected = observed_guides(image, pane, name, [register["dx"], register["dy"]])
        # An operator can review both methods. In g the upper raster can
        # shadow a guide, so frozen visual picks set the metric report.
        guides = detected if name == "3460_b" else pane["guide_search_x"]
        diff = np.diff(guides)
        span = guides[-1] - guides[0]
        guide_error = 2 * PLAN["guide_position_tolerance_px"][name]
        bar_error = 2 * PLAN["ruler_center_tolerance_px"][name]
        pane_summary.update(
            guide_centres_x=guides,
            guide_automatic_x_crosscheck=detected,
            guide_range_indices=(np.array(guides) - intercept) / index_to_screen_slope,
            adjacent_gaps_screen_px=diff,
            adjacent_gaps_conditional_m=np.array(diff) * metres_per_screen_pixel,
            adjacent_gaps_picking_envelopes_conditional_m=
                [ratio_bounds(d, bar_width, guide_error, bar_error) for d in diff],
            outer_guide_span_screen_px=span,
            outer_guide_span_bracket_ratio=span / bar_width,
            guide_x_normalized_from_0_to_1=(np.array(guides) - guides[0]) / span,
            outer_guide_span_conditional_m=span * metres_per_screen_pixel,
            outer_guide_span_picking_envelope_conditional_m=
                ratio_bounds(span, bar_width, guide_error, bar_error))
    output["panes"][name] = pane_summary

f_meter = output["panes"]["3790_f"]["conditional_m_per_screen_px"]
f_ink = PLAN["3790_f_ink"]
output["f_ink_spans_not_diameters"] = {
    name: {"range_px": [min(x for x, _ in points), max(x for x, _ in points)],
           "span_conditional_m": (max(x for x, _ in points) - min(x for x, _ in points)) * f_meter,
           "picking_envelope_conditional_m": ratio_bounds(max(x for x, _ in points) - min(x for x, _ in points),
                output["panes"]["3790_f"]["ruler_span_screen_px"], 2*f_ink["position_tolerance_px"],
                2*PLAN["ruler_center_tolerance_px"]["3790_f"])}
    for name, points in f_ink["curves"].items()}
f_axis = output["panes"]["3790_f"]
g_positions = output["panes"]["3790_g"]["guide_range_indices"]
f_positions = (g_positions * f_axis["range_tick_fit_screen_px_per_range_index"]
               + f_axis["range_tick_fit_x_intercept_px"])
output["g_guides_transferred_to_f_ink"] = {
    "method": "Common printed Range index on duplicate raster. Pair left-to-right for visual comparison. Position here is not an independent shaft identification.",
    "guide_x_on_f_px": f_positions,
    "trace_ranges_relative_to_guides_px": [
        np.array(result["range_px"]) - position
        for result, position in zip(output["f_ink_spans_not_diameters"].values(), f_positions)
    ]
}
h = PLAN["3790_h_ink"]
output["h_ink_pixel_only"] = {
    "bends_right_of_axis_px": [x-h["axis_x_px"] for x,y in h["approx_positive_bends_xy_px"]],
    "bend_diffs_y_px": np.diff([y for x,y in h["approx_positive_bends_xy_px"]]),
    "axis_crossing_diffs_y_px": np.diff([y for x,y in h["approx_axis_crossings_xy_px"]]),
    "picked_total_x_span_px": max(x for x,y in h["approx_positive_bends_xy_px"]) -
                             min(x for x,y in h["approx_left_visible_ends_xy_px"]),
    "caveat": h["condition"] + " Successive right bends and axis crossings are descriptive intervals, not verified 3D turns."
}
x = output["panes"]["3460_b"]["outer_guide_span_conditional_m"]
output["conditional_fit_tests"] = {
    "meaning": "Assumes the four guides are four vertical cores in an unchanged x coordinate, all standing over the same square. Side-aligned and diagonal projections are mathematical upper bounds. Positive required compression means these assumptions cannot all hold with the literal ruler.",
    "common_square_widths": {
        str(side): {"side_aligned_max_m": side,
                    "any_horizontal_projection_max_m": side * np.sqrt(2),
                    "min_apparent_scale_divisor_for_diagonal": x / (side * np.sqrt(2)),
                    "maximum_compatible_scale_bar_m_for_diagonal": 145 * side * np.sqrt(2) / x}
        for side in (80,100,210,215.26246,230)},
    "quoted_width_to_native_screen_px_in_3460_b": {
        str(width): width / output["panes"]["3460_b"]["conditional_m_per_screen_px"]
        for width in (8,10,12,20,80,100,137,145,210,230)},
    "narrowing_145_m_label_to_137_m": {
        "reason": "Sensitivity only. This is not the printed bracket label.",
        "resulting_outer_gap_m": x * 137 / 145}
}

def native(value):
    if isinstance(value, np.ndarray):
        return [native(n) for n in value.tolist()]
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {key: native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(item) for item in value]
    return value

(ROOT / "geometry.json").write_text(json.dumps(native(output), ensure_ascii=False, indent=2) + "\n")
