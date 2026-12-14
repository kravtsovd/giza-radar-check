"""Reproduce ratios and optional held-out registration of the published crop.

Default: python reproduce.py
Full scan check: python reproduce.py --match PDF DEBATE_FRAME PRESS_FRAME ARF_PNG
The optional check uses NumPy, SciPy, Pillow and PyMuPDF.
Obtain the inputs from the public URLs in the output at the named video times.
"""
import argparse
import hashlib
from itertools import product
import json


SOURCES = {
    "podcast_height_comparison": "https://www.youtube.com/watch?v=kIZw3wasi8M&t=1993s",
    "podcast_delay_and_velocity": "https://www.youtube.com/watch?v=kIZw3wasi8M&t=1935s",
    "podcast_same_topic_figure": "https://www.youtube.com/watch?v=kIZw3wasi8M&t=9s",
    "podcast_drawing_explanation": "https://www.youtube.com/watch?v=kIZw3wasi8M&t=2098s",
    "podcast_model_and_80_m": "https://www.youtube.com/watch?v=kIZw3wasi8M&t=2191s",
    "bologna_648_slide": "https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4188s",
    "bologna_648_137_and_tilt": "https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4181s",
    "bologna_648_ground_zero": "https://www.youtube.com/watch?v=bM8vzUUZdVM&t=11670s",
    "bologna_80_m_slide": "https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4176s",
    "bologna_press_raster": "https://www.youtube.com/watch?v=xDpdJFlLpRE&t=597s",
    "bologna_press_648": "https://www.youtube.com/watch?v=xDpdJFlLpRE&t=581s",
    "bologna_deeper_separate_section": "https://www.youtube.com/watch?v=bM8vzUUZdVM&t=13191s",
    "opus_full_annotated_648_png": "https://opusmagnum.org/wp-content/uploads/2025/07/Screen-Shot-2025-04-19-at-7.39.59-PM.png",
    "opus_axis_without_units_png": "https://opusmagnum.org/wp-content/uploads/2025/07/Screen-Shot-2025-04-19-at-7.38.13-PM.png",
    "opus_higher_contrast_png": "https://opusmagnum.org/wp-content/uploads/2025/07/Screen-Shot-2025-04-19-at-7.38.26-PM.png",
    "opus_illustrated_cube_png": "https://opusmagnum.org/wp-content/uploads/2025/07/Screen-Shot-2025-04-19-at-7.39.39-PM.png",
    "abstract_numeric": "https://fightingmonarch.com/wp-content/uploads/2025/04/official-khafre-project-press-release.pdf#page=5",
    "abstract_shaft_raster": "https://fightingmonarch.com/wp-content/uploads/2025/04/official-khafre-project-press-release.pdf#page=6",
    "abstract_half_height_panorama": "https://fightingmonarch.com/wp-content/uploads/2025/04/official-khafre-project-press-release.pdf#page=7",
    "arf_same_shaft_raster": "https://archaeologicalrescue.org/wp-content/uploads/2026/11/Screen-Shot-2025-03-16-at-12.50.59-AM.png",
    "malanga_1200_height_calibration_debate": "https://www.youtube.com/watch?v=5aH8tGLQtGk&t=1495s",
    "malanga_1200_raster_frame": "https://www.youtube.com/watch?v=5aH8tGLQtGk&t=1503s",
    "malanga_1200_explicit_pyramid_absent": "https://www.youtube.com/watch?v=5aH8tGLQtGk&t=1513s",
    "malanga_2026_measurement_problem": "https://www.youtube.com/watch?v=GTfgqGklnJQ&t=805s",
    "malanga_2026_slide_deck": "https://www.youtube.com/watch?v=fVsOidEbDYI&t=44s",
    "biondi_surface_zero_live": "https://www.youtube.com/watch?v=6BBWf19RMAk&t=4094s",
    "biondi_polarimetric_figure_live": "https://www.youtube.com/watch?v=6BBWf19RMAk&t=4114s",
    "published_actual_khafre_height": "https://pubs.aip.org/aip/jap/article/138/4/044901/3355781/The-ScIDEP-muon-radiography-project-at-the",
    "public_actual_khafre_height_pdf": "https://www.osti.gov/pages/servlets/purl/2574913#page=3",
    "retracted_khufu_method_paper": "https://www.mdpi.com/2072-4292/14/20/5231",
    "journal_retraction": "https://doi.org/10.3390/rs18162679",
    "harmonicsar_public_papers": "https://www.harmonicsar.com/Scientific_Papers.html",
}
HEIGHTS = [136.4, 137.0, 143.5]


def rounding(value):
    return round(float(value), 4)


def row_distance(x, left, right):
    a, b = left
    c, d = right
    return b + (x - a) * (d - b) / (c - a)


def metric_display():
    labels = [[45., 0], [260., 650], [466.5, 1200]]
    top, bottom = 36, 495
    slope = 1200 / (labels[2][0] - labels[0][0])
    upper_extent = (labels[0][0] - top) * slope
    possible_upper = []
    for et, e0, e650, e1200 in product((-4, 4), repeat=4):
        available = (labels[0][0] + e0) - (top + et)
        slopes = [
            650 / (labels[1][0] + e650 - labels[0][0] - e0),
            1200 / (labels[2][0] + e1200 - labels[0][0] - e0),
        ]
        possible_upper.extend(available * s for s in slopes)
    y50 = row_distance(650, (0, labels[0][0]), (1200, labels[2][0]))
    landmarks_metric = {
        "upper_hook_head": [873.5, 289],
        "upper_hook_tip": [924.5, 329.5],
        "isolated_left_bright_bead": [853, 387],
        "lower_cluster_luminous_head": [883.5, 416],
        "lower_cluster_luminous_centre": [874, 430],
    }
    same_landmarks_colour = {
        "upper_hook_head": [216.5, 819.5],
        "upper_hook_tip": [261.5, 850.5],
        "isolated_left_bright_bead": [192.5, 910.5],
        "lower_cluster_luminous_head": [225.5, 942.5],
        "lower_cluster_luminous_centre": [215, 958.5],
    }
    def depth(y):
        if y > labels[1][0]:
            anchors = labels[1:]
        else:
            anchors = labels[:2]
        return row_distance(y, *anchors)

    return {
        "frame_sec": 9.009,
        "image_width_height": [1920, 1080],
        "source": SOURCES["podcast_same_topic_figure"],
        "plot_bounds_xyxy": [745, top, 992, bottom],
        "positive_down_labels_y_depth_below_zero_px_m": labels,
        "note": "Labels are text-centre readings, not surveyed controls or precise ticks. The scale and sample ratios test only the display. Bright feature names identify marks to help find the same raster, without geological identification.",
        "label_pick_envelope_px_each": 4,
        "apex_room_above_zero_m_if_base_is_zero": rounding(upper_extent),
        "largest_above_zero_room_under_pick_stress_m": rounding(max(possible_upper)),
        "y_px_needed_for_real_apex_if_base_is_zero_and_endpoint_scale_linear": rounded_values(
            labels[0][0] - h / slope for h in HEIGHTS),
        "expected_y_for_label_650_from_0_1200_fit": rounding(y50),
        "delta_expected_minus_printed_y_at_650_px": rounding(y50 - labels[1][0]),
        "piecewise_m_per_px": rounded_values([
            650 / (labels[1][0] - labels[0][0]), 550 / (labels[2][0] - labels[1][0])]),
        "picked_visible_bright_details_px": landmarks_metric,
        "same_detail_on_colour_panel_height_in_pixels": same_landmarks_colour,
        "picked_feature_nominal_depth_display_m_interpolation_only": {
            k: rounding(depth(p[1])) for k, p in landmarks_metric.items()
        },
        "meaning": "If 0 is local ground level, there is too little displayed range above it for the complete real pyramid. If 0 is placed elsewhere, the actual base row has not been independently identified. The plan image has a different set of axes.",
    }


def rounded_values(values):
    return [rounding(v) for v in values]


def model_check():
    data = {
        "left": {"apex": (361, 80), "base_extrema": [(279, 154), (417, 149)],
                 "near_box_roof": (338, 295), "near_box_floor": (338, 358),
                 "adjacent_visible_shaft_start": (329, 170), "adjacent_visible_shaft_end": (329, 293)},
        "right": {"apex": (1048, 81), "base_extrema": [(980, 144), (1152, 164)],
                  "near_box_roof": (1041, 337), "near_box_floor": (1043, 427),
                  "adjacent_visible_shaft_start": (1012, 181), "adjacent_visible_shaft_end": (1012, 337)},
    }
    for view in data.values():
        base = sum(p[1] for p in view["base_extrema"]) / 2
        upper = base - view["apex"][1]
        below = view["near_box_roof"][1] - base
        box = view["near_box_floor"][1] - view["near_box_roof"][1]
        shaft = view["adjacent_visible_shaft_end"][1] - view["adjacent_visible_shaft_start"][1]
        view["image_row_ratios"] = {
            "apex_to_base_row_span_px": upper, "base_to_box_roof_px": below,
            "box_roof_to_floor_px": box, "adjacent_visible_shaft_row_span_px": shaft,
            "base_to_roof_divided_by_above_ground_guide": rounding(below / upper),
            "base_to_roof_divided_by_box_roof_to_floor": rounding(below / box),
            "adjacent_visible_shaft_divided_by_box_height": rounding(shaft / box),
        }
    return {
        "source": SOURCES["podcast_model_and_80_m"],
        "time_s": 2191.0222,
        "frame_width_height_px": [1920, 1080],
        "views": data,
        "note": "Illustration, apparent y spans only, ±4 px typical marking allowance. The elements are offset in plan and partly occluded. Perspective and camera pose were not solved; these ratios are not estimates of physical height.",
    }


def landing_candidates_648():
    crest = [480, 38.5]
    landings = {"central_bright_patch": [535, 602], "right_central_patch": [607, 643],
                "outer_right_patch": [714, 664]}
    cases = {}
    for name, y in [("black_elbow", 145), ("front_vertex", 177)]:
        heights = {}
        for patch, xy in landings.items():
            y0, target = crest[1], xy[1]
            estimate = lambda peak, base, t: 136.4 * (t - base) / (base - peak)
            stress = [estimate(y0+a, y+b, target+c) for a,b,c
                      in product((-4,4), (-3,3), (-6,6))]
            heights[patch] = {"linear_equivalent_m": rounding(estimate(y0, y, target)),
                              "reading_stress_m": rounded_values([min(stress), max(stress)])}
        cases[name] = {"y": y, "patch_results": heights}
    return {"source": SOURCES["opus_higher_contrast_png"], "image_size": [1371, 770],
            "candidate_central_crest_xy": crest, "bright_patches_xy": landings, "cases": cases,
            "note": "Only a numerical compatibility check. The coloured crest and the black overlay do not identify the surveyed apex and base. The bright band does not mark a cube roof."}


def turin_check():
    # Independent read from a 1280x720 extraction of the lecture, not from
    # any of the dimension arrows on the earlier Bologna illustration.
    apex, elbow, front, laser, bottom = 165, 212, 229, 464, 494
    result = {}
    for name, base in [("horizontal_stroke_at_centre", elbow), ("forward_vertex", front)]:
        depth = lambda a, b, t: 136.4 * (t - b) / (b - a)
        corner_values = [depth(apex + ea, base + eb, bottom + et)
                         for ea, eb, et in product((-3, 3), repeat=3)]
        result[name] = {
            "base_y": base,
            "apex_to_base_y_span_px": base - apex,
            "below_base_to_laser_equivalent_m": rounding(depth(apex, base, laser)),
            "below_base_to_bottom_equivalent_m": rounding(depth(apex, base, bottom)),
            "apex_to_bottom_equivalent_m": rounding(136.4 + depth(apex, base, bottom)),
            "below_base_to_bottom_stress_bounds_with_3px_each_m": rounded_values(
                [min(corner_values), max(corner_values)]),
        }
    return {
        "source": "https://www.youtube.com/watch?v=GTfgqGklnJQ&t=832s",
        "time_s": 832,
        "frame_width_height_px": [1280, 720],
        "plot_approx_bounds_xyxy_without_colour_bar": [647, 154, 955, 494],
        "apex_x_y": [837, apex],
        "elbow_x_y": [837, elbow],
        "front_vertex_x_y": [839, front],
        "visible_laser_spot_x_y": [841, laser],
        "chart_bottom_near_centre_xy": [839, bottom],
        "single_reference_used_m": 136.4,
        "required_base_y_for_apex_to_chart_bottom_1200_m_at_given_apex": rounding(
            apex + 136.4 * (bottom - apex) / 1200),
        "required_base_y_for_base_to_chart_bottom_1200_m_at_given_apex": rounding(
            (1200 * apex + 136.4 * bottom) / (1200 + 136.4)),
        "cases": result,
        "note": "The apex and two candidate bases are strokes or image features. None is justified as surveyed ground level. The bottom chart edge marks extent, not the bottom wall of an identified structure. This is an independent approximate image-row sanity check made before adopting any relative subsurface velocity.",
    }


def raster_register(pdf, debate, press, arf):
    import fitz
    import numpy as np
    from PIL import Image
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares

    def read(path):
        return np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255

    document = fitz.open(pdf)
    xref, = [i[0] for i in document[5].get_images() if i[2:4] == (642, 234)]
    pix = fitz.Pixmap(document, xref)
    reference = np.frombuffer(pix.samples, dtype="uint8").reshape(234, 642, 3) / 255
    x, y = np.meshgrid(np.arange(6, 636, 4), np.arange(4, 230, 4))
    coords = np.stack((x.ravel(), y.ravel()), axis=-1)
    target = reference[coords[:, 1], coords[:, 0]]
    fit_side = coords[:, 0] < 325

    def deform(q, params):
        x, y = q.T
        a, d, b, c, tx, ty = params[:6]
        return np.stack([a*x + b*y + tx, c*x + d*y + ty], axis=-1)

    def register(path, initial):
        image = read(path)

        def resample(params, mask):
            q = deform(coords[mask], params)
            raw = np.stack([map_coordinates(image[:, :, ch], q[:, [1, 0]].T,
                                            order=1, mode="nearest") for ch in range(3)], axis=-1)
            return raw * params[6:9] + params[9:12]

        def loss(params):
            return (resample(params, fit_side) - target[fit_side]).ravel()

        fit = least_squares(loss, [*initial, 1, 1, 1, 0, 0, 0],
                            loss="soft_l1", f_scale=.08, diff_step=.0005).x
        def report(mask):
            sample = resample(fit, mask)
            raw = target[mask]
            return {
                "N": int(np.sum(mask)),
                "RGB_correlation": rounded_values(np.corrcoef(sample[:, i], raw[:, i])[0, 1] for i in range(3)),
                "RGB_RMS_on_zero_to_one_scale": rounding(np.sqrt(np.mean((sample-raw)**2))),
            }

        yx = np.array([[0, 0], [641, 0], [641, 233], [0, 233]])
        return {
            "image_width_height": list(image.shape[:2][::-1]),
            "parameters_a_d_b_c_tx_ty_RGBgain_RGBoffset": [float(v) for v in fit],
            "projected_reference_corners_xy": np.round(deform(yx, fit), 3).tolist(),
            "fit_left": report(fit_side),
            "heldout_right": report(~fit_side),
        }

    return {
        "reference_source": SOURCES["abstract_shaft_raster"],
        "embedded_reference_size_px": [642, 234],
        "reference_sha256_RGB_bytes": hashlib.sha256(pix.samples).hexdigest(),
        "status": "A common rendered source image is supported. This is not a matching comparison of independent acquisitions.",
        "debate_1503_s": register(debate, [2, 2, 0, 0, 0, 127]),
        "press_597_s": register(press, [680/642, 248/234, 0, 0, 62, 285]),
        "arf_2026_page_png": register(arf, [1304/642, 472/234, 0, 0, 26, 176]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match", nargs=4, metavar=("PDF", "DEBATE_FRAME", "PRESS_FRAME", "ARF_PNG"))
    args = p.parse_args()
    result = {
        "as_of": "2026-12-14",
        "sources": SOURCES,
        "pyramid_height_m_present_used_and_original": HEIGHTS,
        "targets_as_stated_m": {
            "first_shaft_to_box_contact_below_base": 648,
            "longer_approximate_depth_some_presentations": 1200,
            "box_side_attributed_approximate": 80,
            "tube_diameter_assumed_for_original_80_m": 20,
        },
        "depth_height_ratios_order_136p4_137_143p5": {
            str(depth): rounded_values(depth / h for h in HEIGHTS)
            for depth in [648, 1200, 80]
        },
        "fraction_change_of_depth_by_swapping_136p4_for_137": rounding(137/136.4-1),
        "fraction_change_by_swapping_original_143p5_for_136p4": rounding(143.5/136.4-1),
        "depth_ratio_1200_over_648": rounding(1200/648),
        "biondi_podcast": {
            "delay_velocity_to_approx_1200_m_cue_starts_s": [1935.36, 1943.039, 1952.48, 1958, 1968.88],
            "pyramid_height_method_cue_starts_s": [1993.76, 1999.519, 2002.72, 2007.76, 2011.279, 2017.44, 2021.919],
            "comparison_section_board_frames_nominal_s": [1992.27, 2002.24, 2012.2, 2022.16],
            "comparison_section_board_visual": "Interview footage, no calibration figure in these sampled frames.",
            "illustrator_explanation_and_model_endpoint_s": [2098.4, 2121.92, 2157.84, 2168.16, 2171.52, 2186.72],
        },
        "metric_display_check": metric_display(),
        "higher_contrast_648_conditional_bright_band": landing_candidates_648(),
        "if_same_endpoint_datum_and_roof_vs_floor_sensitivity_m": {
            "nominal_gap": 1200 - 648,
            "gap_if_1200_from_apex_but_648_from_base": 1200 - 136.4 - 648,
            "remaining_gap_after_both_datum_and_80m_roof_floor_allowances": 1200 - 136.4 - 648 - 80,
        },
        "turin_same_ruler_sanity_check": turin_check(),
        "late_podcast_model_dimension_check": model_check(),
        "raster_check": raster_register(*args.match) if args.match else None,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
