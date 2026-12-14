"""Independent check of the p41 placement with a different crop and fit.
Sources are napoli_sources.PDF and zed_projector.PAPER. Use zed_compass.py for the primary check.
"""
# Subtract per-row means to test texture across the layers.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares


def color_field(rgb, sigma):
    r, g, b = rgb.transpose(2, 0, 1)
    channels = np.array(((r - b) / 255, (g - 0.5 * (r + b)) / 255))
    return gaussian_filter(channels, (0, sigma, sigma))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def samples(field, xy):
    return np.stack([map_coordinates(c, xy[::-1], order=1, mode="nearest") for c in field], axis=-1)


def mapped(p, x, y):
    sx, sy, dx, dy = p[:4]
    if len(p) == 6:
        h, v = p[4:]
    else:
        h, v = 0, 0
    return np.asarray((sx * x + h * y + dx, sy * y + v * x + dy))


def fit_scalars(a, b, use):
    x, y = a[use], b[use]
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    gain = np.sum((x - xm) * (y - ym), axis=0) / np.sum((x - xm) ** 2, axis=0)
    return gain, ym - gain * xm


def summarize_loss(a, b, gain, offset):
    diff = gain * a + offset - b
    return {
        "pearson_channels": [corr(a[:, i], b[:, i]) for i in range(a.shape[1])],
        "rmse_in_input_8bit_levels": (255 * np.sqrt(np.mean(diff**2, axis=0))).tolist(),
        "n_sampled_points": len(a),
    }


def same_row_changes(a, b):
    # Remove each row's horizontal mean. Identical vertical layering alone
    # cannot pass this comparison of across-width structure.
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return [corr(a[..., i].ravel(), b[..., i].ravel()) for i in range(a.shape[-1])]


def analyze(name, reference, target, bounds, init, ranges):
    x0, x1, y0, y1 = bounds
    x, y = np.meshgrid(np.arange(x0, x1, 5), np.arange(y0, y1, 5))
    known = samples(target, (x, y))
    train = (y < (y0 + 0.32 * (y1 - y0))) | (y > (y0 + 0.76 * (y1 - y0)))
    hold = ~train
    allowed = {"bounds": ranges, "max_nfev": 85, "xtol": 1e-8, "ftol": 1e-8, "x_scale": [0.1, 0.1, 40, 40]}

    def residual(p):
        guessed = samples(reference, mapped(p, x, y))
        gain, offset = fit_scalars(guessed, known, train)
        return (guessed[train] * gain + offset - known[train]).ravel()

    fit = least_squares(residual, init, loss="soft_l1", f_scale=0.018, **allowed)
    chosen = samples(reference, mapped(fit.x, x, y))
    gain, offset = fit_scalars(chosen, known, train)
    primary = summarize_loss(chosen[hold], known[hold], gain, offset)
    common_hold = np.any(hold, axis=1)
    primary["horizontal_texture_pearson_after_row_demeaning"] = same_row_changes(
        chosen[common_hold], known[common_hold]
    )
    primary["adjacent_5px_row_difference_pearson"] = [
        corr(np.diff(chosen[common_hold, :, i], axis=0).ravel(),
             np.diff(known[common_hold, :, i], axis=0).ravel())
        for i in range(2)
    ]
    controls = []
    for shift in ((-60, 0), (-30, 0), (-15, 0), (15, 0), (30, 0), (60, 0),
                  (0, -50), (0, -25), (0, -10), (0, 10), (0, 25), (0, 50)):
        sample_xy = mapped(fit.x, x, y) + np.asarray(shift)[:, None, None]
        valid = (sample_xy[0] >= 0) & (sample_xy[0] <= reference.shape[2] - 1) & (
            sample_xy[1] >= 0) & (sample_xy[1] <= reference.shape[1] - 1)
        comp = samples(reference, sample_xy)
        comp_gain, comp_offset = fit_scalars(comp, known, train & valid)
        control = summarize_loss(comp[hold & valid], known[hold & valid], comp_gain, comp_offset)
        nominal = summarize_loss(chosen[hold & valid], known[hold & valid], gain, offset)
        controls.append({"reference_shift_xy_px": shift, "score": control, "same_support_unshifted": nominal})
    mirror_xy = mapped(fit.x, x, y)
    xrefmin, xrefmax = mirror_xy[0].min(), mirror_xy[0].max()
    mirror_xy[0] = xrefmin + xrefmax - mirror_xy[0]
    mirror = samples(reference, mirror_xy)
    mg, mo = fit_scalars(mirror, known, train)
    rot = mapped(fit.x, x, y)
    rx, ry = (np.min(rot[0]) + np.max(rot[0])) / 2, (np.min(rot[1]) + np.max(rot[1])) / 2
    rot_x = rx + (rot[1] - ry) * (xrefmax - xrefmin) / (rot[1].max() - rot[1].min())
    rot_y = ry - (rot[0] - rx) * (rot[1].max() - rot[1].min()) / (xrefmax - xrefmin)
    turn = samples(reference, (rot_x, rot_y))
    tg, to = fit_scalars(turn, known, train)
    flex = least_squares(
        residual, np.r_[fit.x, 0, 0], loss="soft_l1", f_scale=0.018,
        bounds=(list(ranges[0]) + [-0.08, -0.08], list(ranges[1]) + [0.08, 0.08]),
        max_nfev=85, x_scale=[0.1, 0.1, 40, 40, 0.02, 0.02],
    )
    free = samples(reference, mapped(flex.x, x, y))
    fg, fo = fit_scalars(free, known, train)
    local = []
    for xa, xb in zip(np.linspace(x0, x1, 5)[:-1], np.linspace(x0, x1, 5)[1:]):
        for ya, yb in zip(np.linspace(y0, y1, 7)[:-1], np.linspace(y0, y1, 7)[1:]):
            sub = hold & (x >= xa) & (x < xb) & (y >= ya) & (y < yb)
            if sub.sum() >= 16:
                local.append({
                    "target_bounds_xy_px": [xa, ya, xb, yb],
                    **summarize_loss(chosen[sub], known[sub], gain, offset),
                })
    return {
        "target": name,
        "reference_origin_full_fig28_xy": [930, 21],
        "target_bounds_x0_x1_y0_y1": bounds,
        "sample_step_px": 5,
        "training_fractional_target_y": [[0, 0.32], [0.76, 1]],
        "coordinates": "Reference xy = (sx * target_x + dx, sy * target_y + dy), with origin at the field crop. Pixel-centre coordinates.",
        "scale_translation_xy": fit.x.tolist(), "initial": init, "color_gain": gain.tolist(), "offset": offset.tolist(),
        "train": summarize_loss(chosen[train], known[train], gain, offset),
        "heldout": primary,
        "fixed_translated_controls": controls,
        "fixed_mirror": summarize_loss(mirror[hold], known[hold], mg, mo),
        "fixed_transposed_rot90_control_normalized_box": summarize_loss(turn[hold], known[hold], tg, to),
        "with_shear_sx_sy_dx_dy_hx_vy": {"fit": flex.x.tolist(), "heldout": summarize_loss(free[hold], known[hold], fg, fo)},
        "individual_holdout_tiles": local,
    }


def check(full,plane):
    ref = color_field(full.astype(float)[21:582, 930:1372], 1.8)
    a = color_field(full.astype(float)[11:573, 247:689], 1.8)
    nap = color_field(plane.astype(float), 2.5)
    tests = [
        analyze("Fig28a field crop; origin (247,11)", ref, a, (14, 427, 14, 543),
                [1, 1, 0, 0], ([0.95, 0.95, -10, -10], [1.05, 1.05, 10, 10])),
        analyze("Napoli raster xref 252", ref, nap, (42, 445, 18, 697),
                [0.60, 0.74, 120, 0], ([0.41, 0.60, 67, -20], [0.85, 0.84, 173, 47])),
    ]

    return tests
