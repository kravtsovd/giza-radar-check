"""Compare screen coordinates of the model, annotations, and printed scales."""
from pathlib import Path
import hashlib
import json

from PIL import Image
import numpy as np
from scipy.ndimage import map_coordinates


HERE = Path(__file__).resolve().parent
DIGITIZATION = HERE / 'digitization.json'
PROJECT = HERE.parent


def least_squares_1d(x, y):
    return np.polyfit(np.asarray(x, dtype=float), np.asarray(y, dtype=float), 1)


def model_comparison(points, images):
    names, source, target = zip(*points)
    march = np.array(source)
    october = np.array(target)
    fit = np.array([least_squares_1d(march[:, dim], october[:, dim]) for dim in (0, 1)])
    predicted = march * fit[:, 0] + fit[:, 1]
    residual = np.linalg.norm(predicted - october, axis=1)
    # Independently check colour texture over the full model rectangle.
    # Mask the plain dark background by keeping coloured and high-contrast parts.
    xs, ys = np.meshgrid(np.arange(270, 545, 3), np.arange(220, 680, 3))
    old = images['march'][ys, xs]
    mask = (np.ptp(old, axis=2) > 32) | (np.min(old, axis=2) > 125)
    subset_x, subset_y, subset_rgb = xs[mask], ys[mask], old[mask]
    new_x = fit[0, 0] * subset_x + fit[0, 1]
    new_y = fit[1, 0] * subset_y + fit[1, 1]
    aligned_rgb = np.column_stack([
        map_coordinates(images['october'][:, :, c], [new_y, new_x], order=1)
        for c in range(3)
    ])
    return {
        'method': 'Independent scale and translation in x and y using nine matching plotted landmarks.',
        'march_to_october_axis_scale_intercept_xy': fit.tolist(),
        'per_landmark_residual_px': dict(zip(names, residual.tolist())),
        'rmse_px': float(np.sqrt(np.mean(residual**2))),
        'colored_model_image_samples': int(mask.sum()),
        'each_color_channel_pearson_r': [
            float(np.corrcoef(subset_rgb[:, c], aligned_rgb[:, c])[0, 1]) for c in range(3)
        ],
    }


def y_to_height(piecewise, y):
    # The lower interval is appropriate for these annotations. Extrapolation
    # below -1200 is used only for the bottom edge of the drawn white box.
    (h1, y1), (h2, y2) = piecewise[-2:]
    return h1 + (y - y1) * (h2 - h1) / (y2 - y1)


def endpoint_reading(panel_b):
    ticks = panel_b['tick_number_y']
    height, yy = np.array(ticks).T
    linear = least_squares_1d(yy, height)
    axis_x, xx = np.array(panel_b['x_label_number_x']).T
    xfit = least_squares_1d(xx, axis_x)
    box_y = panel_b['lower_box_y_ranges']
    march_depth_m = 648.0
    results = {}
    for tag, (x, y) in panel_b['tag_tip_xy'].items():
        h = y_to_height(ticks, y)
        alt = float(linear @ [y, 1])
        results[tag] = {
            'tip_display_xy_px': [x, y],
            'range_azimuth_index_px_approx': float(xfit @ [x, 1]),
            'printed_height_m_lower_tick_segment': h,
            'printed_height_m_full_axis_fit': alt,
            'required_october_axis_height_of_march_ground_zero_for_648m': h + march_depth_m,
            'illustrative_height_m_with_tip_and_lower_ticks_pm_2px': [
                y_to_height(ticks, y - 4), y_to_height(ticks, y + 4)
            ],
        }
    return {
        'label_to_label_slopes_m_per_image_px': (np.diff(height) / np.diff(yy)).tolist(),
        'full_axis_linear_fit': linear.tolist(),
        'full_axis_tick_residuals_m': (linear[0] * yy + linear[1] - height).tolist(),
        'printed_height_m_white_box_edges': [y_to_height(ticks, y) for y in box_y],
        'targets': results,
    }


def pixel_panels(panels):
    details = {}
    for n in ['c', 'd', 'e']:
        panel = panels[n]
        vals, rows = np.array(panel['vertical_tick_number_y']).T
        yfit = least_squares_1d(rows, vals)
        details[n] = {
            'panel_y_axis_pixel_index_per_image_px': yfit.tolist(),
            'tag_y_index_approx': {tag: float(yfit @ [xy[1], 1]) for tag, xy in panel['tag_tip_xy'].items()},
        }
    return details


def main():
    data = json.loads(DIGITIZATION.read_text())
    paths = {key: PROJECT / value for key, value in data['inputs'].items()}
    frames = {key: np.asarray(Image.open(path).convert('RGB'), dtype=float) for key, path in paths.items()}
    panels = data['october_panels']
    results = {
        'input_sha256': {
            key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()
        },
        'digitization_sha256': hashlib.sha256(DIGITIZATION.read_bytes()).hexdigest(),
        'is_same_view_comparison': model_comparison(data['model_pairs'], frames),
        'metric_plot_readings': endpoint_reading(panels['b']),
        'other_plot_readings': pixel_panels(panels),
        'limits': 'The values in metres are a readout of the printed axis. They are not independent measurements of depth. The October slide does not locate its vertical datum on the pyramid or register the model in metric 3D.'
    }
    (HERE / 'measurements.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
