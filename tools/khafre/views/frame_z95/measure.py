"""Read conference frames and compare annotation positions in display pixels."""
from pathlib import Path
from itertools import permutations
import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates, label
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / 'five_author88'


def load_image(path):
    return np.asarray(Image.open(path).convert('RGB')).astype(float)


def rounded(values, decimals=1):
    return np.asarray(values).round(decimals).tolist()


def transform(points, coefficients):
    homogeneous = np.c_[points, np.ones(len(points))]
    return np.sum(homogeneous[:, :, None] * coefficients.reshape(3, 2), axis=1)


def rms(values):
    return float(np.sqrt(np.mean(values ** 2)))


# Pixel centres are indexed from the top-left of their original full frames.
bologna_clear = load_image(ARCHIVE / 'x8QMW2i-iSA_2775.jpg')
bologna_early = load_image(ARCHIVE / 'x8QMW2i-iSA_2684.jpg')
bologna_marked = load_image(ARCHIVE / 'x8QMW2i-iSA_2806.jpg')
spoleto = load_image(HERE / 'JUdocRQ7NyQ_3350.000.png')

# Circle centres and initial border controls were read by eye at twice native size.
bologna_points = np.array([[600, 364], [810, 367], [713, 457], [581, 502], [807, 555]])
spoleto_points = np.array([[534, 351], [565, 242], [620, 294], [711, 294], [668, 406]])
bologna_corners = [[428, 227], [428, 675], [858, 675]]
spoleto_corners = [[458, 53], [279, 487], [696, 657]]
initial, _, _, _ = np.linalg.lstsq(np.c_[bologna_corners, np.ones(3)], spoleto_corners, rcond=None)

# Use the blue/green tomography texture to refine the raster match. A robust loss
# downweights the drawn circles, labels, arrows and the part hidden by the next panel.
yy, xx = np.mgrid[251:650:4, 450:837:4]
samples = np.c_[xx.ravel(), yy.ravel()]

def broad_mask(output_points):
    return (output_points[:, 0] < 790) & ((output_points[:, 0] > 445) | (output_points[:, 1] < 390))

keep = broad_mask(transform(samples, initial))
samples = samples[keep]
target_rgb = bologna_clear[samples[:, 1], samples[:, 0]]


def sample_rgb(image, coordinates):
    return np.stack([map_coordinates(image[:, :, i], coordinates.T[::-1], order=1, prefilter=False)
                     for i in range(3)], axis=-1)


def residuals(coefficients):
    predicted = sample_rgb(spoleto, transform(samples, coefficients))
    return ((predicted - target_rgb) / 255.0).ravel()


fit = least_squares(residuals, initial.ravel(), loss='soft_l1', f_scale=0.035, max_nfev=40)
projection = transform(bologna_points, fit.x)
all_distances = np.linalg.norm(projection[:, None] - spoleto_points[None, :], axis=2)
independent_nearest = np.argmin(all_distances, axis=1)
row_index = np.arange(5)
best_one_to_one = min(permutations(range(5)), key=lambda cols: sum(all_distances[row_index, cols] ** 2))

# Evaluate the repeated Bologna raster with an ROI that excludes the white border.
y0, y1, x0, x1 = 238, 667, 435, 851
roi = (slice(y0, y1), slice(x0, x1))
d_repeat = np.abs(bologna_early[roi] - bologna_clear[roi]).mean(axis=2)
d_labels = np.abs(bologna_marked[roi] - bologna_clear[roi]).mean(axis=2)
hull = ConvexHull(bologna_points)

# Inspect whether the annotated upper band of the Spoleto range/depth profile
# can be segmented into stable warm lobes. Use a narrow hue band for the
# displayed palette and filter JPEG/video speckle using a minimum component size.
# This does not invert the colour scale or calibrate radar amplitude.
profile = load_image(HERE / 'JUdocRQ7NyQ_3520.000.png')
window = profile[323:500, 439:811].astype(np.uint8)
hsv = np.asarray(Image.fromarray(window).convert('HSV'))
hue, sat, val = [hsv[:, :, i] for i in range(3)]
components = []
for max_hue in (12, 18, 24, 30, 36):
    warm = ((hue <= max_hue) | (hue > 248)) & (sat >= 150) & (val >= 160)
    mask, number = label(warm, structure=np.ones((3, 3), dtype=int))
    areas = [(i, int((mask == i).sum())) for i in range(1, number + 1)]
    clusters = []
    for cluster, area in sorted(areas, key=lambda item: item[1], reverse=True):
        if area < 100:
            continue
        yy, xx = np.where(mask == cluster)
        clusters.append({'area_screen_px2': area, 'width_screen_px': int(xx.max() - xx.min() + 1)})
    components.append({'maximum_hue_on_0_to_255_scale': max_hue, 'clusters': clusters})

results = {
    'bologna_source': 'https://www.youtube.com/watch?v=x8QMW2i-iSA&t=2806s',
    'spoleto_source': 'https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=3350s',
    'units': 'full-frame displayed pixels. Visual annotation centres are approximate.',
    'annotation_order': 'Bologna in reading order. Spoleto labels 1 through 5.',
    'bologna_frame_dimensions_px': [1280, 720],
    'bologna_annotation_centres_xy_px': bologna_points.tolist(),
    'bologna_centre_bounding_box_width_height_px': np.ptp(bologna_points, axis=0).tolist(),
    'bologna_centre_hull_area_screen_px2': round(hull.volume, 1),
    'bologna_centre_hull_share_of_inset': round(hull.volume / ((858 - 428) * (675 - 227)), 4),
    'bologna_inset_rgb_comparison': {
        'comparison_region_xyxy': [x0, y0, x1, y1],
        '2684_vs_2775_median_mean_absolute_rgb': [float(np.median(d_repeat)), float(d_repeat.mean())],
        '2775_vs_2806_median_mean_absolute_rgb': [float(np.median(d_labels)), float(d_labels.mean())],
        '2775_vs_2806_fraction_above_24_rgb_levels': float((d_labels > 24).mean()),
    },
    'spoleto_frame_dimensions_px': [1920, 1080],
    'spoleto_circles_centres_xy_px': spoleto_points.tolist(),
    'bologna_to_spoleto_affine_rows_x_y_constant': rounded(fit.x.reshape(3, 2), 6),
    'bologna_points_projected_to_spoleto_px': rounded(projection),
    'distances_to_nearest_spoleto_circle_px': rounded(all_distances[row_index, independent_nearest]),
    'one_based_independent_nearest_spoleto_labels': (independent_nearest + 1).tolist(),
    'best_one_to_one_spoleto_labels': (np.array(best_one_to_one) + 1).tolist(),
    'best_one_to_one_distances_px': rounded(all_distances[row_index, best_one_to_one]),
    'fit_median_rgb_error_initial_final_levels': [round(np.median(np.abs(residuals(coef))) * 255, 1) for coef in (initial, fit.x)],
    'fit_rms_initial_final_rgb_levels': [round(rms(residuals(coef)) * 255, 1) for coef in (initial, fit.x)],
    'spoleto_profile_hue_control': {
        'source': 'https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=3520s',
        'profile_a_upper_roi_xyxy': [439, 323, 811, 500],
        'units': 'display pixel widths and counts of thresholded pixels',
        'minimum_8_connected_component_area_px2': 100,
        'components': components,
    },
}
(HERE / 'measurement.json').write_text(json.dumps(results, indent=2) + '\n')

# Show the measured fit on the source frame so the linked map is auditable.
left = Image.fromarray(bologna_marked.astype(np.uint8)).crop((425, 223, 862, 679))
right = Image.fromarray(spoleto.astype(np.uint8)).crop((275, 45, 815, 662))
canvas = Image.new('RGB', (left.width + right.width + 12, max(left.height, right.height)), '#101010')
canvas.paste(left, (0, 0))
canvas.paste(right, (left.width + 12, 0))
draw = ImageDraw.Draw(canvas)
for index, (x, y) in enumerate(bologna_points):
    x -= 425
    y -= 223
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline='#ff77ff', width=2)
    draw.text((x + 8, y - 15), f'B{index + 1}', fill='#ffbbff', stroke_width=1, stroke_fill='black')
for index, (x, y) in enumerate(projection):
    x += left.width + 12 - 275
    y -= 45
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline='#ff77ff', width=2)
    draw.text((x + 8, y - 15), f'B{index + 1}', fill='#ffbbff', stroke_width=1, stroke_fill='black')
canvas.save(HERE / 'bologna_spoleto_control.jpg', quality=91)
print(json.dumps(results, indent=2))
