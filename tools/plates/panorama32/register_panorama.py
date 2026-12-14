"""Register exported figures at video/slide/PDF pixel level.

Run from the repository root with NumPy, Pillow, SciPy. Only files beside
this script are written. All mappings are of screenshot pixels.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent

ZOOM_POINTS = [
    (318, 633), (405, 602), (514, 520), (542, 578), (665, 414),
    (711, 416), (805, 400), (1144, 471), (950, 510), (1060, 433),
    (1084, 696), (800, 632), (484, 698), (688, 573), (644, 353),
]
PAN_POINTS = [
    (160, 540), (250, 650), (355, 660), (539, 481), (578, 455),
    (674, 471), (812, 480), (949, 485), (1055, 545), (1219, 510),
    (652, 295), (883, 287), (1158, 339), (1230, 636), (903, 593),
    (576, 237), (739, 605), (1060, 561),
]
CLOSER_POINTS = [
    (318, 633), (405, 602), (514, 520), (542, 578), (665, 414),
    (711, 416), (804, 400), (950, 510), (845, 459), (800, 632),
    (484, 698), (688, 573), (644, 353),
]

VIDEO_ZOOM_POINTS = [(30 + .64*x, 205 + .64*y) for x,y in ZOOM_POINTS]
SPECS = [
    ('zoom-to-panorama', 125, 124, (0.2285, 419.3, 0.2195, 365.85), ZOOM_POINTS, 'green', 54, 3, (0.055, 12, 0.060, 12)),
    ('zoom-to-closer-contrast', 125, 126, (1.26, -65.0, 1.24, -192.0), CLOSER_POINTS, 'edge', 26, 3, (0.11, 35, 0.11, 35)),
    ('alternate-arrow-to-panorama', 127, 124, (1, 0, 1, 2), PAN_POINTS, 'green', 17, 3, (0.035, 9, 0.035, 9)),
    ('panorama-to-abstract', 124, 'pdf', (0.691, 14, 0.743, -118), PAN_POINTS, 'green', 28, 3, (0.04, 18, 0.04, 17)),
    ('video-zoom-to-video-panorama', 'video-6114', 'video-6089',
     (0.228, 290, 0.228, 390), VIDEO_ZOOM_POINTS, 'green', 35, 2, (0.055, 12, 0.06, 12)),
    ('panorama-to-video-panorama', 124, 'video-6089',
     (0.64, 29, 0.637, 205), PAN_POINTS, 'green', 30, 3, (0.035, 16, 0.035, 16)),
    ('zoom-to-video-zoom', 125, 'video-6114',
     (0.64, 30, 0.637, 205), ZOOM_POINTS, 'green', 30, 3, (0.035, 16, 0.035, 16)),
]


def path_for(panel):
    if panel == 'pdf':
        return HERE / 'pdf7-000.jpg'
    if str(panel).startswith('video-'):
        return HERE / f'{panel}.png'
    return HERE / f'opus-{panel}.png'


def load(panel, feature):
    rgb = np.asarray(Image.open(path_for(panel)).convert('RGB'), float)
    value = rgb[:, :, 1]
    if feature == 'edge':
        xg = gaussian_filter(value, sigma=2.0, order=(0, 1))
        yg = gaussian_filter(value, sigma=2.0, order=(1, 0))
        value = np.hypot(xg, yg)
    return value


def map_points(points, model):
    sx, tx, sy, ty = model
    return points * (sx, sy) + (tx, ty)


def normalized_rows(image, blocks):
    blocks = np.asarray(blocks)
    values = map_coordinates(image, [blocks[:, :, 1].ravel(), blocks[:, :, 0].ravel()], order=1)
    values = values.reshape(blocks.shape[:2])
    values -= values.mean(axis=1, keepdims=True)
    values /= np.maximum(1e-6, np.linalg.norm(values, axis=1, keepdims=True))
    return values


def fit_patches(src, dst, start, centres, radius, stride, bounds):
    centres = np.array(centres, dtype=float)
    ox, oy = np.meshgrid(np.arange(-radius, radius+1, stride), np.arange(-radius, radius+1, stride))
    offsets = np.column_stack((ox.ravel(), oy.ravel()))
    grid = centres[:, None, :] + offsets[None, :, :]
    x0, y0 = centres.mean(axis=0)
    origin = np.array([x0, y0])
    sx, tx, sy, ty = start
    parameters = np.array([sx, sx * x0 + tx, sy, sy * y0 + ty])
    expected = normalized_rows(src, grid)

    def center_to_global(model):
        mx, u0, my, v0 = model
        return np.array([mx, u0 - mx * x0, my, v0 - my * y0])

    def ncc(model):
        return np.sum(expected * normalized_rows(dst, map_points(grid-origin, model)), axis=1)

    # Every third patch is withheld. Excluding low-ranked training patches
    # accommodates arrow overlays. Held-out patches are evaluated as-is.
    train = np.arange(len(centres)) % 3 != 1

    def objective(model):
        return -float(np.sort(ncc(model)[train])[1:].mean())

    opt = minimize(
        objective, parameters, method='Powell',
        bounds=[(p-d,p+d) for p,d in zip(parameters,bounds)],
        options={'xtol': 0.0001, 'ftol': 0.00001, 'maxiter': 17},
    )
    best = center_to_global(opt.x)
    scores = ncc(opt.x)
    return {
        'map_sx_tx_sy_ty': best.tolist(),
        'threshold_for_strong_patches': 0.65,
        'patches': [
            {'source_xy': p.tolist(), 'target_xy': q.tolist(), 'used_to_fit': bool(t),
             'ncc': float(r), 'strong': bool(r >= 0.65)}
            for p, q, t, r in zip(centres, map_points(centres, best), train, scores)
        ],
        'median_train_ncc': float(np.median(scores[train])),
        'median_holdout_ncc': float(np.median(scores[~train])),
        'strong_train_count': int(np.sum(scores[train] >= .65)),
        'strong_holdout_count': int(np.sum(scores[~train] >= .65)),
        'train_count': int(train.sum()), 'holdout_count': int((~train).sum()),
        'parameters_reference_centre': list(origin),
    }


def main():
    results = {}
    for name, source_id, target_id, guess, points, channel, radius, stride, bounds in SPECS:
        src = load(source_id, channel)
        dst = load(target_id, channel)
        match = fit_patches(src, dst, guess, points, radius, stride, bounds)
        match['source'] = path_for(source_id).name
        match['target'] = path_for(target_id).name
        match['image_channel_used'] = channel
        results[name] = match
        print(name, np.round(match['map_sx_tx_sy_ty'], 5),
              round(match['median_train_ncc'], 4), round(match['median_holdout_ncc'], 4),
              match['strong_train_count'], match['strong_holdout_count'])
    dependencies = sorted({p[name] for p in results.values() for name in ('source','target')})
    out = {
        'coordinate_convention': '0-based image pixel centres, x right, y down',
        'input_sha256': {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in dependencies},
        'registrations': results,
    }
    (HERE/'registration.json').write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    main()
