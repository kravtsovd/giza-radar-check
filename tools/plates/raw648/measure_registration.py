"""Register hosted screenshots using color texture patches in their displayed plots."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
# Patches chosen on colored plot texture, with minimal drawing overlay in the 80 source.
PATCH_CENTERS_80 = [
    (106, 192), (124, 274), (174, 251), (195, 367), (215, 536),
    (279, 440), (303, 445), (209, 581), (388, 191), (367, 623),
    (437, 630), (538, 340), (489, 648), (578, 672), (500, 742),
]
# Width,height,number of initial sx/sy fixtures; origin at the upper-left pixel centre.
PAIRS = [
    (80, 82, (1.292, 1.297, -47.3, -211.4)),
    (80, 83, (1.29, 1.29, -25.0, -211.0)),
    (80, 91, (1.542, 0.978, 92.1, -60.3)),
    (91, 92, (0.2627, 1.0, 77.0, 9.0)),
]


def load(panel):
    rgb = np.asarray(Image.open(HERE / f'opus-{panel}.png').convert('RGB'), float)
    # Preserve texture in blue signal rows by emphasizing green, while keeping
    # the red/yellow/blue boundary visible.
    return 0.15 * rgb[:, :, 0] + rgb[:, :, 1] - 0.12 * rgb[:, :, 2]


def apply(model, xy):
    x, y = xy.T
    u, v = (x - 400) / 500, (y - 400) / 500
    c, d, e, f, g, h, a, b = model
    w = 1 + a * u + b * v
    return np.column_stack(((c * u + d * v + e) / w, (f * u + g * v + h) / w))


def from_scale(initial):
    sx, sy, dx, dy = initial
    return np.array([sx * 500, 0, sx * 400 + dx, 0, sy * 500, sy * 400 + dy, 0, 0])


def texture_registration(left_id, right_id, initial, centers):
    left, right = load(left_id), load(right_id)
    ox, oy = np.meshgrid(np.arange(-10, 11, 2), np.arange(-9, 10, 2))
    offsets = np.column_stack((ox.ravel(), oy.ravel()))
    xy = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    expected = map_coordinates(left, [xy[:, 1], xy[:, 0]], order=1).reshape(len(centers), -1)
    expected -= np.mean(expected, axis=1, keepdims=True)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)

    def correlations(model):
        uv = apply(model, xy)
        sample = map_coordinates(right, [uv[:, 1], uv[:, 0]], order=1).reshape(len(centers), -1)
        sample -= np.mean(sample, axis=1, keepdims=True)
        norm = np.linalg.norm(sample, axis=1, keepdims=True)
        sample /= np.maximum(norm, 1e-6)
        return np.sum(expected * sample, axis=1)

    aff = from_scale(initial)
    # Lower-tail patches can be obscured by line annotations or screen text.
    def objective(params):
        z = np.sort(correlations(params))
        return -z[3:].mean()

    # Freeze off-diagonal terms for the first four-parameter optimisation.
    inds = [0, 2, 4, 5]

    def fill(values):
        result = aff.copy()
        result[inds] = values
        return result

    fit = minimize(
        lambda p: objective(fill(p)), aff[inds], method='Powell',
        options={'maxiter': 20, 'xtol': 0.005, 'ftol': 0.00002},
    )
    simple = fill(fit.x)
    varied = minimize(
        objective, simple, method='Powell',
        options={'maxiter': 23, 'xtol': 0.002, 'ftol': 0.00002},
    )
    advanced = varied.x
    control = np.array([[x, y] for x in range(150, 801, 100) for y in range(120, 661, 60)])
    if left_id == 80:
        control = control[(control[:, 0] <= 590) & (control[:, 1] >= 169)]
    return {
        'from': left_id, 'to': right_id,
        'simple': simple.tolist(), 'projective': advanced.tolist(),
        'patches': [
            {'from_xy': list(center), 'to_xy': list(target), 'simple_ncc': float(r1), 'projective_ncc': float(r2)}
            for center, target, r1, r2 in zip(centers, apply(advanced, centers), correlations(simple), correlations(advanced))
        ],
        'max_global_model_disagreement_xy_px': np.max(np.abs(apply(simple, control)-apply(advanced, control)), axis=0).tolist(),
    }


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'registrations.json')
    args = parser.parse_args()
    patches80 = np.asarray(PATCH_CENTERS_80, dtype=float)
    specs = {
        'coordinate_convention': 'pixel centre x,y with top-left 0,0',
        'transform': 'apply() contains normalized projective definition',
        'inputs': {
            f'opus-{n}.png': file_sha256(HERE / f'opus-{n}.png') for n in [80, 82, 83, 91, 92]
        },
        'registrations': [],
    }
    for left, right, init in PAIRS:
        centers = patches80 if left == 80 else apply(from_scale(PAIRS[2][2]), patches80)
        fit = texture_registration(left, right, init, centers)
        specs['registrations'].append(fit)
        corr = np.array([p['projective_ncc'] for p in fit['patches']])
        print(f'{left}->{right}:', round(float(np.median(corr)), 4), np.round(fit['simple'], 3),
              np.round(fit['max_global_model_disagreement_xy_px'], 2))
    args.output.write_text(json.dumps(specs, indent=2) + '\n')


if __name__ == '__main__':
    main()
