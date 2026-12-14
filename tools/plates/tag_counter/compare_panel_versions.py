"""Match the June and October plot texture and check the omitted lower rows."""
from pathlib import Path
import hashlib
import json

from PIL import Image
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CROPS = {
    'b': ((726, 882, 25, 265), (0.622, -72.4, 0.449, 38.1), (227, 268), (272, 307)),
    'c': ((287, 452, 360, 570), (0.626, -72.6, 0.450, 38.8), (579, 618), (625, 655)),
    'e': ((729, 884, 360, 570), (0.624, -74.0, 0.449, 39.2), (579, 618), (626, 655)),
}


def gray(path):
    im = np.array(Image.open(path).convert('RGB'), dtype=float)
    # Use green for blue heatmaps. In the black-and-white plot this is close
    # to intensity and de-emphasizes the red labeling.
    return im[:, :, 1]


def points(rect):
    x0, x1, y0, y1 = rect
    return np.meshgrid(np.arange(x0, x1, 3), np.arange(y0, y1, 3))


def compare(source, target, rect, transform):
    sx, ox, sy, oy = transform
    xx, yy = points(rect)
    old = source[yy, xx]
    new = map_coordinates(target, [sy * yy + oy, sx * xx + ox], order=1)
    aa, bb = old.ravel(), new.ravel()
    return float(np.corrcoef(aa, bb)[0, 1])


def fit_one(source, target, spec):
    rect, start, upper_holdout, lower_holdout = spec
    solution = minimize(
        lambda p: -compare(source, target, rect, p),
        start, method='Powell',
        bounds=[(p - margin, p + margin) for p, margin in zip(start, (0.025, 16, 0.026, 9))],
        options={'xtol': 0.00001, 'ftol': 0.00001, 'maxiter': 14},
    )
    transform = solution.x
    probe_xmin, probe_xmax = rect[:2]
    return {
        'matrix': transform.tolist(),
        'notation': 'June x = p[0] * October x + p[1]. June y = p[2] * October y + p[3].',
        'fit_correlation': compare(source, target, rect, transform),
        'holdout_near_boundary_r': compare(source, target, (*rect[:2], *upper_holdout), transform),
        'holdout_tag_region_r': compare(source, target, (probe_xmin, probe_xmax, *lower_holdout), transform),
        'lower_holdout_october_rows': list(lower_holdout),
    }


def main():
    late = PROJECT / 'khafre_multiview/JUdocRQ7NyQ_3790.000.png'
    early = HERE / '6BBWf19RMAk-4145-native.jpg'
    src = gray(late)
    dst = gray(early)
    results = {
        'inputs': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (late, early)},
        'method': 'Fit axis-aligned screen scale by green channel texture in the interior above the final tags, then check withheld rows at the height of the added label tips. Pearson r measures texture agreement and is independent of any reading of the printed axis.',
        'panels': {label: fit_one(src, dst, spec) for label, spec in CROPS.items()},
    }
    (HERE / 'plot_versions.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
