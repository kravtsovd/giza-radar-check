"""Stage A. Estimate signed-pair spacing from fixed mixed image strips."""
from itertools import product
from pathlib import Path
import hashlib
import json
import os

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

HERE = Path(__file__).resolve().parent
import os
INPUT = Path(os.environ.get('PORT_WORK', HERE.parent / 'independent_work'))
BLOCKS = ('20240916_100000', '20240916_216384', '20241004_100000', '20241004_216384')
OFFSETS = tuple(product((-32, -16, 0, 16, 32), (-16, -8, 0, 8, 16)))
CENTER = OFFSETS.index((0, 0))
CONTROLS = tuple(i for i in range(len(OFFSETS)) if i != CENTER)
MIN_SPACING = 24


def search(image_strip, row, first_row, spacings):
    """Search the complex image, with no calibration or injection metadata."""
    power = image_strip.real**2 + image_strip.imag**2
    pooled = np.array([
        np.convolve(power[:, c:c + 3].sum(axis=1), np.ones(5), 'valid')
        for c in range(0, 33, 8)
    ])
    relative_rows = row + np.array([dr for dr, dc in OFFSETS]) - first_row - 2
    column_bins = (np.array([dc for dr, dc in OFFSETS]) + 16) // 8
    relative_rows = relative_rows[:, None]
    column_bins = column_bins[:, None]

    def balanced(offsets):
        return np.minimum(pooled[column_bins, relative_rows + offsets],
                          pooled[column_bins, relative_rows - offsets])

    first = balanced(spacings)
    second = balanced(2 * spacings)
    profiles = {'two_orders': np.sqrt(first * second), 'single_pair': first}
    results = {}
    for key, scores in profiles.items():
        # NumPy argmax takes the first entry, which is the smallest spacing.
        best = np.argmax(scores, axis=1)
        maxima = scores[np.arange(len(OFFSETS)), best]
        rival_index = CONTROLS[int(np.argmax(maxima[list(CONTROLS)]))]
        point_score = maxima[CENTER]
        largest_rival = maxima[rival_index]
        results[key] = {
            'spacing_rows': int(spacings[best[CENTER]]),
            'first_order_pair_power': float(first[CENTER, best[CENTER]]),
            'second_order_pair_power': float(second[CENTER, best[CENTER]]),
            'score': float(point_score),
            'rival_score': float(largest_rival),
            'rival_offset_row_col': OFFSETS[rival_index],
            'location_win': bool(point_score > largest_rival),
            'number_of_rivals_at_least_central': int(np.sum(maxima[list(CONTROLS)] >= point_score)),
            'maxima_row_col_d_power': [[*offset, int(spacings[index]), float(value)]
                                        for offset, index, value in zip(OFFSETS, best, maxima)],
        }
    return results


def measurements():
    mixed_output = []
    point_output = []
    for block in BLOCKS:
        metadata = json.loads((INPUT / f'{block}_image_point.json').read_text())
        with np.load(INPUT / f'{block}_image.npz', allow_pickle=False) as source:
            background = source['image']
        for site_data in metadata['sites']:
            site = site_data['position']['id']
            row, col = site_data['position']['rc']
            max_spacing = min(row - 34, background.shape[0] - 1 - row - 34) // 2
            spacings = np.arange(MIN_SPACING, max_spacing + 1)
            first_row = row - 34 - 2 * max_spacing
            last_row = row + 34 + 2 * max_spacing
            rows = slice(first_row, last_row + 1)
            cols = slice(col - 17, col + 18)
            background_strip = background[rows, cols].astype(np.complex128)
            assert background_strip.shape == (last_row - first_row + 1, 35)
            desc = {'block': block, 'site': site, 'centre_row_col': [row, col],
                    'spacing_min_max_rows': [int(spacings[0]), int(spacings[-1])]}
            mixed_output.append({**desc, 'scenario': 'unchanged',
                                 'peaks': search(background_strip, row, first_row, spacings)})
            with np.load(INPUT / f'{block}_image_point_{site}.npz', allow_pickle=False) as source:
                mapped_cols = source['cols']
                start_col = np.searchsorted(mapped_cols, col - 17)
                stop_col = start_col + 35
                assert np.array_equal(mapped_cols[start_col:stop_col], np.arange(col - 17, col + 18))
                echo = source['images'][:, rows, start_col:stop_col].astype(np.complex128)
            assert echo.shape == (3, *background_strip.shape)
            amplitude = float(site_data['equal_power_scale'])
            for level_index, label in enumerate(('static', '1mm', '10mm')):
                echo_equal = amplitude * echo[level_index]
                point_output.append({**desc, 'scenario': label,
                                     'peaks': search(echo_equal, row, first_row, spacings)})
                for power_ratio in (1, 100):
                    strip = background_strip + np.sqrt(power_ratio) * echo_equal
                    mixed_output.append({**desc, 'scenario': f'{label}_power_{power_ratio}',
                                         'peaks': search(strip, row, first_row, spacings)})
    return mixed_output, point_output


if __name__ == '__main__':
    mixed, isolated = measurements()
    for name, cases in (('power_mixed', mixed), ('power_isolated', isolated)):
        filename = HERE / f'{name}.json'
        # Fail closed if an already frozen scoring result would be overwritten.
        with filename.open('x') as output:
            json.dump({'algorithm_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       'cases': cases}, output, indent=2)
            output.write('\n')
        print(f'{filename.name} {len(cases)} {hashlib.sha256(filename.read_bytes()).hexdigest()}')
