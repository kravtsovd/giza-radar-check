"""Bounded 2D template checks around the lower figure tags, with a positive control."""
from pathlib import Path
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve


HERE = Path(__file__).resolve().parent
OCTOBER = HERE.parent/'khafre_multiview'/'JUdocRQ7NyQ_3790.000.png'
TEMPLATE = (282, 354, 1200, 647)
REGIONS = {
    'October b': (761, 259, 861, 316),
    'October c': (335, 609, 438, 666),
    'October d': (549, 610, 650, 666),
    'October e': (774, 610, 868, 666),
}
FILL = (0.54, 0.64, 0.74, 0.84, 0.94)
R_THRESHOLD = 0.65


def channel(path):
    return Image.open(path).convert('RGB').getchannel('G')


def features(img, mode):
    val = np.array(img, dtype=float)
    if mode == 'highpass':
        return val - gaussian_filter(val, sigma=2.0)
    return val


def search(area, tmpl, mode):
    shape = (area.width, area.height)
    target = features(area, mode)
    top = {'r': -1}
    attempt_count = 0
    for fill_x in FILL:
        for fill_y in FILL:
            size = (round(shape[0]*fill_x), round(shape[1]*fill_y))
            q = tmpl.resize(size, Image.Resampling.BILINEAR)
            sample = features(q, mode)
            for flipped in (False, True):
                test = sample[:, ::-1].copy() if flipped else sample.copy()
                test -= test.mean()
                wn = np.linalg.norm(test)
                ones = np.ones(test.shape)
                sum_a = fftconvolve(target, ones, mode='valid')
                sum_q = fftconvolve(target**2, ones, mode='valid')
                variances = np.maximum(0, sum_q - sum_a**2/test.size)
                denom = np.maximum(1e-12, wn * np.sqrt(variances))
                values = fftconvolve(target, test[::-1, ::-1], mode='valid') / denom
                y, x = np.unravel_index(np.argmax(values), values.shape)
                val = float(values[y, x])
                if val > top['r']:
                    top = {'r': val, 'xy_in_region': [int(x), int(y)], 'scale_fill_xy': [fill_x, fill_y],
                           'template_size': list(size), 'x_mirrored': flipped, 'mode': mode}
                attempt_count += 1
    return top, attempt_count


def positive_control(template, panel, mapping, template_rect):
    x0, y0, x1, y1 = template_rect
    sx, tx, sy, ty = mapping
    panel_array = np.array(panel, dtype=float)
    width, height = 75, 33
    xs, ys = np.meshgrid(np.linspace(x0, x1-1, width), np.linspace(y0, y1-1, height))
    resized = map_coordinates(panel_array, [ys * sy + ty, xs * sx + tx], order=1)
    probe = template.resize((width,height), Image.Resampling.BILINEAR)
    return {mode: float(np.corrcoef(features(probe,mode).ravel(), features(resized,mode).ravel())[0,1])
            for mode in ('density','highpass')}


def main():
    zoom_file = HERE/'opus-125.png'
    panorama_file = HERE/'opus-127.png'  # same plot without arrow on the tested region
    template = channel(zoom_file).crop(TEMPLATE)
    panorama = channel(panorama_file)
    octave = channel(OCTOBER)
    regs = json.loads((HERE/'registration.json').read_text())['registrations']
    clean_map = regs['zoom-to-panorama']['map_sx_tx_sy_ty'].copy()
    clean_map[3] -= regs['alternate-arrow-to-panorama']['map_sx_tx_sy_ty'][3]
    control = positive_control(template, panorama, clean_map, TEMPLATE)
    motifs = {}
    for name, rect in REGIONS.items():
        candidate = {}
        n = 0
        for mode in ('density','highpass'):
            top, attempted = search(octave.crop(rect),template,mode)
            candidate[mode] = top
            n += attempted
        motifs[name] = {'xyxy': list(rect), 'tested_hypotheses': n, 'best': candidate}
    hits = sum(max(v['r'] for v in result['best'].values()) >= R_THRESHOLD for result in motifs.values())
    results = {
        'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (zoom_file, panorama_file, OCTOBER)},
        'purpose': 'Try a bounded direct transfer of distinctive 2D March texture near the claimed boxes to each October tag window. A different tomographic slice is expected to fail even if an object is the same. No vertical datum correction can be measured from a failure.',
        'template_xyxy_zoom_125': list(TEMPLATE),
        'search_scope': 'All translations with overlap contained in area, 5 x-size fractions times 5 y-size fractions times 2 horizontal orientations in each channel. Two features: green-channel intensity and local high-pass that subtracts Gaussian sigma 2. Plot annotations were not manually removed.',
        'positive_control_registered_panorama_r': control,
        'success_threshold_r': R_THRESHOLD,
        'strong_candidate_windows': hits,
        'tested_windows': len(motifs),
        'results': motifs,
    }
    (HERE/'october_test.json').write_text(json.dumps(results, indent=2)+'\n')
    print('positive',control)
    for key,res in motifs.items():
        print(key,[round(v['r'],3) for v in res['best'].values()])
    print('passed',hits,'of',len(motifs))


if __name__ == '__main__':
    main()
