#!/usr/bin/env python3
"""Recheck the phase and power plans using small cached cutouts and public PVP."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zipfile import ZIP_STORED, ZipFile

import numpy as np

C = 299792458.0
BANDS = ('full', 'low', 'high')
LABELS = ('scene', '0', '1', '10', 'four', 'am')
ORDERS = np.array([-2, -1, 1, 2])
WEIGHTS = np.array([1., -1., -1., 1.])
KEYS = ('kh_disc', 'kh_ing_basso', 'kh_orizz', 'kh_camera')
PHASE_PLAN = 'https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688317884'
POWER_PLAN = 'https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687311912'


def digest(path):
    with path.open('rb') as f:
        return sha256_stream(f)


def sha256_stream(f):
    h = sha256()
    while block := f.read(65536):
        h.update(block)
    return h.hexdigest()


def read_json(work, stem):
    return json.loads((work / (stem + '.json')).read_text())


def public_range(url, start, length):
    # Accept only bounded responses, from the public origin named in the plans.
    assert url.startswith('https://capella-open-data.s3.us-west-2.amazonaws.com/')
    assert 0 < length < 24000
    end = start + length - 1
    req = Request(url, headers={'Range': f'bytes={start}-{end}'})
    with urlopen(req, timeout=12) as f:
        assert f.status == 206
        assert f.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
        raw = f.read(length + 1)
        assert len(raw) == length
    return raw


def acquisition(url):
    header = public_range(url, 0, 1024)
    fields = {k: int(v) for k, v in re.findall(r'(\w+) := (\d+)', header.decode('ascii'))}
    xml = public_range(url, fields['XML_BLOCK_BYTE_OFFSET'], fields['XML_BLOCK_SIZE'])
    root = ElementTree.fromstring(xml)
    for node in root.iter():
        node.tag = node.tag.rsplit('}', 1)[-1]
    assert root.findtext('Global/SGN') == '1'
    columns = ('TxPos', 'RcvPos', 'TxVel', 'SRPPos', 'SC0', 'SCSS')
    loc = {name: slice(int(root.findtext(f'PVP/{name}/Offset')),
                      int(root.findtext(f'PVP/{name}/Offset')) +
                      int(root.findtext(f'PVP/{name}/Size'))) for name in columns}
    return (url, fields, loc, int(root.findtext('Data/NumBytesPVP')),
            int(root.findtext('Data/Channel/NumSamples')), sha256(xml).hexdigest())


def geometry(acq, image):
    url, fields, loc, stride, nf, xml_hash = acq
    assert stride % 8 == 0 and nf % 8 == 0
    ref_start = fields['PVP_BLOCK_BYTE_OFFSET']
    start, count = image['first'], image['count']
    indices = (start, start + count//2, start + count - 1)
    byte_positions = [ref_start + i*stride for i in indices]
    assert all(p + stride <= fields['SIGNAL_BLOCK_BYTE_OFFSET'] for p in byte_positions)
    records = [public_range(url, p, stride) for p in byte_positions]
    a, b, c = [np.frombuffer(row, dtype='>f8') for row in records]
    ref = b[loc['SRPPos']]
    np.testing.assert_array_equal(a[loc['SRPPos']], ref)
    np.testing.assert_array_equal(c[loc['SRPPos']], ref)

    def unit(v):
        return v / np.linalg.norm(v)

    tx = b[loc['TxPos']] - ref
    rx = b[loc['RcvPos']] - ref
    up = unit(ref / np.array([1., 1., (1.0 - 1/298.257223563)**2]))
    sight = unit(-tx)
    u = unit(sight - np.dot(sight, up)*up)
    az = unit(np.cross(u, up))
    if np.dot(az, b[loc['TxVel']]) < 0:
        az = -az
    f0, df = float(b[loc['SC0']][0]), float(b[loc['SCSS']][0])
    fc = {band: f0 + df*j for band, j in zip(BANDS, (nf//2, nf//8, 7*nf//8))}
    rays = [unit(z[loc['TxPos']] - ref) for z in (a, c)]
    dy = C / (8*fc['full']*math.acos(np.clip(rays[0] @ rays[1], -1, 1)))
    dx = C / (2*nf*df*np.linalg.norm(sight - np.dot(sight, up)*up))
    np.testing.assert_allclose([dy, dx], image['spacing_m'], rtol=2e-8)
    receipt = dict(url=url, xml_sha256=xml_hash, pvp_indices=indices,
                   pvp_offsets=byte_positions, record_sha256=[sha256(x).hexdigest() for x in records],
                   centers_hz=fc, pulse_record_bytes=stride, scene_point_ecf_m=ref.tolist())
    return tx, rx, u, az, fc, receipt


def path_phase(g, image, rc, d, band):
    tx, rx, u, az, fc, _ = g
    row, col = rc
    height, width = image['native_rows'], image['shape'][1]
    cy, cx = map(np.float32, image['center'])
    dy, dx = map(np.float32, image['spacing_m'])
    x = cx + dx*np.float32(col - width//2)
    y = cy + dy*np.float32(row - height//2)
    y_offsets = cy + dy*(row - height//2 + ORDERS*d).astype(np.float32)
    baseline = float(x)*u + float(y)*az
    points = float(x)*u + y_offsets[:, None].astype(float)*az
    # Evaluate a stable distance difference rather than subtracting two long paths.
    delta = points - baseline
    metres = np.zeros(4)
    for platform in (tx, rx):
        origin = baseline - platform
        metres += np.sum(delta*(2*origin + delta), axis=1) / (
            np.linalg.norm(origin + delta, axis=1) + np.linalg.norm(origin))
    return metres * (2*math.pi*fc[band]/C)


def cs(angles, geometry_phase):
    return math.cos(math.remainder(float(WEIGHTS @ (angles - geometry_phase)), 2*math.pi))


def phase_label(closure):
    if closure is None or closure == 0:
        return 'unknown'
    return 'phase' if closure < 0 else 'amplitude'


def band_model(spacings, centers):
    full, low, high = (spacings[k] for k in BANDS)
    c = centers['full']
    fixed = [low - full, high - full]
    time = [v - full*c/centers[k] for k, v in (('low', low), ('high', high))]
    f, t = math.fsum(x*x for x in fixed), math.fsum(x*x for x in time)
    name, residual = ('temporal', time) if t < f else ('fixed', fixed)
    return ('undecided' if f == t or max(map(abs, residual)) > 2 else name), [f, t]


def smallest_false_temporal(d, centers):
    """Quantify integer-location sensitivity starting from an exactly fixed pattern."""
    offsets = []
    for a in range(-12, 13):
        for b in range(-12, 13):
            trial = dict(full=d, low=d+a, high=d+b)
            if band_model(trial, centers)[0] == 'temporal':
                offsets.append((max(abs(a), abs(b)), abs(a)+abs(b), a, b))
    return min(offsets)


def calc_gate(wins, d, scale, nominal):
    index = (d * scale['Hz_per_row']) / scale['Hz_per_index']
    upper = 2.4 / 0.036858797794585174
    label = min(index, upper)*0.036858797794585174 + max(index - upper, 0)*0.08074816571554078
    return bool(wins and abs(label - nominal) <= 2), label


def npz_member(path, member):
    # These NPZ entries are uncompressed. Map each member without loading the full images.
    with ZipFile(path) as archive:
        info = archive.getinfo(member + '.npy')
        assert info.compress_type == ZIP_STORED
    with path.open('rb') as f:
        f.seek(info.header_offset)
        local = f.read(30)
        assert local[:4] == b'PK\x03\x04'
        name, extra = struct.unpack_from('<HH', local, 26)
        f.seek(name + extra, 1)
        version = np.lib.format.read_magic(f)
        assert version == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        assert not dtype.hasobject and not fortran
        return np.memmap(path, mode='r', dtype=dtype, shape=shape, offset=f.tell())


def cutouts(work, row, band):
    stem, site = row['block'], row['id']
    path = work / f'{stem}_split_{site}_{band}.npz'
    height = npz_member(path, 'am').shape[0]
    c = row['rc'][1]
    n = slice(c - 17, c + 18)
    contents = {k: np.array(npz_member(path, k)) for k in (
        ('four', 'am') if band == 'full' else LABELS)}
    if band == 'full':
        data = work / f'{stem}_point_{site}.npz'
        cols = npz_member(data, 'cols')
        local = int(np.searchsorted(cols, c - 17))
        np.testing.assert_array_equal(cols[local:local + 35], np.arange(c-17, c+18))
        echo = npz_member(data, 'images')
        for j, k in enumerate(('0', '1', '10')):
            contents[k] = np.array(echo[j, :height, local:local + 35])
        contents['scene'] = np.array(npz_member(work / f'{stem}.npz', 'image')[:height, n])
    return contents


def search(pixels, row):
    assert pixels.shape[1] == 35
    p = np.abs(pixels.astype(np.complex128))**2
    starts = range(row - 34, row + 31, 16)
    lim = min(starts[0], len(p) - 5 - starts[-1]) // 2
    distance = np.arange(24, lim + 1)
    scores = []
    for left in range(0, 33, 8):
        band_power = np.convolve(p[:, left:left+3].sum(axis=1), np.ones(5), mode='valid')
        for bottom in starts:
            near = np.minimum(band_power[bottom - distance], band_power[bottom + distance])
            far = np.minimum(band_power[bottom - 2*distance], band_power[bottom + 2*distance])
            values = np.sqrt(near * far)
            j = int(np.argmax(values))
            scores.append((float(values[j]), int(distance[j])))
    score, d = scores.pop(12)
    rival = max(v[0] for v in scores)
    return score, d, score > rival, rival


def nuisance(data, center, expected, amp_scale):
    # Approximate the output for the quadrature first harmonic of a fixed echo.
    # Assign each AZ row to its nearest nominal harmonic, with boundaries at half a spacing.
    x = (np.arange(len(data['am'])) - center) / expected
    change = (abs(x) >= .5) & (abs(x) < 1.5)
    stationary = np.float32(amp_scale) * data['0']
    modulated = data['am'] - stationary
    added = modulated.copy()
    added[change] *= 1j
    added += stationary
    e = float(np.sum(np.abs(added)**2) / np.sum(np.abs(data['am'])**2))
    return added, e


def run(work):
    phase = read_json(work, 'independent_phase')
    split = read_json(work, 'independent_split')
    peaks = read_json(work, 'independent_peaks')
    assert phase['plan'] == PHASE_PLAN and split['plan'] == POWER_PLAN
    assert phase['source'] == digest(work/'independent_split.json')
    assert split['prior_sha256'] == digest(work/'independent_peaks.json')
    assert len(phase['rows']) == len(split['rows']) == len(peaks['rows']) == 16
    inputs = {url: acquisition(url) for url in dict.fromkeys(v[0] for v in split['inputs'].values())}
    images = {k: read_json(work, k) for k in split['inputs']}
    geoms = {k: geometry(inputs[v[0]], images[k]) for k, v in split['inputs'].items()}
    error = {k: 0.0 for k in ('path_radians', 'closure', 'archive_power_rel',
                              'archive_complex_abs', 'model_sse', 'depth_label_m')}
    results = []
    for prow, srow, krow in zip(phase['rows'], split['rows'], peaks['rows'], strict=True):
        key, image = srow['block'], images[srow['block']]
        g = geoms[key]
        assert g[4] == srow['centers_Hz']
        assert prow['block'] == krow['block'] == key
        assert prow['id'] == krow['id'] == srow['id']
        row, col = srow['rc']
        saved = {case: dict() for case in prow['trials']}
        custom = {}
        for b in BANDS:
            data = cutouts(work, srow, b)
            init = float(srow['files'][b]['diagnostics']['am_range'][1])/2
            target = krow['offset_input_rows']*g[4]['full']/g[4][b]
            echo, ratio = nuisance(data, row, target, init)
            for case, record in prow['trials'].items():
                cache = record['bands'][b]
                label = srow['trials'][case]['bands'][b]
                if case == 'scene':
                    signal = data['scene']
                else:
                    _, p, k = case.split('_')
                    gain = np.float32(srow['full_band_scale'] * math.sqrt(int(p)))
                    signal = data['scene'] + gain * data[k]
                score, d, win, rival = search(signal, row)
                assert (d, win) == (label['offset'], label['wins'])
                assert d == cache['spacing']
                err = max(abs(val/ref-1.0) for val, ref in (
                    (score, cache['power_pair']), (rival, label['best_neighbor_power'])))
                error['archive_power_rel'] = max(error['archive_power_rel'], err)
                values = signal[row + ORDERS*d, 17].astype(np.complex128)
                archived = np.array(cache['absolute']) * np.exp(1j*np.array(cache['angles']))
                error['archive_complex_abs'] = max(error['archive_complex_abs'], float(max(abs(values-archived))))
                correction = path_phase(g, image, srow['rc'], d, b)
                error['path_radians'] = max(error['path_radians'], float(max(abs(correction-cache['path_phase']))))
                angle = np.angle(values)
                closure = cs(angle, correction)
                raw = cs(angle, 0.)
                error['closure'] = max(error['closure'], abs(closure-cache['focus']), abs(raw-cache['raw']))
                saved[case][b] = dict(d=d, wins=win, closure=closure, raw=raw,
                                      quadratic_phase=float(WEIGHTS@correction))
            added = data['scene'] + np.float32(10*srow['full_band_scale'])*echo
            score, d, win, rival = search(added, row)
            custom[b] = dict(d=d, wins=win,
                             closure=cs(np.angle(added[row+ORDERS*d, 17]),
                                        path_phase(g, image, srow['rc'], d, b)),
                             cutout_energy_ratio=ratio, spatial_ratio=score/rival)
        saved['quadrature'] = custom
        for case, bands in saved.items():
            status, sse = band_model({k: v['d'] for k, v in bands.items()}, g[4])
            full = bands['full']
            gate, depth = calc_gate(full['wins'], full['d'], krow['scale'], krow['depth_input_m'])
            closure = full['closure']
            pcount = sum(v['closure'] < 0 for v in bands.values())
            call = phase_label(closure)
            if case != 'quadrature':
                a, b = prow['trials'][case], srow['trials'][case]
                assert (status, gate, call) == (b['model'], b['gate'], a['primary'])
                assert ('phase' if pcount >= 2 else 'amplitude') == a['vote']
                assert phase_label(full['raw']) == a['plain']
                assert (bands['low']['wins'] and bands['high']['wins']) == b['quarters_win']
                if case in krow['trials']:
                    prior = krow['trials'][case]['two']
                    assert (full['d'], full['wins'], gate) == (
                        prior['offset'], prior['wins'], prior['both'])
                error['model_sse'] = max(error['model_sse'], abs(sse[0]-b['offset_sse']['fixed']),
                                         abs(sse[1]-b['offset_sse']['temporal']))
                error['depth_label_m'] = max(error['depth_label_m'], abs(depth-b['conditional_label_m']))
            saved[case] = dict(model=status, sse=sse, gate=gate, label=call,
                               depth_label_m=depth, bands=bands)
        fixed_d = saved['mixed_100_four']['bands']['full']['d']
        largest, total, low, high = smallest_false_temporal(fixed_d, g[4])
        point = npz_member(work / f"{key}_point_{srow['id']}.npz", 'delay')
        path_difference = point[2] - point[0]
        span = g[4]['high'] - g[4]['low']
        max_phase_lever = float(2*math.pi*span*np.max(abs(path_difference))/C)
        results.append(dict(block=key, site=srow['id'], imposed_spacing_rows=krow['offset_input_rows'],
                            imposed_hz=krow['Hz_input'], cases=saved,
                            high_power_motion_path_change_mm=[
                                float(1000*np.min(path_difference)), float(1000*np.max(path_difference))],
                            max_low_to_high_differential_phase_rad=max_phase_lever,
                            fixed_spacing_flip=dict(max_rows=largest, total_rows=total,
                                                    low_shift_rows=low, high_shift_rows=high)))
    assert max(error.values()) < 1e-6, error
    counts = {}
    for case in results[0]['cases']:
        trials = [r['cases'][case] for r in results]
        counts[case] = dict(
            spatial_and_label=sum(x['gate'] for x in trials),
            temporal_and_gate=sum(x['gate'] and x['model']=='temporal' for x in trials),
            fixed_and_gate=sum(x['gate'] and x['model']=='fixed' for x in trials),
            phase_and_temporal_and_gate=sum(x['gate'] and x['model']=='temporal' and
                                           x['label']=='phase' for x in trials),
            phase_full=sum(x['label']=='phase' for x in trials),
            phase_full_minmax=[min(x['bands']['full']['closure'] for x in trials),
                               max(x['bands']['full']['closure'] for x in trials)],
            quarter_wins=sum(x['bands']['low']['wins'] and x['bands']['high']['wins'] for x in trials))
    by_site = {site: [row['cases'] for row in results if row['site'] == site] for site in KEYS}
    assert all(len(rows) == 4 for rows in by_site.values())

    def joint(trials, wanted, value, model=None):
        def pass_case(trial, expectation):
            return trial['gate'] and value(trial) == expectation and (
                model is None or trial['model'] == model)

        return [site for site, rows in by_site.items()
                if all(pass_case(row[name], want)
                       for row in rows for name, want in zip(trials, wanted))]

    motion, real, fixed = 'mixed_100_10', 'mixed_100_am', 'mixed_100_four'
    phases = ('phase', 'amplitude')
    stages = dict(
        split=joint((motion, fixed), ('temporal', 'fixed'), lambda t: t['model']),
        phase=joint((motion, real), phases, lambda t: t['label']),
        phase_and_temporal=joint((motion, real), phases, lambda t: t['label'], 'temporal'),
        phase_raw=joint((motion, real), phases, lambda t: phase_label(t['bands']['full']['raw'])),
    )
    assert stages['split'] == split['selected']
    assert stages['phase'] == phase['sites']['primary']['joint']
    assert stages['phase_and_temporal'] == phase['sites']['primary']['joint_temporal']
    assert stages['phase_raw'] == phase['sites']['plain']['joint']
    return dict(plans=[PHASE_PLAN, POWER_PLAN], errors=error, stages=stages,
                metadata={k:v[-1] for k,v in geoms.items()}, counts=counts, cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path(__file__).resolve().parent.parent / 'independent_work')
    args = parser.parse_args()
    print(json.dumps(run(args.work), indent=2, allow_nan=False))
