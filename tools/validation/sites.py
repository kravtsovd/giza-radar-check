"""Trial 2, measured offsets and three pre-specified predictions per shaft.

Inputs are the anonymous coordinate file, terrain tiles and the three original
products listed in ../blind/protocol.json and ../khafre/protocol.json. No field
answer file is read here. The work folder holds parts of the original products.
"""
from __future__ import annotations
import argparse
import os
import fcntl
from tempfile import NamedTemporaryFile
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'blind'))
import locate
from locate import np, GEOD, DATES, N, Z, GAP, check, scene, radar, sweep, digest, write
import predict
from evaluate import load, require, locked
from verify_forecast import PREDICTOR

DESIGN = locked(ROOT, 'protocol.sha256')
PLAN = load(ROOT / 'protocol.json')
SITES = ('center', 'north', 'south')


def fingerprint(*parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode())
        h.update(b'\x00')
    return h.hexdigest()


def code_id():
    # keep the original model and audit the new geographic wrapper separately.
    require(predict.code_hash() == PREDICTOR, 'Original prediction implementation changed')
    require(PLAN['previous']['method_sha256'] == locate.LOCK, 'Original plan changed')
    require(PLAN['previous']['sensitivity_sha256'] == locate.EXTRA, 'Original sensitivity changed')
    return fingerprint(DESIGN, PREDICTOR, digest(ROOT / 'sites.py'))


def field():
    data = {name: h for h, name in (line.split() for line in (ROOT / 'field.sha256').read_text().splitlines())}
    require(set(data) == {'targets.json', 'key.json'}, 'Field receipt required')
    return data


def roster(path):
    check(path, field()['targets.json'])
    rows = locate.inputs(path)
    require(1 < len(rows) <= 80, 'Unexpected roster size')
    for r in rows:
        require(28 < r['lat'] < 31 and 30 < r['lon'] < 32, 'Coordinates outside study area')
        require(np.isfinite(r['horizontal_uncertainty_m']) and r['horizontal_uncertainty_m'] >= 0, 'Uncertainty')
        require(r['id'] and r['building_group'], 'Missing identifier')
    require(len({(r['lat'], r['lon']) for r in rows}) == len(rows), 'Duplicate coordinates')
    return rows


def moves(rows):
    coords = [rows]
    for heading in (0., 180.):
        out = []
        for r in rows:
            lon, lat, _ = GEOD.fwd(r['lon'], r['lat'], heading, 40.)
            bearing, _, dist = GEOD.inv(r['lon'], r['lat'], lon, lat)
            require(abs(dist - 40.) < 1e-6 and abs(abs(bearing) - heading) < 1.e-6, 'Bad displacement')
            require((lat > r['lat']) == (heading == 0.), 'Reversed decoy')
            out.append(dict(r, lat=lat, lon=lon))
        coords.append(out)
    return coords


def footprint(rows, heights):
    positions = [r for group in moves(rows) for r in group]
    terrain, layers = locate.surface(heights, positions)
    pts = locate.footprint(terrain)
    require(np.isfinite(pts).all(), 'Invalid sampling locations')
    require(pts.shape == (len(rows)*105, 3), 'Incomplete measurement stencil')
    return terrain, layers, pts


def fixed_json(path, data):
    payload = json.dumps(data, default=locate.g.encode, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path.exists():
        require(path.read_text() == payload, f'Cannot replace an existing record at {path.name}')
    else:
        with path.open('x') as f:
            f.write(payload)
    return digest(path)


def checksum(path):
    h = digest(path)
    leaf = path.with_suffix('.sha256')
    if not leaf.exists():
        with leaf.open('x') as f:
            f.write(h + '  ' + path.name + '\n')
    require(leaf.read_text().split() == [h, path.name], 'Checksum file mismatch')
    return h


def save_npz(path, **data):
    receipt = path.with_suffix('.sha256')
    require(not (path.exists() or receipt.exists()), 'Refusing to replace a sealed file')
    with NamedTemporaryFile(dir=path.parent, suffix='.writing') as f:
        np.savez_compressed(f, **data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    checksum(path)


def site_pair_counts(pts, n):
    centers = pts[7::35].reshape(3, n, 2)
    out = {}
    for a in range(3):
        for b in range(a, 3):
            difference = abs(centers[a, :, None] - centers[b, None, :])
            use = np.ones((n, n), bool)
            if a == b:
                use = np.triu(use, 1)
            pair = dict(pairs=int(use.sum()))
            for label, width in [('coarse', (128, 128)), ('fine', (24, 32))]:
                hit = (difference < width).all(axis=-1)
                pair[label] = int((hit & use).sum())
                if a != b:
                    pair[label + '_corresponding'] = int(np.trace(hit))
            out[SITES[a] + '_' + SITES[b]] = pair
    return out


def trace_blocks(shelf, sc, geom, used, inv, batch_id):
    # Only reuse local Fourier data after checking both bytes and input identities.
    manifest = shelf / 'fourier.json'
    if manifest.exists():
        identity = load(manifest)
        require(identity['batch'] == batch_id, 'Different source for Fourier cache')
        for name, h in identity['files'].items():
            check(shelf / name, h)
    else:
        for item in shelf.glob('fourier_*.*'):
            if item.suffix in ('.json', '.npy'):
                raise ValueError('Unsealed spectrum, use a fresh work folder for this date')
    info, X, err = radar.transforms(shelf, sc, geom, GAP, batch_id)
    if not manifest.exists():
        files = {p.name: digest(p) for p in sorted(shelf.glob('fourier_*.*'))}
        fixed_json(manifest, dict(batch=batch_id, files=files))
    require(max(err.values()) < 1.e-8, 'Fourier cross-check failed')
    info['pts'] = used
    qa = []
    t0 = time.monotonic()
    out = np.empty((len(used), N, 5))
    for start in range(0, len(used), 32):
        sub = slice(start, min(len(used), start + 32))
        p = shelf / f'part_{start:05d}.npz'
        if not p.exists():
            values, audit = sweep.trace(info, X, GAP, radar.BINS, subset=sub)
            audit.pop('mean_coherence')
            audit.pop('cluster_mean_coherence')
            save_npz(p, signature=batch_id, points=used[sub], raw=values, qa=json.dumps(audit))
        require(locked(shelf, p.with_suffix('.sha256').name) == digest(p), 'Part not sealed')
        with np.load(p, allow_pickle=False) as part:
            require(str(part['signature']) == batch_id and np.array_equal(part['points'], used[sub]), 'Part changed')
            out[sub] = part['raw']
            test = json.loads(str(part['qa']))
            require(test['grid_checks'] and test['grid_disagreements'] == 0, 'Coarse or fine tracker mismatch')
            qa.append(test)
        print(shelf.name, sub.stop, len(used), round(time.monotonic()-t0, 1), flush=True)
    require(np.isfinite(out).all(), 'Missing tracking data')
    return out[inv].reshape(3, -1, 35, N, 5), dict(
        direct_dft_error=err, grid_checks=sum(t['grid_checks'] for t in qa),
        grid_disagreements=sum(t['grid_disagreements'] for t in qa),
        max_direct_look_error=max(t['max_direct_look_error'] for t in qa),
        grid_max_error_px=max(t['grid_max_error_px'] for t in qa))


def measure(args, date, rows, points):
    work = args.work
    shelf = work / date
    shelf.mkdir(parents=True, exist_ok=True)
    path = work / (date + '.npz')
    with scene(args.root, date, verify=True) as sc:
        geom = locate.mapping(sc, points)
        pts = geom['pts']
        used, inv = np.unique(pts, axis=0, return_inverse=True)
        inv = inv.ravel()
        require(np.array_equal(used[inv], pts), 'Lost measurement order')
        tag = fingerprint(code_id(), field()['targets.json'], date, hashlib.sha256(points.astype('<f8').tobytes()).hexdigest())
        if not path.exists():
            print('measure', date, len(used), 'centers', flush=True)
            data, qa = trace_blocks(shelf, sc, geom, used, inv, tag)
            report = dict(signature=tag, files_verified=True, date=date, n=len(rows),
                          measurements=len(pts), unique_pixels=len(used), center_overlaps=site_pair_counts(pts, len(rows)),
                          median_coherence=np.median(data[..., 2], axis=(1, 2, 3)), **qa)
            fixed_json(shelf / 'audit.json', report)
            save_npz(path, signature=tag, ids=[r['id'] for r in rows], raw=data, points=pts,
                     spacing=geom['spacing'], scale=geom['scale_per_m'].reshape(3, -1, 35), dt=geom['dt'])
        require(locked(work, date + '.sha256') == digest(path), 'Unverified measurements')
        with np.load(path, allow_pickle=False) as data:
            require(str(data['signature']) == tag and data['ids'].tolist() == [r['id'] for r in rows], 'Input changed')
            require(np.array_equal(pts, data['points']), 'Changed radar addresses')
        return tag


def curves_for_date(rows, date, raw, scale, spacing, dt):
    require(raw.shape == (len(rows), 35, N, 5), 'Wrong input dimensions')
    perm = np.random.default_rng(710442 + int(date)).permutation(N)
    phases = np.random.default_rng(771021).uniform(0, 2*np.pi, len(rows))
    profiles = {name: np.zeros((len(rows), len(Z))) for name in predict.CASES}
    errors = []
    for i, r in enumerate(rows):
        now, err = predict.compute_one(raw[i], scale[i], spacing, dt, r, perm, predict.TUNE[i % 4], phases[i])
        for name in profiles:
            profiles[name][i] = now[name]
        errors.append(err)
    return profiles, max(errors)


def compute(work, rows, date, tag):
    data = work / (date + '.npz')
    dest = work / (date + '_profiles.npz')
    sign = fingerprint(tag, digest(data), code_id())
    if not dest.exists():
        with np.load(data, allow_pickle=False) as f:
            require(str(f['signature']) == tag, 'Wrong measurement')
            raw = f['raw']
            pack = {}
            for j, site in enumerate(SITES):
                print('fit', date, site, flush=True)
                p, err = curves_for_date(rows, date, raw[j], f['scale'][j], f['spacing'], float(f['dt']))
                for key, v in p.items():
                    pack[site + '_' + key] = v
                pack[site + '_err'] = err
            save_npz(dest, signature=sign, **pack)
    require(locked(work, date + '_profiles.sha256') == digest(dest), 'Profile file changed')
    with np.load(dest, allow_pickle=False) as f:
        require(str(f['signature']) == sign, 'Profile cache input changed')
        return {site: {k: f[site + '_' + k] for k in predict.CASES} for site in SITES}


def combine(rows, profiles):
    curves = predict.combine(profiles, rows)
    stack = np.stack([profiles[d]['open'] for d in DATES])
    for a in stack:
        for profile in a:
            if profile.max() > 0:
                profile /= profile.max()
    np.testing.assert_array_equal(np.sort(stack, axis=0)[1], curves['open'])
    result = []
    for i, r in enumerate(rows):
        forecast = {k: predict.guess(v[i]) for k, v in curves.items()}
        require(all(np.isfinite(v[i]).all() for v in curves.values()), 'Non-finite scores')
        row = curves['open'][i]
        idx = np.flatnonzero(row == max(row))
        expected = float(Z[idx[(len(idx) - 1) // 2]]) if max(row) > 0 else None
        require(forecast['open'] == expected, 'Wrong peak')
        result.append(dict(id=r['id'], predicted_m=forecast, injected_m=predict.TUNE[i % 4]))
    return result


def main():
    parser = locate.parser()
    parser.add_argument('--dates', choices=DATES, nargs='+', default=DATES)
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with (args.work / 'measurement.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


def run(args):
    rows = roster(args.targets)
    terrain, levels, pts = footprint(rows, args.heights)
    positions = dict(code=code_id(), plan=DESIGN, field=field(), sites=SITES, ids=[r['id'] for r in rows],
                     terrain_lat_lon_hae=terrain, dsm_geoid=levels)
    fixed_json(args.work / 'locations.json', positions)
    samples = {}
    for date in args.dates:
        if args.geometry_only:
            with scene(args.root, date, verify=False) as sc:
                geom = locate.mapping(sc, pts)
                print(date, site_pair_counts(geom['pts'], len(rows)), flush=True)
            continue
        tag = measure(args, date, rows, pts)
        samples[date] = compute(args.work, rows, date, tag)
    if set(samples) != set(DATES):
        return
    by_site = {s: combine(rows, {d: samples[d][s] for d in DATES}) for s in SITES}
    check_ids = {d: digest(args.work / d / 'audit.json') for d in DATES}
    result = dict(protocol=DESIGN, code=code_id(), implementation=PREDICTOR, field=field(), dates=DATES,
                  model='open', records=by_site, measurement_audits=check_ids)
    dest = args.work / 'forecast.json'
    fixed_json(dest, result)
    print('SEALED', checksum(dest), len(rows), len(SITES), flush=True)


if __name__ == '__main__':
    main()
