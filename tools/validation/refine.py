"""Second context precision for the same withheld targets, no access to depths.

The signed calibration, sample order, weights, quality criteria and geographic
controls are shared with sites.py. The cache identity and tracker differ. See
precision_plan.json and https://github.com/kravtsovd/giza-radar-check/issues/2.
"""
from __future__ import annotations
import fcntl
import hashlib
import json
import time
from pathlib import Path
import sites as primary
from sites import (ROOT, DESIGN, DATES, SITES, PREDICTOR, locate, N, GAP, radar,
                   np, require, locked, digest, load, check, scene, field, roster,
                   site_pair_counts, footprint, fingerprint, fixed_json, save_npz,
                   combine, compute, checksum)
import precision
from precision import FINE

ADDENDUM = locked(ROOT, 'precision_plan.sha256')
EXT = load(ROOT / 'precision_plan.json')


def code_id():
    # never reuse shifts from the coarser run, even for the same pixel.
    base = primary.code_id()
    require(DESIGN == EXT['protocol_sha256'] and base == EXT['code_sha256'], 'Original code changed')
    require(field() == {k+'.json':EXT[what+'_sha256'] for k,what in [('targets','targets'),('key','answers')]},
            'Different survey')
    require(FINE == .0001 and GAP == 88.57 and radar.BINS == 850, 'Registration settings changed')
    return fingerprint(base, ADDENDUM, digest(Path(precision.__file__)), digest(Path(__file__)))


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
            values, audit = precision.trace(info, X, GAP, radar.BINS, subset=sub)
            audit.pop('mean_coherence')
            audit.pop('cluster_mean_coherence')
            save_npz(p, signature=batch_id, points=used[sub], raw=values, qa=json.dumps(audit))
        require(locked(shelf, p.with_suffix('.sha256').name) == digest(p), 'Part not sealed')
        with np.load(p, allow_pickle=False) as part:
            require(str(part['signature']) == batch_id and np.array_equal(part['points'], used[sub]), 'Part changed')
            out[sub] = part['raw']
            test = json.loads(str(part['qa']))
            require(test['grid_checks'] and test['grid_disagreements'] == 0, 'Coarse or fine tracker mismatch')
            require(test['context_disagreements'] == 0 and test['context_px'] == test['core_px'] == FINE,
                    'Context mismatch')
            qa.append(test)
        print(shelf.name, sub.stop, len(used), round(time.monotonic()-t0, 1), flush=True)
    require(np.isfinite(out).all(), 'Missing tracking data')
    return out[inv].reshape(3, -1, 35, N, 5), dict(
        context_px=FINE, core_px=FINE, context_disagreements=sum(t['context_disagreements'] for t in qa),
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
    positions = dict(code=code_id(), plan=DESIGN, refinement=ADDENDUM, field=field(), sites=SITES, ids=[r['id'] for r in rows],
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
    result = dict(protocol=DESIGN, refinement=ADDENDUM, code=code_id(), implementation=PREDICTOR, field=field(), dates=DATES,
                  model='open', records=by_site, measurement_audits=check_ids)
    dest = args.work / 'forecast.json'
    fixed_json(dest, result)
    print('SEALED', checksum(dest), len(rows), len(SITES), flush=True)


if __name__ == '__main__':
    main()

