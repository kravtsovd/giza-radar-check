"""Position-only audit of Junker G I-South plans against two optical renderings."""

import csv
import json
from pathlib import Path
from math import atan, atan2, cos, degrees, radians, sin, sinh, sqrt, pi

import numpy as np

HERE = Path(__file__).resolve().parent
FIELD = HERE.parents[2] / 'data/evidence/holdout/J'
SEALED = FIELD / 'sealed'
ORIGIN = np.array([31.1345, 29.9777])
TILE_ORIGIN = np.array([78716013, 55384347])
WORLD = 256 * 2**19
A = 6378137.0
E2 = 6.6943799901413165e-3
LAT = radians(ORIGIN[1])
W = sqrt(1 - E2 * sin(LAT)**2)
SCALE = pi / 180 * np.array([A / W * cos(LAT), A * (1-E2) / W**3])


def load(path):
    return json.loads(path.read_text())


def local(lonlat):
    return (np.array(lonlat) - ORIGIN) * SCALE


def lonlat(en):
    return (en / SCALE + ORIGIN).tolist()


def display_to_en(xy):
    p, q = (np.array(xy) / 2 + TILE_ORIGIN) / WORLD
    return local([360 * p - 180, degrees(atan(sinh(pi * (1 - 2*q))))])


def nrm(v):
    return float(np.linalg.norm(v))


def summary(values):
    return {'count': len(values), 'median': float(np.median(values)), 'max': max(values),
            'rms': float(np.sqrt(np.mean(np.square(values))))}


def fit(pixels, ground, mode='affine'):
    pixels, ground = np.asarray(pixels), np.asarray(ground)
    if mode == 'affine':
        return np.linalg.lstsq(np.c_[pixels, np.ones(len(pixels))], ground, rcond=None)[0]
    # Reflect the image axes once: plan +x points north, plan +y east.
    mirror = np.array([[0, 1], [1, 0]])
    centred = (pixels - pixels.mean(axis=0)) @ mirror
    refs = ground - ground.mean(axis=0)
    a = np.sum(centred * refs) / np.sum(centred**2)
    b = np.sum(centred[:, 0] * refs[:, 1] - centred[:, 1] * refs[:, 0]) / np.sum(centred**2)
    jac = mirror @ np.array([[a, b], [-b, a]])
    return np.r_[jac, [ground.mean(axis=0) - pixels.mean(axis=0) @ jac]]


def predict(matrix, pixel):
    return np.r_[pixel, 1] @ matrix


def models(groups, mode):
    variants = {'full': fit(*map(np.concatenate, zip(*groups.values())), mode)}
    for label in groups:
        subset = [v for k,v in groups.items() if k != label]
        variants[label] = fit(*map(np.concatenate, zip(*subset)), mode)
    return variants


def optical_group(rows):
    array = np.asarray(rows)
    return array[:, :2], [display_to_en(xy) for xy in array[:, 2:]]


def audit_models(inputs, legacy):
    sets = {}
    for sheet, data in legacy.items():
        groups = inputs['optical_wall_controls'][sheet]
        extra = inputs['extra_north_wall_east_end_controls'][sheet]
        sets[sheet] = {
            'world_west': {name: optical_group(rows) for name, rows in groups.items()},
            'world_west_plus_east_terminus': {name: optical_group(rows + extra[name]) for name, rows in groups.items()},
            'cfa_polygons': {
                name: (np.array(pts), np.array([local(p) for p in data['control_geometries_wgs84'][name]]))
                for name, pts in data['control_pixels'].items()
            },
        }
    matrix_dict, receipts = {}, {}
    for sheet, families in sets.items():
        matrix_dict[sheet], receipts[sheet] = {}, {}
        for name, groups in families.items():
            for kind in ('affine','similarity'):
                key = f'{name}_{kind}'
                variants = models(groups, kind)
                matrix_dict[sheet][key] = variants
                matrix = variants['full']
                errors = {label: [nrm(predict(variants[label], p) - g) for p,g in zip(*grp)]
                          for label, grp in groups.items()}
                inside = [nrm(predict(matrix, p) - g) for grp in groups.values() for p,g in zip(*grp)]
                receipts[sheet][key] = {'matrix': matrix.tolist(), 'x_axis_m_per_px': nrm(matrix[0]),
                     'y_axis_m_per_px': nrm(matrix[1]), 'signed_determinant': float(np.linalg.det(matrix[:2])),
                     'plan_x_azimuth_deg_east_of_north': degrees(atan2(*matrix[0])),
                     'in_fit_residual_m': summary(inside), 'held_out_corner_error_m_by_building': errors,
                     'held_out_summary_m': summary([d for a in errors.values() for d in a])}
    return matrix_dict, receipts


def main():
    a = load(HERE / 'optical_controls.json')
    inputs = load(SEALED / 'horizontal_audit.json')['sheets']
    xy = load(SEALED / 'georeferenced_picks.json')
    blind = load(FIELD / 'blind' / 'targets.json')['targets']
    calibrations, checks = audit_models(a, inputs)
    observed = a['apertures_visible_in_two_images']
    shift = {name: (display_to_en(pair['clarity']) - display_to_en(pair['world_imagery'])).tolist()
             for name, pair in observed.items()}
    optical_offset = np.median(list(shift.values()), axis=0)
    corrected = {name: nrm(d-optical_offset) for name, d in shift.items()}
    legacy = {}
    legacy_scale = np.array([96499.0,110852.0])
    for sheet, record in inputs.items():
        legacy[sheet] = np.array(record['matrix']) / legacy_scale * SCALE
    plan_versions = {}
    for name, pp in a['duplicate_plan_picks'].items():
        f, g = predict(legacy['5'], pp['5']), predict(legacy['6'], pp['6'])
        fa = predict(calibrations['5']['world_west_plus_east_terminus_affine']['full'], pp['5'])
        ga = predict(calibrations['6']['world_west_plus_east_terminus_affine']['full'], pp['6'])
        plan_versions[name] = {'plan5_to_plan6_en_m': (g-f).tolist(), 'seam_error_m': nrm(g-f),
                               'optical_refit_seam_delta_en_m': (ga-fa).tolist(),
                               'optical_refit_seam_error_m': nrm(ga-fa)}
    pair_figures = {}
    for label, pair in a['detail_figure_pairs'].items():
        first, second = pair['names']
        image_delta = np.array(pair['b_xy']) - np.array(pair['a_xy'])
        rel = image_delta[::-1] * pair['scale_m'] / pair['scale_span_px']
        archival_delta = local(xy[second]['wgs84_lonlat']) - local(xy[first]['wgs84_lonlat'])
        rec = {'figure_e_n_m': rel.tolist(), 'figure_distance_m': nrm(rel),
               'registered_e_n_m': archival_delta.tolist(), 'registered_distance_m': nrm(archival_delta),
               'figure_vs_registered_delta_m': nrm(rel-archival_delta)}
        if first == 'S126':
            rec['same_sheet_en_m'] = {sheet: (
                predict(legacy[sheet], a['duplicate_plan_picks'][second][sheet])
                - predict(legacy[sheet], a['duplicate_plan_picks'][first][sheet])).tolist() for sheet in ('5', '6')}
        pair_figures[label] = rec
    controls = {}
    for name, item in observed.items():
        if 'plan' in item:
            sheet, *pixel = item['plan']
            predicted = {family: predict(models['full'], pixel)
                         for family, models in calibrations[str(sheet)].items()}
            e = display_to_en(item['world_imagery'])
            controls[name] = {'plan': item['plan'], 'legacy_to_optical_m': nrm(e-predict(legacy[str(sheet)],pixel)),
                              'world_image_refit_to_held_out_aperture_m': {family:nrm(v-e) for family,v in predicted.items()}}
    targets = []
    for b in blind:
        frozen = local([b['lon'], b['lat']])
        best = min(xy, key=lambda name: nrm(frozen-local(xy[name]['wgs84_lonlat'])))
        source = xy[best]
        m = nrm(frozen-local(source['wgs84_lonlat']))
        if m > 0.015:
            raise ValueError(f'Coordinate-only join failed for {b["id"]}.')
        s = str(source['sheet'])
        pixel = source['pixel']
        pp = {family: {k: predict(f, pixel) for k,f in group.items()}
              for family,group in calibrations[s].items()}
        delta = {family: (variants['full']-frozen).tolist() for family,variants in pp.items()}
        optical = observed.get(best)
        observed_en = {layer: display_to_en(optical[layer]) for layer in ('world_imagery','clarity')} if optical else {}
        observations = {k:nrm(p-frozen) for k,p in observed_en.items()}
        alternative = [nrm(v['full']-frozen) for v in pp.values()]
        chosen = pp['world_west_plus_east_terminus_affine']['full']
        nearest = min((nrm(local([q['lon'],q['lat']])-frozen),q['id']) for q in blind if q != b)
        statuses = ['plan identified'] if not optical else ['optical mouth candidate']
        if best in ('S39', 'S40', 'S106', 'S110', 'S50', 'S176'):
            statuses.append('detail figure preserves order, close neighbour')
        if best == 'S126':
            statuses.append('mixed sheet near another blind target')
        if best == 'Mastaba IV S68':
            statuses.append('optical label uncertain, relative east offset disagrees')
        record = {
            'id': b['id'], 'name': best, 'sheet': int(s), 'join_error_m': m,
            'blind_lon_lat': [b['lon'],b['lat']], 'position_input_error_m': b['horizontal_uncertainty_m'],
            'nearest_other_target_m': nearest[0], 'nearest_other_target_id': nearest[1],
            'world_wall_refit_lon_lat': lonlat(chosen),
            'world_wall_refit_offset_en_m': (chosen-frozen).tolist(),
            'world_wall_refit_offset_m': nrm(chosen-frozen),
            'max_all_full_variant_offset_m': max(alternative),
            'max_world_wall_refit_leave_one_building_out_offset_m': max(nrm(p-frozen) for p in pp['world_west_plus_east_terminus_affine'].values()),
            'max_same_cfa_affine_leave_one_building_out_offset_m': max(nrm(p-frozen) for p in pp['cfa_polygons_affine'].values()),
            'full_variant_shift_en_m': delta,
            'optical_marker_offset_en_m': {k:(p-frozen).tolist() for k,p in observed_en.items()},
            'optical_marker_distance_m': observations,
            'position_evidence': '; '.join(statuses),
        }
        targets.append(record)
    if len({r['name'] for r in targets}) != len(blind):
        raise ValueError('The join was not one-to-one')
    out = {'reference_wgs84_lon_lat': ORIGIN.tolist(), 'm_per_degree_e_n': SCALE.tolist(),
           'printed_m_per_pixel_by_sheet': {k:50/(p[1]-p[0]) for k,p in a['printed_0_to_50m_scale_x_px'].items()},
           'fits': checks, 'image_to_image_translation_clarity_minus_world_en_m': optical_offset.tolist(),
           'image_to_image_marker_shifts_en_m': shift, 'image_to_image_residual_m_after_median_shift': summary(list(corrected.values())),
           'never_fit_optical_aperture_controls': controls, 'duplicate_sheet_position_offsets': plan_versions,
           'detail_figure_pair_vectors': pair_figures,
           's68_west_to_east_fraction': {k: (b-a)/(c-a) for k,(a,b,c) in a['s68_east_fraction_inputs'].items()},
           'targets': targets}
    (HERE / 'geometry_audit.json').write_text(json.dumps(out, indent=2) + '\n')
    fields = ('id','name','sheet','blind_lon_lat','position_input_error_m','world_wall_refit_lon_lat','world_wall_refit_offset_en_m',
              'world_wall_refit_offset_m','max_all_full_variant_offset_m','max_world_wall_refit_leave_one_building_out_offset_m',
              'max_same_cfa_affine_leave_one_building_out_offset_m','optical_marker_distance_m','nearest_other_target_m',
              'position_evidence')
    with (HERE / 'target_positions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(targets)


if __name__ == '__main__':
    main()
