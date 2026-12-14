#!/usr/bin/env python3
"""Reconstruct one video scene in units of its drawn pyramid footprint side."""

import hashlib, argparse
import json
import os
from pathlib import Path
import subprocess

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


VIDEO = None
FPS = 24
SHAPE = (720, 1280, 3)
CENTER = np.asarray([639.5, 359.5])
SQUARE = np.asarray([[-.5, -.5, 0], [.5, -.5, 0], [.5, .5, 0], [-.5, .5, 0]])
PYRAMID_MARKS = {
    240: [[413.5, 297.5], [434.5, 303], [557.5, 304.5], [547, 299], [490, 212]],
    252: [[381, 294], [421, 302], [552, 300], [527, 293], [471, 200]],
    264: [[344.5, 289.5], [410, 298.7], [542, 297], [490, 286], [448, 188]],
    276: [[320, 285], [409, 296], [541, 292], [464, 278], [435, 177]],
    288: [[324, 282], [435, 295], [565.5, 287.5], [461, 273.5], [448, 165]],
}
VERTEX_TRACKS = {
    'blue_right_cap_top': {240: [930.0, 337.0], 252: [950.0, 334.3], 264: [961.4, 329.7],
                           276: [972.0, 322.8], 288: [1003.2, 312.0]},
    'blue_right_cap_bottom': {240: [930.0, 355.4], 252: [950.0, 354.2], 264: [961.6, 352.4],
                              276: [972.1, 347.4], 288: [1003.1, 333.2]},
    'red_main_left_cap_top': {240: [324.0, 399.7], 252: [289.4, 403.0], 264: [252.7, 406.7],
                              276: [231.1, 409.5], 288: [241.4, 413.4]},
    'red_main_left_cap_bottom': {240: [324.0, 417.8], 252: [289.4, 421.7], 264: [252.7, 426.9],
                                 276: [231.1, 429.9], 288: [241.4, 435.0]},
}


def frames(numbers):
    numbers = sorted(set(numbers))
    picks = '+'.join(f'eq(n,{n})' for n in numbers)
    image_bytes = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(VIDEO),
                                           '-vf', f"select='{picks}'", '-filter_threads', '1',
                                           '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    return dict(zip(numbers, np.frombuffer(image_bytes, np.uint8).reshape((-1, *SHAPE)), strict=True))


def pick_line(image, a, b, radius=3.3):
    tangent = b - a
    length = np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]]) / length
    stations = np.linspace(.12, .88, max(10, round(length / 3)))
    samples = a + stations[:, None] * tangent
    offsets = np.linspace(-radius, radius, 29)
    xy = samples[:, None, :] + offsets[None, :, None] * normal
    values = np.stack([map_coordinates(image[:, :, c].astype(float), xy[:, :, ::-1].transpose(2, 0, 1), order=1)
                       for c in range(3)], axis=-1)
    derivatives = np.linalg.norm(values[:, 2:] - values[:, :-2], axis=2)
    choices = np.argmax(derivatives, axis=1)
    strongest = derivatives[np.arange(len(stations)), choices]
    dist = offsets[choices + 1]
    valid = strongest >= np.percentile(strongest, 25)
    fit = np.polyfit(stations[valid], dist[valid], 1)
    k = np.abs(dist - np.polyval(fit, stations)) < 1.3
    if (k & valid).sum() >= 6:
        fit = np.polyfit(stations[k & valid], dist[k & valid], 1)
    a2, b2 = a + normal * fit[1], b + normal * np.sum(fit)
    line = np.cross([*a2, 1.], [*b2, 1.])
    return line / np.linalg.norm(line[:2]), float(np.median(strongest))


def refine_pyramid(image, initial):
    old = np.asarray(initial, dtype=float)
    fits = {pair: pick_line(image, old[pair[0]], old[pair[1]]) for pair in
            [(4, 0), (4, 1), (4, 2), (4, 3), (0, 1), (2, 3), (1, 2), (3, 0)]}
    controls = [[(4, 0), (0, 1)], [(4, 1), (0, 1), (1, 2)],
                [(4, 2), (2, 3), (1, 2)], [(4, 3), (2, 3)], [(4, 0), (4, 2), (4, 3)]]
    updated = []
    for start, paths in zip(old, controls, strict=True):
        attached = [(line, contrast) for line, contrast in (fits[k] for k in paths) if contrast >= 2.0]
        matrix = np.asarray([l[:2] * np.sqrt(c) for l, c in attached] + [[1.5, 0], [0, 1.5]])
        target = np.asarray([-l[2] * np.sqrt(c) for l, c in attached] + list(start * 1.5))
        u = np.linalg.lstsq(matrix, target, rcond=None)[0]
        updated.append(start + np.clip(u - start, -4.0, 4.0))
    return np.asarray(updated), {str(pair): [line.tolist(), contrast] for pair, (line, contrast) in fits.items()}


def solve_homography(world, pixels):
    x, y = world[:, :2].T
    u, v = pixels.T
    z = np.zeros(len(x))
    a = np.ones(len(x))
    rows = np.r_[np.c_[x, y, a, z, z, z, -u*x, -u*y, -u],
                 np.c_[z, z, z, x, y, a, -v*x, -v*y, -v]]
    _, _, plane = np.linalg.svd(rows, full_matrices=True)
    return plane[-1].reshape(3, 3)


def projective_camera_guess(pixels, focal, center):
    home = solve_homography(SQUARE, np.asarray(pixels[:4]))
    inv = np.array([[1/focal, 0, -center[0]/focal], [0, 1/focal, -center[1]/focal], [0, 0, 1.]])
    shift = inv @ home
    shift /= np.sqrt(np.linalg.norm(shift[:, 0]) * np.linalg.norm(shift[:, 1]))
    if shift[-1, -1] < 0:
        shift *= -1
    r12 = shift[:, :2]
    raw_r = np.column_stack((r12, np.cross(r12[:, 0], r12[:, 1])))
    u, _, vh = np.linalg.svd(raw_r)
    return np.r_[Rotation.from_matrix(u @ vh).as_rotvec(), shift[:, 2]]


def project(points, pose, focal, center):
    camera_points = Rotation.from_rotvec(pose[:3]).apply(points) + pose[3:]
    return center + focal * (camera_points[:, :2] / camera_points[:, 2, None])


def fit_pyramids(marks, focal, fixed=False, center=CENTER, mode='centered', initial_poses=None):
    numbers = list(marks)
    if initial_poses is None:
        cams = [projective_camera_guess(marks[n], focal, center) for n in numbers]
    else:
        cams = [initial_poses[n] for n in numbers]
    start_apex = {'centered': [-.65], 'free': [0., 0., -.65], 'square_only': []}[mode]
    offset = 1 + len(start_apex)
    guess = np.r_[np.log(focal), start_apex, np.concatenate(cams)]

    def residual(p):
        f = focal if fixed else np.exp(p[0])
        if mode == 'square_only':
            corners = SQUARE
        else:
            apex = [0, 0, p[1]] if mode == 'centered' else p[1:offset]
            corners = np.r_[SQUARE, [apex]]
        result = [project(corners, pose, f, center) - marks[n][:len(corners)]
                  for n, pose in zip(numbers, p[offset:].reshape((-1, 6)), strict=True)]
        return np.asarray(result).ravel()

    answer = least_squares(residual, guess, max_nfev=150, x_scale='jac', ftol=1e-10, xtol=1e-10)
    result = answer.fun.reshape((len(numbers), -1, 2))
    poses = {n: list(p) for n, p in zip(numbers, answer.x[offset:].reshape((-1, 6)), strict=True)}
    f = float(focal if fixed else np.exp(answer.x[0]))
    if mode == 'square_only':
        reconstructed = fit_vertex({n:x[4] for n,x in marks.items()}, poses, f, center)
        apex = reconstructed['world_xyz_down_in_S']
        apex_check = reconstructed['reprojection_rms_px']
    else:
        apex = [0,0,float(answer.x[1])] if mode == 'centered' else answer.x[1:offset].tolist()
        apex_check = float(np.sqrt(np.mean(result[:,-1]**2)))
    return poses, {
        'focal_px': f,
        'modelled_pyramid_apex_xyz_down_in_S': apex,
        'apex_reprojection_rms_px': apex_check,
        'overall_rms_px': float(np.sqrt(np.mean(result**2))),
        'residual_by_frame_xy_px': dict(zip(numbers, result.round(4).tolist(), strict=True)),
    }


def fit_vertex(points, poses, focal, center=CENTER):
    normals, right = [], []
    r = Rotation.from_rotvec(np.asarray(list(poses.values()))[:, :3]).as_matrix()
    r = dict(zip(poses, r, strict=True))
    for n, uv in points.items():
        xy = (np.asarray(uv) - center) / focal
        horizontal = np.array([[1., 0., -xy[0]], [0., 1., -xy[1]]])
        normals.extend(horizontal @ r[n])
        right.extend(-horizontal @ np.asarray(poses[n][3:]))
    seed = np.linalg.lstsq(normals, right, rcond=None)[0]

    def residual(p):
        return np.concatenate([project(p[None], poses[n], focal, center)[0] - uv for n, uv in points.items()])

    fit = least_squares(residual, seed, x_scale='jac')
    return {'world_xyz_down_in_S': fit.x.tolist(), 'reprojection_rms_px': float(np.sqrt(np.mean(fit.fun**2))),
            'per_frame_residual_xy_px': dict(zip(points, fit.fun.reshape((-1, 2)).round(4).tolist(), strict=True))}


def red_line_samples(pic):
    # The right rail is continuously visible beyond x=1020. Its long near
    # wall is bounded by a bright rim above and its darker underside below.
    out = {'red_right_rail_top': {}, 'red_right_rail_bottom': {}}
    columns = np.arange(1020, 1241, 5)
    for n, rgba in pic.items():
        red = rgba[390:575, columns].astype(float)
        strength = red[:, :, 0] - np.maximum(red[:, :, 1], red[:, :, 2])
        for name, is_top in (('red_right_rail_top', True), ('red_right_rail_bottom', False)):
            y = []
            for c in strength.T:
                idx = np.flatnonzero(c >= 27.)
                assert len(idx) >= 7 and idx[0] > 0 and idx[-1] < len(c) - 1
                l, h = (idx[0] - 1, idx[0]) if is_top else (idx[-1], idx[-1] + 1)
                boundary = l + (27. - c[l]) / (c[h] - c[l]); y.append(boundary + 390)
            out[name][n] = np.column_stack([columns, y])
    return out


def fit_horizontal(samples, poses, focal, center=CENTER):
    intrinsics = np.array([[focal, 0., center[0]], [0., focal, center[1]], [0., 0., 1.]])
    frame_pl, frame_t, ray, centers = [], [], {}, {}
    for n, pixels in samples.items():
        rr = Rotation.from_rotvec(poses[n][:3]).as_matrix()
        t = np.asarray(poses[n][3:])
        slope, offset = np.polyfit(pixels[:, 0], pixels[:, 1], 1)
        line = np.array([slope, -1, offset])
        line /= np.linalg.norm(line[:2])
        frame_pl.append(line @ intrinsics @ rr)
        frame_t.append(line @ intrinsics @ t)
        image_rays = np.c_[(pixels-center)/focal, np.ones(len(pixels))]
        ray[n] = image_rays @ rr
        centers[n] = -rr.T @ t
    frame_pl = np.asarray(frame_pl)
    _, _, u = np.linalg.svd(frame_pl[:, :2])
    theta = np.arctan2(u[0, 1], u[0, 0])
    normal = np.array([np.cos(theta), np.sin(theta), 0.])
    end = np.linalg.lstsq(np.c_[frame_pl @ normal, frame_pl[:, 2]], -np.asarray(frame_t), rcond=None)[0]

    def residual(p):
        theta, radius, z = p
        normal = np.array([np.cos(theta), np.sin(theta)])
        values = []
        for n, uv in samples.items():
            rr = ray[n]
            c = centers[n]
            scale = (z - c[2]) / rr[:, 2]
            pxy = c[:2] + scale[:, None] * rr[:, :2]
            metric_offset = pxy @ normal - radius
            adjusted = pxy - metric_offset[:, None] * normal
            adjusted_img = project(np.c_[adjusted, np.full(len(uv), z)], poses[n], focal, center)
            values.extend((adjusted_img - uv).ravel())
        return np.asarray(values)

    fit = least_squares(residual, np.r_[theta, end], x_scale='jac', max_nfev=120)
    theta, radius, z = fit.x
    return {'z_down_in_S': float(z), 'line_normal_rho': [float(np.cos(theta)), float(np.sin(theta)), float(radius)],
            'rms_px': float(np.sqrt(np.mean(fit.fun**2))),
            'line_fit_samples_per_frame': {n: len(a) for n, a in samples.items()}}


def camera_center_and_rays(uv, pose, f, center):
    camera = Rotation.from_rotvec(pose[:3]).as_matrix()
    ray = np.c_[(uv - center) / f, np.ones(len(uv))] @ camera
    return -camera.T @ pose[3:], ray


def crossview_texture(pic, poses, focal, center=CENTER):
    # Edge patches are a check on the hand-tracked corners. Search each ray over
    # the same interval without a prior on either tier, and keep a held-out view.
    reference = 288
    training = (240, 252, 276)
    testing = 264
    sweep = np.linspace(0., 1.25, 126)
    offsets = np.array([(dx, dy) for dx in range(-4, 5, 2) for dy in range(-4, 5, 2)], dtype=float)
    groups = {}
    for color, channel, yy, xx in [('blue', 2, (319, 367), (62, 1025)), ('red', 0, (412, 490), (224, 1040))]:
        planes = {}
        for n, image in pic.items():
            rgb = image.astype(np.float32)
            raw = rgb[:, :, channel] - .5 * sum(rgb[:, :, i] for i in range(3) if i != channel)
            smooth = gaussian_filter(raw, .8)
            planes[n] = smooth - gaussian_filter(raw, 4.)
        five = planes[reference]
        dy, dx = np.gradient(five)
        aa = gaussian_filter(dx*dx, 2.)
        bb = gaussian_filter(dx*dy, 2.)
        cc = gaussian_filter(dy*dy, 2.)
        eigen = (aa + cc - np.sqrt((aa-cc)**2 + 4*bb**2)) / 2
        yy1, xx1 = np.indices(eigen.shape)
        region = (yy1 >= yy[0]) & (yy1 <= yy[1]) & (xx1 >= xx[0]) & (xx1 <= xx[1])
        picked = np.argwhere(region & (eigen == maximum_filter(eigen, size=13)))
        winners = picked[np.argsort(eigen[*picked.T])[-55:]][:, ::-1]

        def patches(image, points):
            samples = map_coordinates(image, np.moveaxis((points[..., None, :] + offsets)[..., ::-1], -1, 0), order=1)
            samples = samples - samples.mean(axis=-1, keepdims=True)
            norm = np.sqrt((samples*samples).sum(axis=-1, keepdims=True))
            return samples / np.maximum(norm, .01)

        truth = patches(planes[reference], winners)
        camera, rays = camera_center_and_rays(winners, poses[reference], focal, center)
        depth = (sweep[None, :] - camera[2]) / rays[:, 2, None]
        world = camera + depth[..., None] * rays[:, None, :]
        similarity = {}
        for n in (*training, testing):
            uv = project(world.reshape(-1, 3), poses[n], focal, center).reshape((*world.shape[:2], 2))
            trial = patches(planes[n], uv)
            similarity[n] = np.sum(truth[:, None] * trial, axis=-1)
        train_score = np.median([similarity[n] for n in training], axis=0)
        best_idx = np.argmax(train_score, axis=1)
        checks = []
        for i, calculated in enumerate(best_idx):
            index = int(calculated)
            train = float(train_score[i, index]); test = float(similarity[testing][i, index])
            runner = np.max(train_score[i, (np.abs(np.arange(len(sweep)) - index) >= 9)])
            if 0 < index < len(sweep)-1 and train >= .63 and test >= .40 and train-runner >= .08:
                checks.append({'reference_xy': winners[i].tolist(), 'z_down_in_S': float(sweep[index]),
                               'training_median_ncc': round(train, 4), 'test_ncc': round(test, 4),
                               'margin_from_next_depth_band': round(float(train-runner), 4)})
        groups[color] = {'candidates': len(winners), 'retained': len(checks), 'patches': checks}
    return {'reference_frame': reference, 'training_frames': training, 'held_out_frame': testing, 'sweep_ends_S': [0,1.25],
            'step_S': .01, 'colors': groups, 'limit': 'Recovered edge patches can fall on a top, wall or bottom. A histogram is not a direct measure of one level elevation.'}


def distance_measurements(vertices):
    b0, b1, r0, r1 = [vertices[name]['world_xyz_down_in_S'][2] for name in VERTEX_TRACKS]
    return {'blue_top': b0, 'blue_bottom': b1, 'red_top': r0, 'red_bottom': r1,
            'top_to_top': r0-b0, 'bottom_to_bottom': r1-b1,
            'center_to_center': (r0 + r1 - b0 - b1) / 2,
            'space_between_blue_bottom_and_red_top': r0-b1}


def perturbation_receipts(marks, observed_fit):
    # These are numerical sensitivity intervals, not confidence intervals over
    # changes of scene geometry or choices of which model surfaces are floors.
    rng = np.random.default_rng(12520)
    mode_results = []
    rejected = []
    for i in range(100):
        varied = {n: arr + rng.normal(0, .85, arr.shape) for n, arr in marks.items()}
        chosen = dict(VERTEX_TRACKS)
        if i % 6 < len(varied):
            omit = list(varied)[i % 6]
            varied.pop(omit)
            chosen = {key: {n: xy for n, xy in v.items() if n != omit} for key, v in VERTEX_TRACKS.items()}
        center = CENTER + rng.normal([0,0],[12,8])
        f0 = observed_fit['focal_px']
        poses, fit = fit_pyramids(varied, f0 + rng.normal(0,140), fixed=True, center=center,
                                   initial_poses=observed_fit['poses'])
        v = {name: fit_vertex({n: np.asarray(uv) + rng.normal(0, 1.5, 2) for n, uv in points.items()},
                              poses, fit['focal_px'], center) for name, points in chosen.items()}
        scored = distance_measurements(v)
        if fit['apex_reprojection_rms_px'] > 3.0 or fit['modelled_pyramid_apex_xyz_down_in_S'][2] > 0 or max(t['reprojection_rms_px'] for t in v.values()) > 7.:
            rejected.append({'run': i, 'apex_rms_px':fit['apex_reprojection_rms_px'],
                             'worst_vertex_rms_px':max(t['reprojection_rms_px'] for t in v.values()), 'distances':scored})
        else:
            mode_results.append(scored)
    return {'runs':len(mode_results)+len(rejected), 'accepted':len(mode_results), 'rejected':rejected,
            'pyramid_corner_jitter_sigma_px':.85, 'color_mark_jitter_sigma_px':1.5,
            'focal_jitter_sigma_px':140, 'principal_point_xy_sigma_px':[12,8], 'frames_omitted':'At most one per run.',
            'rejection_rule':'Reject apex RMS above 3 px, inverted apex, or any vertex RMS above 7 px.',
            'p05_p50_p95': {k: np.quantile([t[k] for t in mode_results],[.05,.5,.95]).round(4).tolist() for k in mode_results[0]}}


def earlier_order_only(images):
    results = {}
    for n, rgb in images.items():
        y_offset = 300
        patch = rgb[y_offset:470, 380:570].astype(float)
        r, g, b = np.moveaxis(patch, -1, 0)
        mask = {'blue': (b-r > 36) & (b-g > 12), 'red': (r-g > 35) & (r-b > 37)}
        rows = {}
        for color, selected in mask.items():
            y, _x = np.where(selected)
            rows[color] = {'colored_pixels':len(y), 'pixel_row_p10_p50_p90': np.quantile(y+y_offset,[.1,.5,.9]).round(2).tolist() if len(y) else []}
        results[n] = {'seconds':n/FPS, **rows}
    return {'frame_sample': results, 'columns_xy': [380,570],
            'limit': 'Blue and red color ordering in an earlier screen crop only. Plan offset, foreshortening and slab geometry prevent absolute side normalization by these row counts.'}



def cross_validation(marks):
    # do not let any colored vertex change a camera pose.
    poses,cal=fit_pyramids(marks,1100)
    f=cal['focal_px']
    splits={'odd':[240,264,288],'even':[252,276]}
    splits.update({str(n):[n] for n in marks})
    out={}
    for key,leave in splits.items():
        fit={k:fit_vertex({n:w for n,w in series.items() if n not in leave},poses,f) for k,series in VERTEX_TRACKS.items()}
        res=[]
        errors={}
        for k,v in fit.items():
            p=np.asarray(v['world_xyz_down_in_S'])[None,:]
            errors[k]={}
            for n in leave:
                e=project(p,poses[n],f,CENTER)[0]-VERTEX_TRACKS[k][n]
                errors[k][n]=np.round(e,4).tolist()
                res.append(np.linalg.norm(e))
        out[key]=dict(err=errors,rms_xy=float(np.sqrt(np.mean(np.square(res)))),max_px=float(np.max(res)),depths=distance_measurements(fit))
    res=np.array([v['rms_xy'] for k,v in out.items() if k.isdigit()])
    return dict(splits=out,loo_rms=float(np.sqrt(np.mean(res**2))),
                convention='Hold out four colored vertices in one view or a disjoint set. Calibrate the camera with all pyramid marks. Use Euclidean pixels. Other rms_px values in the original camera and vertex records are per component.')

def main():
    pic = frames(PYRAMID_MARKS)
    refined, lines = {}, {}
    for n, rough in PYRAMID_MARKS.items():
        refined[n], lines[n] = refine_pyramid(pic[n], rough)
    modes = {}
    red = red_line_samples(pic)
    for name, picks in (('manual', PYRAMID_MARKS), ('edge_refined', refined)):
        for f in (850, 1100, 1350, 1600):
            fixed = f != 1100
            pose, fit = fit_pyramids(picks, f, fixed=fixed)
            focal = fit['focal_px']
            layers = {name: fit_vertex(track, pose, focal) for name, track in VERTEX_TRACKS.items()}
            rails = {name: fit_horizontal(track, pose, focal) for name, track in red.items()}
            modes[f'{name}_{f}' if fixed else f'{name}_fitted'] = {**fit, 'poses': pose, 'vertices': layers, 'rails': rails,
                                                               'distances_S': distance_measurements(layers)}
    preferred = modes['edge_refined_fitted']
    for mode, initialization in (('free',None),('square_only',None),('square_only',preferred['poses'])):
        pose, fit = fit_pyramids(refined, preferred['focal_px'], mode=mode, fixed=(mode=='square_only'),
                                  initial_poses=initialization)
        focal = fit['focal_px']
        layers = {name: fit_vertex(track, pose, focal) for name, track in VERTEX_TRACKS.items()}
        label = mode if initialization is None else 'square_only_seeded_from_apex_solution'
        modes[label] = {**fit, 'poses': pose, 'vertices': layers, 'distances_S': distance_measurements(layers)}
    texture = crossview_texture(pic, preferred['poses'], preferred['focal_px'])
    sensitivity = perturbation_receipts(refined, preferred)
    splits = {}
    for group in ((240, 264, 288), (252, 276), (240, 288), (252, 288)):
        vertices = {name:fit_vertex({n:q[n] for n in group}, preferred['poses'], preferred['focal_px'])
                    for name,q in VERTEX_TRACKS.items()}
        splits[str(group)] = {'distances_S':distance_measurements(vertices),
                              'per_marker_rms_px':{k:v['reprojection_rms_px'] for k,v in vertices.items()}}
    web_free_source = {
        'url': 'https://www.youtube.com/watch?v=_9_Bqbri8kI',
        'input_sha256': hashlib.sha256(VIDEO.read_bytes()).hexdigest(),
        'frame_width_height_px': [SHAPE[1],SHAPE[0]], 'fps':FPS, 'index_origin': 'First decoded frame is index zero.',
        'measurement_frames_and_seconds': {n:n/FPS for n in PYRAMID_MARKS},
        'witness': 'On-screen animation credit names Michael Donnellan and shows copyright 2015.'
    }
    conventions = {
        'S': 'One side of the drawn pyramid base square. The pyramid base centre is (0,0,0). +z is down in the result.',
        'mode_choice': 'Edge-refined pyramid calibration is primary. It is defined before the coloured features are fitted and also recovers the independent red rail edges in all five views.',
        'top_and_bottom': 'Top and bottom mean vertices or straight edges of identified visible components in the colored groups. Broad animation groups can have thickness and need not be single planes.',
        'projection_assumption': 'One perspective camera with square pixels, a shared focal length and centred principal point. The camera pose changes between frames. The primary reconstruction uses the drawn square corners and its apex, fitted with no numeric height prior.',
        'planar_ambiguity': 'A cold square-only fit can select the wrong branch because the base appears in a thin projection. Its 49 pixel apex check fails. Starting the square-only fit at the full fit validates the apex independently of including it in the residuals. Allowing the apex to slide also leaves the depth ratios close.',
        'excluded_references': 'The grey sheet and turquoise channel are never used as z=0. No known pyramid height, field geometry, published distance or radar data are used.',
        'application': 'These are measurements of the rendered geometry. They do not establish a real-world scale or an underground object.'
    }
    return {'source': web_free_source, 'interpretation': conventions, 'pyramid_initial_px': PYRAMID_MARKS,
            'pyramid_refined_px': {n:r.round(3).tolist() for n,r in refined.items()}, 'edge_lines': lines,
            'vertex_tracks_px': VERTEX_TRACKS, 'camera_fits':modes, 'crossview_texture':texture,
            'validation':cross_validation(refined), 'preferred_distances_S':preferred['distances_S'], 'perturbation_check_S':sensitivity,
            'separated_frame_subsets':splits,
            'earlier_screen_order_check':earlier_order_only(frames([144,156,168,180,192,198,204,210,216,228]))}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--movie',type=Path)
    g.add_argument('--read',type=Path,help='Check the geometry using rounded points in the published result')
    args=p.parse_args()
    if args.movie:
        VIDEO=args.movie
        assert hashlib.sha256(VIDEO.read_bytes()).hexdigest()=='f3d466cea088a7834c760776d6c23a2f61d771561573886791ee86e243538ec6'
        q=main()
    else:
        old=json.loads(args.read.read_text())
        assert old['source']['input_sha256']=='f3d466cea088a7834c760776d6c23a2f61d771561573886791ee86e243538ec6'
        refined={int(k):np.asarray(w,float) for k,w in old['pyramid_refined_px'].items()}
        poses,fit=fit_pyramids(refined,1100)
        vertices={k:fit_vertex(v,poses,fit['focal_px']) for k,v in VERTEX_TRACKS.items()}
        checks=distance_measurements(vertices)
        assert all(abs(v-old['preferred_distances_S'][k])<.0002 for k,v in checks.items())
        q=dict(validation=cross_validation(refined),preferred_distances_S=checks)
    print(json.dumps(q, indent=2,allow_nan=False))

