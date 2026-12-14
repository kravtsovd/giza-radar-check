"""Fit cameras to the wireframe and reconstruct selected Zed image landmarks."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BASE = 215.0
HALF = BASE / 2
PRINCIPAL = np.array([460., 451.])
CORNERS = np.array([[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF]])
HERE = Path(__file__).resolve().parent


def wireframe(rise):
    return np.vstack((np.c_[CORNERS, np.zeros(4)], [0, 0, rise]))


def project(points, params, principal=PRINCIPAL):
    rotation = Rotation.from_rotvec(params[:3])
    relative = rotation.apply(points) + params[3:6]
    return np.exp(params[6]) * relative[..., :2] / relative[..., 2:] + principal


def initial_pose(pixels, focal, principal):
    target = (pixels[:4] - principal) / focal
    equations = []
    rhs = []
    for (x, y), (u, v) in zip(CORNERS, target):
        equations.extend(([x, y, 1, 0, 0, 0, -u*x, -u*y],
                          [0, 0, 0, x, y, 1, -v*x, -v*y]))
        rhs.extend((u, v))
    h = np.r_[np.linalg.solve(equations, rhs), 1].reshape(3, 3)
    a, b, c = h.T
    scale = (np.linalg.norm(a) + np.linalg.norm(b)) / 2
    r = np.c_[a / scale, b / scale, np.cross(a, b) / scale**2]
    u, _, vt = np.linalg.svd(r)
    return np.r_[Rotation.from_matrix(u @ vt).as_rotvec(), c / scale, np.log(focal)]


def fit_pose(pixels, rise, principal=PRINCIPAL, focal=None, occluded=()):
    world = wireframe(rise)
    seed = initial_pose(pixels, focal or 650, principal)
    seen = np.array([i for i in range(5) if i not in occluded])
    if focal is not None:
        fitted = least_squares(
            lambda q: (project(world[seen], np.r_[q, np.log(focal)], principal) - pixels[seen]).ravel(),
            seed[:6], max_nfev=80,
        )
        return np.r_[fitted.x, np.log(focal)]
    fitted = least_squares(
        lambda q: (project(world[seen], q, principal) - pixels[seen]).ravel(),
        seed,
        bounds=([-np.inf]*6 + [np.log(250)], [np.inf]*6 + [np.log(2200)]),
        max_nfev=80,
    )
    return fitted.x


def ray_at_height(pixel, pose, height, principal=PRINCIPAL):
    rotation = Rotation.from_rotvec(pose[:3]).inv()
    camera = rotation.apply(-pose[3:6])
    direction = rotation.apply(np.r_[(np.asarray(pixel) - principal) / np.exp(pose[6]), 1])
    return camera + ((height - camera[2]) / direction[2]) * direction


def camera_center(pose):
    return Rotation.from_rotvec(pose[:3]).inv().apply(-pose[3:6])


def reconstruct(observations, poses, principal=PRINCIPAL):
    def residual(point):
        return np.concatenate([project(point, poses[stamp], principal) - xy
                               for stamp, xy in observations.items()])

    initial = np.mean([ray_at_height(xy, poses[stamp], 30, principal)
                       for stamp, xy in observations.items()], axis=0)
    result = least_squares(residual, initial, loss="soft_l1", f_scale=3, max_nfev=60)
    return result.x, np.linalg.norm(residual(result.x).reshape(-1, 2), axis=1)


def collect(views, key, index):
    return {stamp: np.array(view[key][index]) for stamp, view in views.items()
            if key in view and view[key][index] is not None}


def fit_zed(index, views, poses, principal, eave_drop=3.0):
    roof, roof_error = reconstruct(collect(views, "roofs", index), poses, principal)
    feet = collect(views, "bases", index)

    def floor_residual(height):
        point = [*roof[:2], height[0]]
        return np.concatenate([project(point, poses[stamp], principal) - xy
                               for stamp, xy in feet.items()])

    bottom = least_squares(floor_residual, [6.0], loss="soft_l1", f_scale=3).x[0]
    sides = [(axis, stamp, span) for axis, key in enumerate(("x_spans", "y_spans"))
             for stamp, span in collect(views, key, index).items()]

    def width_residual(dimensions):
        a, b = dimensions / 2
        eave = np.array([[-a, -b, -eave_drop], [a, -b, -eave_drop],
                         [a, b, -eave_drop], [-a, b, -eave_drop]]) + roof
        residuals = []
        for axis, stamp, span in sides:
            projected = project(eave, poses[stamp], principal)[:, axis]
            residuals.append(np.ptp(projected) - np.ptp(span))
        return residuals

    plan = least_squares(width_residual, [18, 18], bounds=(3, 50), loss="soft_l1", f_scale=3)
    return np.r_[roof, bottom, roof[2] - bottom, plan.x], {
        "roof_px": roof_error,
        "base_px": np.linalg.norm(floor_residual([bottom]).reshape(-1, 2), axis=1),
        "span_px": plan.fun,
    }


def solve(views, rise, principal=PRINCIPAL, focal=None, eave_drop=3.0):
    poses = {}
    errors = {}
    for stamp, view in views.items():
        pixels = np.array([*view["corners"], view["apex"]])
        occluded = view.get("occluded_corners", [])
        pose = fit_pose(pixels, rise, principal, focal, occluded)
        poses[stamp] = pose
        error = np.linalg.norm(project(wireframe(rise), pose, principal) - pixels, axis=1)
        errors[stamp] = np.delete(error, occluded)
    zeds = [fit_zed(index, views, poses, principal, eave_drop) for index in range(5)]
    return poses, errors, zeds


def jittered_views(views, rng):
    samples = deepcopy(views)
    for view in samples.values():
        view["corners"] = np.array(view["corners"]) + rng.normal(0, 1.5, (4, 2))
        view["apex"] = np.array(view["apex"]) + rng.normal(0, 2, 2)
        for name, noise in (("roofs", 3), ("bases", 4), ("x_spans", 2), ("y_spans", 2)):
            if name in view:
                view[name] = [np.array(pick) + rng.normal(0, noise, 2)
                              if pick is not None else None
                              for pick in view[name]]
    return samples


if __name__ == "__main__":
    views = json.loads((HERE / "anchors.json").read_text())["views"]
    output = {}
    columns = ["x", "y", "roof_z", "base_z", "height", "footprint_x", "footprint_y"]
    for rise in (137, 143.5):
        poses, errors, zeds = solve(views, rise)
        for stamp, pose in poses.items():
            print(rise, stamp, "f", round(np.exp(pose[6])),
                  "camera", np.round(camera_center(pose), 1),
                  "error", np.round(errors[stamp], 1))
        samples = []
        for focal, shift, eave_drop in [(None, [dx, dy], drop)
                                        for dx in (-8, 0, 8) for dy in (-8, 0, 8) for drop in (1, 5)] + [
                                            (480, [0, 0], 3), (530, [0, 0], 3), (580, [0, 0], 3),
                                        ]:
            _, _, scenario = solve(views, rise, PRINCIPAL + shift, focal, eave_drop)
            samples.append([z[0] for z in scenario])
        sensitivity = np.asarray(samples)
        rng = np.random.default_rng(1937)
        perturbed = []
        for _ in range(24):
            _, _, scenario = solve(jittered_views(views, rng), rise)
            perturbed.append([z[0] for z in scenario])
        sample_percentiles = np.percentile(perturbed, [10, 90], axis=0)
        print("columns", columns)
        station_data = {
            stamp: {
                "focal_px": round(float(np.exp(pose[6])), 1),
                "camera_xyz_m": camera_center(pose).round(2).tolist(),
                "rotation_vector": pose[:3].round(7).tolist(),
                "translation_xyz_m": pose[3:6].round(6).tolist(),
                "anchor_error_px": errors[stamp].round(2).tolist(),
            } for stamp, pose in poses.items()
        }
        output[str(rise)] = {
            "cameras": station_data,
            "anchor_rms_px": round(float(np.sqrt(np.mean(np.concatenate(list(errors.values())) ** 2))), 2),
            "held_out_roofs_rms_px": {},
            "zed_estimates": [],
        }
        for stamp in views:
            prediction_errors = []
            for index in range(5):
                observations = collect(views, "roofs", index)
                if stamp not in observations:
                    continue
                withheld = observations.pop(stamp)
                roof, _ = reconstruct(observations, poses)
                prediction_errors.append(np.linalg.norm(project(roof, poses[stamp]) - withheld))
            rms = np.sqrt(np.mean(np.array(prediction_errors)**2))
            output[str(rise)]["held_out_roofs_rms_px"][stamp] = round(float(rms), 2)
        for index, (values, residuals) in enumerate(zeds):
            variation = np.max(np.abs(sensitivity[:, index] - values), axis=0)
            intervals = sample_percentiles[:, index, :].T.round(1)
            residual_data = {key: val.round(2).tolist() for key, val in residuals.items()}
            row = {
                "landmark": index + 1,
                "estimates_m": dict(zip(columns, values.round(2).tolist())),
                "distance_from_base_center_m": round(float(np.linalg.norm(values[:2])), 2),
                "camera_variant_max_delta_m": dict(zip(columns, variation.round(2).tolist())),
                "perturbed_clicks_p10_p90_m": dict(zip(columns, intervals.tolist())),
                "residuals_px": residual_data,
            }
            output[str(rise)]["zed_estimates"].append(row)
            print(rise, index + 1, values.round(2), "camera variants ±", variation.round(1),
                  "click 10–90%", intervals.T.tolist())
    export = {
        "base_m": BASE,
        "principal_point_px": PRINCIPAL.tolist(),
        "results_by_assumed_rise_m": output,
    }
    (HERE / "estimates.json").write_text(json.dumps(export, indent=2) + "\n")
