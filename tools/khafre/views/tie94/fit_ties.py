"""Surface crossing, alternative registrations and propagated drawing uncertainty."""

import json
from importlib.util import module_from_spec, spec_from_file_location
from math import atan2, cos, degrees, radians, sin, tan
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
SPEC = spec_from_file_location("wirefit", ROOT / "five_geom89" / "fit.py")
wirefit = module_from_spec(SPEC)
SPEC.loader.exec_module(wirefit)
FACE_X = -107.5


def read(folder, name):
    return json.loads((ROOT / folder / name).read_text())


def rotate(angle_deg, mirror=False):
    a = radians(angle_deg)
    rotation = np.array([[cos(a), -sin(a), 0.0], [sin(a), cos(a), 0.0], [0.0, 0.0, 1.0]])
    if mirror:
        rotation[:, 1] *= -1
    return rotation


def report_cameras(views, rise, principal, focal=None):
    calibrations = {}
    export = {}
    for time, view in views.items():
        pixels = np.array([*view["corners"], view["apex"]])
        blocked = view.get("occluded_corners", [])
        pose = wirefit.fit_pose(pixels, rise, principal, focal, blocked)
        projected = wirefit.project(wirefit.wireframe(rise), pose, principal)
        residuals = np.delete(np.linalg.norm(projected - pixels, axis=1), blocked)
        calibrations[time] = pose
        export[time] = {
            "center_model_xyz_m": wirefit.camera_center(pose).round(3).tolist(),
            "rotation_vector": pose[:3].round(7).tolist(),
            "translation_camera_m": pose[3:6].round(6).tolist(),
            "focal_px": round(float(np.exp(pose[6])), 2),
            "control_pixel_residuals": residuals.round(3).tolist(),
        }
    return calibrations, export


def outer_stripe(picks, poses, principal, fit="screen"):
    """Estimate the 3D line through the clicks. Only its north-face crossing is a tie."""
    planes, intercepts = [], []
    for stamp, pair in picks.items():
        pose = poses[stamp]
        camera_to_world = Rotation.from_rotvec(pose[:3]).inv()
        rays = [(np.array(point) - principal) / np.exp(pose[6]) for point in pair]
        rays = camera_to_world.apply(np.c_[rays, np.ones(2)])
        normal = np.cross(*rays)
        normal /= np.linalg.norm(normal)
        planes.append(normal)
        intercepts.append(np.dot(normal, wirefit.camera_center(pose)))
    _, _, vt = np.linalg.svd(planes)
    direction = vt[-1]
    anchor, *_ = np.linalg.lstsq([*planes, direction], [*intercepts, 0.0], rcond=None)
    ratio = direction[1:] / direction[0]
    start = np.r_[anchor[1:] + ratio * (FACE_X - anchor[0]), ratio]

    def residual(params):
        origin = np.r_[FACE_X, params[:2]]
        offset = 18 * np.r_[1.0, params[2:]]
        deviations = []
        for stamp, line_samples in picks.items():
            projected = wirefit.project([origin - offset, origin + offset], poses[stamp], principal)
            segment = projected[1] - projected[0]
            delta = np.array(line_samples) - projected[0]
            deviations.extend((segment[0] * delta[:, 1] - segment[1] * delta[:, 0]) / np.linalg.norm(segment))
        return np.array(deviations)

    if fit == "survey_slope_and_heading":
        slope = [0.0, -tan(radians(21 + 40 / 60))]
        center = least_squares(lambda yz: residual(np.r_[yz, slope]), start[:2], loss="soft_l1", f_scale=2).x
        output = np.r_[center, slope]
    elif fit == "screen":
        output = least_squares(residual, start, loss="soft_l1", f_scale=2, max_nfev=50).x
    else:
        output = start
    rms = np.sqrt(np.mean(residual(output)**2))
    return np.r_[FACE_X, output[:2]], np.r_[1.0, output[2:]], float(rms)


def yaw_for_line(inward, yaw_base, mirror=False):
    return yaw_base - degrees(atan2(-inward[1] if mirror else inward[1], inward[0]))


def azimuth(vector):
    return degrees(atan2(vector[0], vector[1])) % 360


def row(name, yaw, translation, target, point_map, survey, mirror=False):
    transform = rotate(yaw, mirror)
    mapped = {name: transform @ xyz + translation for name, xyz in point_map.items()}
    center = transform @ target + translation
    residual = {name: (mapped[name] - survey[name]).round(2).tolist()
                for name in ("crossing", "mouth", "black_block")}
    return {
        "case": name, "model_yaw_deg": round(yaw, 4), "pre_reflect_model_y": mirror,
        "translation_e_n_u_m": np.round(translation, 3).tolist(),
        "horizontal_translation_m": round(float(np.linalg.norm(translation[:2])), 3),
        "translation_azimuth_deg_from_north": round(azimuth(translation), 2) if np.linalg.norm(translation[:2]) > .001 else None,
        "central_zed_roof_e_n_u_m": center.round(3).tolist(),
        "central_zed_radius_from_pyramid_center_m": round(float(np.linalg.norm(center[:2])), 3),
        "central_zed_azimuth_deg_from_north": round(azimuth(center), 2),
        "landmark_residuals_model_minus_survey_e_n_u_m": residual,
        "compared_spur_tip_e_n_u_m": mapped["spur_tip"].round(3).tolist(),
        "spur_root_to_tip_e_n_u_m": (mapped["spur_tip"] - mapped["spur_root"]).round(3).tolist(),
    }


def image_mirror_check(poses, rise, target):
    reflection_image = np.diag([-1, 1, 1])
    reflection_model = np.diag([1, -1, 1])
    points = np.vstack((wirefit.wireframe(rise), target))
    errors = []
    cx, cy = wirefit.PRINCIPAL
    for pose in poses.values():
        r = Rotation.from_rotvec(pose[:3]).as_matrix()
        reflected_r = Rotation.from_matrix(reflection_image @ r @ reflection_model).as_rotvec()
        reflected_pose = np.r_[reflected_r, reflection_image @ pose[3:6], pose[6]]
        expected = wirefit.project(points, pose)
        expected[:, 0] = 1279 - expected[:, 0]
        actual = wirefit.project(points @ reflection_model, reflected_pose, [1279 - cx, cy])
        errors.extend(np.linalg.norm(actual - expected, axis=1))
    return float(max(errors))


def build_rows(target, points, direction, survey, cardinal_yaw, branch_yaw_adjust):
    free = yaw_for_line(direction, cardinal_yaw)
    cases = [
        ("casing_base", cardinal_yaw, None, False, False),
        ("lower_mouth_tip", cardinal_yaw, "mouth", False, False),
        ("lower_mouth_tip_with_tip_to_fork_yaw", cardinal_yaw + branch_yaw_adjust, "mouth", False, False),
        ("north_face_crossing_full", cardinal_yaw, "crossing", False, False),
        ("north_face_crossing_plan_with_u0", cardinal_yaw, "crossing", True, False),
        ("north_face_crossing_route_yaw", free, "crossing", False, False),
        ("central_dark_block_as_belzoni_roof", cardinal_yaw, "black_block", False, False),
        ("reflected_casing_base", cardinal_yaw, None, False, True),
        ("reflected_mouth_tip", cardinal_yaw, "mouth", False, True),
        ("reflected_north_face_crossing_route_yaw", yaw_for_line(direction, cardinal_yaw, True), "crossing", False, True),
    ]
    rows = []
    for name, yaw, reference, use_u0, mirror in cases:
        t = survey[reference] - rotate(yaw, mirror) @ points[reference] if reference else np.zeros(3)
        if use_u0:
            t[2] = 0
        rows.append(row(name, yaw, t, target, points, survey, mirror))
    return rows


def differences(rows):
    by_name = {r["case"]: r for r in rows}
    combinations = [
        ("casing_base", "lower_mouth_tip"),
        ("casing_base", "north_face_crossing_full"),
        ("lower_mouth_tip", "north_face_crossing_full"),
        ("north_face_crossing_full", "north_face_crossing_route_yaw"),
        ("casing_base", "central_dark_block_as_belzoni_roof"),
    ]
    results = []
    for first, second in combinations:
        a, b = by_name[first], by_name[second]
        shift = np.subtract(b["translation_e_n_u_m"], a["translation_e_n_u_m"])
        roof = np.subtract(b["central_zed_roof_e_n_u_m"], a["central_zed_roof_e_n_u_m"])
        results.append({
            "from": first, "to": second, "delta_translation_enu_m": shift.round(3).tolist(),
            "translation_horizontal_m": round(float(np.linalg.norm(shift[:2])), 3),
            "translation_azimuth_deg_from_north": round(azimuth(shift), 2),
            "delta_yaw_deg": round(b["model_yaw_deg"] - a["model_yaw_deg"], 3),
            "delta_central_zed_roof_enu_m": roof.round(3).tolist(),
            "central_zed_horizontal_displacement_m": round(float(np.linalg.norm(roof[:2])), 3),
        })
    return results


def physical_controls(inputs):
    raw = inputs["survey_sources"]
    absolute_rotation = -raw["north_face_deviation_arcmin"]["value"] / 60
    compass = rotate(absolute_rotation)
    easting = raw["passage_easting_m"]["value"]
    base_n = raw["base_side_m"]["value"] / 2
    slope = radians(raw["entry_slope_deg"]["value"])
    reconstructed = raw["lower_reconstructed_sill"]
    existing = raw["lower_existing_sill"]
    crossing_u = existing["u_m"] - existing["offset_north_of_base_m"] * tan(slope)
    reconstructed_crossing_u = reconstructed["u_m"] - reconstructed["offset_north_of_base_m"] * tan(slope)
    room = raw["belzoni_plan_and_roof"]
    return {
        "mouth": compass @ [easting, base_n + reconstructed["offset_north_of_base_m"], reconstructed["u_m"]],
        "crossing": compass @ [easting, base_n, crossing_u],
        "black_block": compass @ [room["east_m"], room["north_m"], room["ridge_u_m"]],
    }, absolute_rotation - 90, reconstructed_crossing_u


def jitter_summary(views, picks, rise, target, survey, yaw):
    rng = np.random.default_rng(541)
    samples = []
    for _ in range(36):
        noisy_views = wirefit.jittered_views(views, rng)
        poses, _ = report_cameras(noisy_views, rise, wirefit.PRINCIPAL)
        noisy_picks = {stamp: np.array(values) + rng.normal(0, 1.2, (2, 2))
                       for stamp, values in picks.items()}
        crossing, direction, _ = outer_stripe(noisy_picks, poses, wirefit.PRINCIPAL)
        fitted_yaw = yaw_for_line(direction, yaw)
        nominal_rotate = rotate(yaw)
        shift = survey["crossing"] - nominal_rotate @ crossing
        roof = nominal_rotate @ target + shift
        samples.append(np.r_[crossing[1:], fitted_yaw, shift, roof[:2], np.linalg.norm(roof[:2])])
    labels = ["model_crossing_y", "model_crossing_z", "route_yaw_deg", "shift_e", "shift_n", "shift_u",
              "zed_e", "zed_n", "zed_radius"]
    return dict(zip(labels, np.percentile(samples, [10, 90], axis=0).T.round(3).tolist()))


if __name__ == "__main__":
    inputs = read("tie94", "control_picks.json")
    picks = inputs["line_picks_px"]
    original_views = read("five_geom89", "anchors.json")["views"]
    original_views.update(read("route_check91", "picks.json")["additional_wireframe_views"])
    routes = read("room_tie90", "results.json")["results_by_assumed_rise_m"]
    additions = read("route_check91", "results.json")
    zeds = read("five_geom89", "estimates.json")["results_by_assumed_rise_m"]
    surveyed, cardinal_yaw, reconstructed_crossing_u = physical_controls(inputs)
    data = {
        "yaw_definition": "Rz(yaw) applied to model [x,y,z] with optional y sign reversal before rotation. Yaw is CCW from true east.",
        "survey_enu": {name: point.round(4).tolist() for name, point in surveyed.items()},
        "reconstructed_sill_route_crossing_u_m": round(reconstructed_crossing_u, 4),
        "modeling_presets": {
            "meaning": "Geometry sensitivity, without using interior detection observations to choose inputs.",
            "surveyed_casing_yaw_deg": round(cardinal_yaw, 4),
            "nominal_statements_enu_m": {
                "casing_base": [0, 0, 0],
                "lower_mouth_tip_average": [-5.2, -4.1, 2.7],
                "north_face_crossing_plan_average": [-4.6, 0.1, 0.0],
                "north_face_crossing_full_average": [-4.6, 0.1, 4.5],
                "dark_block_secondary_average": [0.9, 1.0, 0.3],
            },
            "horizontal_translation_radius_for_fixed_casing_yaw_m": 8,
            "vertical_stress_interval_m": [-1, 9],
            "rough_route_yaw_about_north_crossing_offsets_deg": [-4, -2, 0, 2, 4],
            "wide_route_yaw_stress_offsets_deg": [-8, 8],
            "warnings": "The route yaw sweep keeps the north crossing fixed, so angle and translation co-vary. Its cases past the fixed-casing translation radius are deliberate departures from the casing survey. Reflection changes handedness, not merely yaw.",
        },
        "results_by_assumed_rise_m": {},
    }
    cameras_full = {}
    for rise in (137, 143.5):
        stamp = str(rise)
        poses, camera_data = report_cameras(original_views, rise, wirefit.PRINCIPAL)
        cameras_full[stamp] = camera_data
        crossing, direction, rms = outer_stripe(picks, poses, wirefit.PRINCIPAL)
        old = routes[stamp]["landmarks"]
        new = additions[stamp]["features"]
        points = {"crossing": crossing, "mouth": np.array(old["purple_exterior_tip"]["xyz_m"]),
                  "black_block": np.array(new["small_dark_block_center"]["local_m"]),
                  "spur_tip": np.array(new["spur_distal_tip"]["local_m"]),
                  "spur_root": np.array(new["spur_visible_root"]["local_m"])}
        middle = zeds[stamp]["zed_estimates"][4]["estimates_m"]
        target = np.array([middle["x"], middle["y"], middle["roof_z"]])
        branch_yaw_adjust = routes[stamp]["tip_to_branch_bearing_conditional_deg"]
        rows = build_rows(target, points, direction, surveyed, cardinal_yaw, branch_yaw_adjust)
        variants = []
        selected_views = {time: original_views[time] for time in picks}

        def focal_objective(focal):
            _, measured = report_cameras(selected_views, rise, wirefit.PRINCIPAL, focal)
            return np.mean([e**2 for pose in measured.values() for e in pose["control_pixel_residuals"]])

        best_shared_focal = minimize_scalar(focal_objective, bounds=(400, 850), method="bounded",
                                             options={"xatol": 1}).x
        settings = [(x, y, None, "screen") for x, y in ((0, 0), (-8, 0), (8, 0), (0, -8), (0, 8))]
        settings += [(0, 0, f, "screen") for f in (480, 530, 580, best_shared_focal)]
        settings += [(0, 0, None, fit) for fit in ("planes", "survey_slope_and_heading")]
        for x, y, focal, fit in settings:
            principal = wirefit.PRINCIPAL + [x, y]
            alternative, camera_pars = report_cameras(original_views, rise, principal, focal)
            c, d, residual = outer_stripe(picks, alternative, principal, fit)
            t = surveyed["crossing"] - rotate(cardinal_yaw) @ c
            wire_errors = [e for v in camera_pars.values() for e in v["control_pixel_residuals"]]
            variants.append({"principal_shift_px": [x, y], "shared_focal_px": round(focal, 2) if focal else None, "stripe_fit": fit,
                             "crossing_model_xyz_m": c.round(3).tolist(), "yaw_route_deg": round(yaw_for_line(d, cardinal_yaw), 3),
                             "slope_down_inward_deg": round(degrees(atan2(-d[2], np.linalg.norm(d[:2]))), 3),
                             "crossing_shift_enu_m": t.round(3).tolist(),
                             "stripe_pixel_rms": round(residual, 3),
                             "wireframe_pixel_rms": round(float(np.sqrt(np.mean(np.square(wire_errors)))), 3)})
        geometric_sweep = []
        for dyaw in (-8, -4, -2, 0, 2, 4, 8):
            yaw = cardinal_yaw + dyaw
            t = surveyed["crossing"] - rotate(yaw) @ crossing
            candidate = row("yaw_about_north_crossing", yaw, t, target, points, surveyed)
            geometric_sweep.append(candidate)
        data["results_by_assumed_rise_m"][stamp] = {
            "line_fit_model_crossing_xyz_m": crossing.round(3).tolist(),
            "line_fit_model_inward_direction": direction.round(6).tolist(),
            "line_pixel_rms": round(rms, 3),
            "line_slope_down_inward_deg": round(degrees(atan2(-direction[2], np.linalg.norm(direction[:2]))), 3),
            "central_zed_model_xyz_roof_m": target.tolist(),
            "central_zed_model_u_floor_m": middle["base_z"],
            "mirror_projection_reproduction_max_error_px": image_mirror_check(poses, rise, target),
            "registration_rows": rows,
            "pairwise_registration_differences": differences(rows),
            "alternative_camera_projections": variants,
            "jitter_p10_p90_36_solutions": jitter_summary(original_views, picks, rise, target, surveyed, cardinal_yaw),
            "orientation_sweep_keeping_survey_crossing_fixed": geometric_sweep,
        }
    (HERE / "ties.json").write_text(json.dumps(data, indent=2) + "\n")
    (HERE / "cameras.json").write_text(json.dumps({"nominal_principal_point_px": wirefit.PRINCIPAL.tolist(),
                                                   "poses_by_rise_m": cameras_full}, indent=2) + "\n")
