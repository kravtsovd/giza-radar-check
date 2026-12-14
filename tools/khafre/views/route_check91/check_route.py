"""Triangulate additional visible features before comparing the survey."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from math import atan2, degrees
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.dont_write_bytecode = True
SPEC = spec_from_file_location("wirefit", STUDY / "five_geom89" / "fit.py")
wirefit = module_from_spec(SPEC)
SPEC.loader.exec_module(wirefit)


def ray_direction(pixel, pose, principal=wirefit.PRINCIPAL):
    rotation = Rotation.from_rotvec(pose[:3]).inv()
    return rotation.apply(np.r_[(pixel - principal) / np.exp(pose[6]), 1])


def reconstruct_line(observations, poses):
    normals = []
    intercepts = []
    for stamp, pair in observations.items():
        pose = poses[stamp]
        first, second = [ray_direction(np.array(pixel), pose) for pixel in pair]
        normal = np.cross(first, second)
        normal /= np.linalg.norm(normal)
        normals.append(normal)
        intercepts.append(np.dot(normal, wirefit.camera_center(pose)))
    _, _, vt = np.linalg.svd(normals)
    line = vt[-1]
    if line[0] < 0:
        line = -line
    anchor, *_ = np.linalg.lstsq([*normals, line], [*intercepts, 0], rcond=None)
    angle = degrees(atan2(-line[2], np.linalg.norm(line[:2])))
    pixel_errors = []
    for stamp, raw in observations.items():
        projected = wirefit.project([anchor - 50 * line, anchor + 50 * line], poses[stamp])
        segment = projected[1] - projected[0]
        residual = np.array(raw) - projected[0]
        signed_area = segment[0] * residual[:, 1] - segment[1] * residual[:, 0]
        pixel_errors.extend(np.abs(signed_area) / np.linalg.norm(segment))
    return anchor, line, angle, np.sqrt(np.mean(np.square(pixel_errors)))


def cameras(views, rise):
    return {
        stamp: wirefit.fit_pose(np.array([*view["corners"], view["apex"]]), rise,
                                occluded=view.get("occluded_corners", []))
        for stamp, view in views.items()
    }


def north_side_map(xyz, mirror=False):
    x, y, z = xyz
    return np.array([-y if mirror else y, -x, z])


def landmark_checks(poses, picks, prior, survey):
    estimates = {}
    for name, pixel_data in picks["landmarks"].items():
        point, residuals = wirefit.reconstruct(pixel_data, poses)
        holdout = []
        for stamp, pixel in pixel_data.items():
            withheld, _ = wirefit.reconstruct(
                {s: value for s, value in pixel_data.items() if s != stamp}, poses)
            holdout.append(np.linalg.norm(pixel - wirefit.project(withheld, poses[stamp])))
        estimates[name] = {
            "local_m": point.round(2).tolist(),
            "residual_px": residuals.round(2).tolist(),
            "leave_one_view_out_px": np.round(holdout, 2).tolist(),
        }
    tip = prior["landmarks"]["purple_exterior_tip"]["xyz_m"]
    root = estimates["spur_visible_root"]["local_m"]
    spur = estimates["spur_distal_tip"]["local_m"]
    block = estimates["small_dark_block_center"]["local_m"]
    mouth = np.array(survey["reconstructed_lower_entrance_en_z_m"])
    actual_chamber = np.array(survey["belzoni_floor_center_en_z_m"])
    actual_lower_chamber = np.array(survey["lower_room_floor_center_en_z_m"])
    half_lower_room = np.array(survey["lower_room_plan_ew_ns_m"]) / 2
    block_mouth_distance = np.linalg.norm(np.subtract(block[:2], tip[:2]))
    # M&R Plate 10 fig. 2 measures 1.17 m from south wall to centerline
    # and 1.19 m from west wall east to the plan's pyramid reference.
    # Becker fig. on p. 7 instead gives 2.94 m from that line to the south wall.
    chamber_plans = {
        "Legon_chain_Petrie_easting": actual_chamber[:2],
        "Maragioglio_Rinaldi_plate_10_direct": np.array([1.19 + 14.15 / 2, 4.99 / 2 - 1.17]),
        "Becker_plan": np.array([1.19 + 14.15 / 2, 2.94 + 4.99 / 2]),
    }
    registered = {}
    for mirror in (False, True):
        label = "mirror" if mirror else "rotation"
        translation = mouth - north_side_map(tip, mirror)
        root_en_z = north_side_map(root, mirror) + translation
        spur_en_z = north_side_map(spur, mirror) + translation
        block_en_z = north_side_map(block, mirror) + translation
        registered[label] = {
            "model_translation_en_z_m": translation.round(2).tolist(),
            "root_en_z_m": root_en_z.round(2).tolist(),
            "spur_en_z_m": spur_en_z.round(2).tolist(),
            "spur_relative_to_root_en_z_m": (spur_en_z - root_en_z).round(2).tolist(),
            "spur_plan_error_to_lower_room_center_m": round(float(np.linalg.norm((spur_en_z - actual_lower_chamber)[:2])), 2),
            "spur_in_lower_room_plan": bool(np.all(np.abs((spur_en_z - actual_lower_chamber)[:2]) <= half_lower_room)),
            "black_block_en_z_m": block_en_z.round(2).tolist(),
            "black_block_plan_error_to_belzoni_center_m": round(float(np.linalg.norm((block_en_z - actual_chamber)[:2])), 2),
            "black_block_offset_from_passage_easting_m": round(float(block_en_z[0] - mouth[0]), 2),
            "black_block_plan_error_with_base_origins_coincident_m": round(float(np.linalg.norm((north_side_map(block, mirror) - actual_chamber)[:2])), 2),
        }
    registered["mouth_to_block_plan_distance_m"] = round(float(block_mouth_distance), 2)
    fixed_block = north_side_map(block)
    aligned_block = fixed_block + mouth - north_side_map(tip)
    registered["black_block_against_three_documented_chamber_plans"] = {}
    for name, plan in chamber_plans.items():
        separation = np.linalg.norm(plan - mouth[:2])
        registered["black_block_against_three_documented_chamber_plans"][name] = {
            "chamber_center_e_n_m": plan.round(2).tolist(),
            "legon_mouth_to_chamber_plan_m": round(float(separation), 2),
            "base_center_preserved_block_error_m": round(float(np.linalg.norm(fixed_block[:2] - plan)), 2),
            "mouth_matched_block_error_m": round(float(np.linalg.norm(aligned_block[:2] - plan)), 2),
            "mouth_matched_block_error_lower_bound_over_any_yaw_m": round(float(abs(block_mouth_distance - separation)), 2),
        }
    return estimates, registered


def line_checks(poses, pick_data):
    lines = {}
    for name, pixels in pick_data.items():
        anchor, direction, angle, residual = reconstruct_line(pixels, poses)
        variations = []
        for stamp in pixels:
            variations.append(reconstruct_line({s: v for s, v in pixels.items() if s != stamp}, poses)[2])
        lines[name] = {"anchor": anchor.round(3).tolist(), "direction_into_pyramid": direction.round(5).tolist(),
                       "declination_deg": round(angle, 1), "pixel_rms": round(residual, 2),
                       "leave_one_out_declinations_deg": np.round(variations, 1).tolist()}
    return lines


def sensitivity(views, picks, rise):
    rng = np.random.default_rng(297)
    differences = []
    for _ in range(28):
        poses = cameras(wirefit.jittered_views(views, rng), rise)
        reconstructed = {}
        for name, observations in picks["landmarks"].items():
            noisy = {stamp: np.array(pixel) + rng.normal(0, 2.0, 2)
                     for stamp, pixel in observations.items()}
            reconstructed[name] = wirefit.reconstruct(noisy, poses)[0]
        differences.append(north_side_map(reconstructed["spur_distal_tip"] - reconstructed["spur_visible_root"]))
    return np.percentile(differences, [10, 90], axis=0).round(2).tolist()


if __name__ == "__main__":
    previous = json.loads((STUDY / "room_tie90" / "results.json").read_text())
    views = json.loads((STUDY / "five_geom89" / "anchors.json").read_text())["views"]
    picks = json.loads((HERE / "picks.json").read_text())
    views.update(picks["additional_wireframe_views"])
    results = {}
    for rise in (137, 143.5):
        poses = cameras(views, rise)
        prior = previous["results_by_assumed_rise_m"][str(rise)]
        points, registered = landmark_checks(poses, picks, prior, previous["survey"])
        results[str(rise)] = {"features": points, "registration": registered,
                              "lines": line_checks(poses, picks["line_clicks"]),
                              "spur_root_to_tip_click_perturbation_en_z_p10_p90": sensitivity(views, picks, rise)}
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")
