"""Reconstruct rooms and a purple route independently of the real survey."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from math import atan2, degrees
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "five_geom89"
sys.dont_write_bytecode = True
SPEC = spec_from_file_location("wirefit", REFERENCE / "fit.py")
wirefit = module_from_spec(SPEC)
SPEC.loader.exec_module(wirefit)

FEATURES = ("large_room_roof", "small_room_roof", "purple_exterior_tip", "purple_branch_junction")


def camera_poses(views, rise):
    return {
        timestamp: wirefit.fit_pose(np.array([*view["corners"], view["apex"]]), rise,
                                    occluded=view.get("occluded_corners", []))
        for timestamp, view in views.items()
    }


def top_dimensions(extents, center, pose):
    def residual(dims):
        a, b = np.asarray(dims) / 2
        corners = center + np.array([[-a, -b, 0], [a, -b, 0], [a, b, 0], [-a, b, 0]])
        spans = np.ptp(wirefit.project(corners, pose), axis=0)
        return spans - np.array([extents[1] - extents[0], extents[3] - extents[2]])

    return least_squares(residual, [26, 20], bounds=(3, 80)).x


def survey_positions():
    # Petrie §§73, 75, 78 dimension the passages and chambers in inches.
    # Legon Table II reconstructs meter offsets from the north base.
    inch = 0.0254
    east_axis = 490.3 * inch
    big_length = ((557.9 + 557.4) / 2) * inch
    lower_length = ((411.9 + 411.2) / 2) * inch
    east_upper_wall = east_axis + ((104.3 + 144.9) / 2) * inch
    return {
        "belzoni_floor_center_en_z_m": [east_upper_wall - big_length / 2, 107.5 - 103.23, -3.55],
        "belzoni_roof_ridge_elev_petrie_vyse_m": -3.55 + 244.4 * inch,
        "belzoni_roof_ridge_elev_holscher_m": -3.55 + 5.24 + (4.97 / 2) * (2 / 3),
        "belzoni_plan_ew_ns_m": [big_length, ((195.8 + 195.9) / 2) * inch],
        "lower_room_floor_center_en_z_m": [east_axis - 6.25 - lower_length / 2, 107.5 - 31.02, -15.34],
        "lower_room_plan_ew_ns_m": [lower_length, ((123.1 + 123.6) / 2) * inch],
        "upper_entrance_en_z_m": [east_axis, 107.5 - 9.69, 12.92],
        "reconstructed_lower_entrance_en_z_m": [east_axis, 107.5 + 9.33, 0.0],
        "existing_lower_sill_en_z_m": [east_axis, 107.5 + 8.46, -0.345],
        "surveyed_lower_chamber_branch_en_z_m": [east_axis, 107.5 - 31.02, -12.90],
        "historical_detector_en_m": [15.5, 4.0],
        "historical_detector_ew_alternative_m": 13.5,
    }


def north_side_case(point):
    x, y, z = point
    return np.array([y, -x, z])


def run(views, measurements, rise, survey, central_zed):
    poses = camera_poses(views, rise)
    measured = {feature: wirefit.reconstruct(measurements[feature], poses) for feature in FEATURES}
    estimates = {name: {"xyz_m": point.round(2).tolist(), "fit_errors_px": err.round(2).tolist(),
                        "conditional_en_z_m": north_side_case(point).round(2).tolist()}
                 for name, (point, err) in measured.items()}
    rng = np.random.default_rng(84)
    sensitivities = {feature: [] for feature in FEATURES}
    for _ in range(24):
        perturbed = wirefit.jittered_views(views, rng)
        scenario_poses = camera_poses(perturbed, rise)
        for feature in FEATURES:
            readings = {stamp: np.array(pixel) + rng.normal(0, 3, 2)
                        for stamp, pixel in measurements[feature].items()}
            sensitivities[feature].append(wirefit.reconstruct(readings, scenario_poses)[0])
    for feature in FEATURES:
        estimates[feature]["click_perturbation_10_90_m"] = np.percentile(
            sensitivities[feature], [10, 90], axis=0).round(2).tolist()

    for room, bounds in measurements["near_plan_roof_extents_4692"].items():
        estimates[room]["one_view_rough_top_dimensions_xy_m"] = top_dimensions(
            bounds, measured[room][0], poses["4692"]).round(1).tolist()

    large, small, mouth, fork = [measured[feature][0] for feature in FEATURES]
    model_room_spacing = np.linalg.norm(large[:2] - small[:2])
    surveyed_room_spacing = np.linalg.norm(np.subtract(survey["belzoni_floor_center_en_z_m"][:2],
                                                       survey["lower_room_floor_center_en_z_m"][:2]))
    mouth_en = north_side_case(mouth)
    fork_en = north_side_case(fork)
    delta = mouth_en - fork_en
    survey_mouth = np.array(survey["reconstructed_lower_entrance_en_z_m"])
    survey_fork = np.array(survey["surveyed_lower_chamber_branch_en_z_m"])
    mouth_shift = survey_mouth - mouth_en
    fork_shift = survey_fork - fork_en
    possible_azimuths = []
    for tip, branch in zip(sensitivities["purple_exterior_tip"],
                           sensitivities["purple_branch_junction"]):
        east, north, _ = north_side_case(tip - branch)
        possible_azimuths.append(degrees(atan2(east, north)))
    detector_e, detector_n = survey["historical_detector_en_m"]
    aligned_detector = np.array([mouth_shift[1] - detector_n, detector_e - mouth_shift[0]])
    aligned_alternative = np.array([aligned_detector[0],
                                    survey["historical_detector_ew_alternative_m"] - mouth_shift[0]])
    detector_z = [-3.55, survey["belzoni_roof_ridge_elev_holscher_m"]]
    chamber = np.array(survey["belzoni_floor_center_en_z_m"]) - mouth_shift
    return {
        "landmarks": estimates,
        "room_spacing_m": round(float(model_room_spacing), 2),
        "survey_room_spacing_m": round(float(surveyed_room_spacing), 2),
        "tip_to_branch_model_distances_en_z_m": delta.round(2).tolist(),
        "tip_to_branch_bearing_conditional_deg": round(degrees(atan2(delta[0], delta[1])), 2),
        "tip_to_branch_bearing_click_perturbation_p10_p90_deg": np.percentile(possible_azimuths, [10, 90]).round(2).tolist(),
        "if_tip_is_true_lower_entrance_shift_en_z_m": mouth_shift.round(2).tolist(),
        "if_fork_is_true_lower_room_branch_shift_en_z_m": fork_shift.round(2).tolist(),
        "if_tip_corrected_fork_remaining_error_en_z_m": (mouth_shift - fork_shift).round(2).tolist(),
        "if_tip_corrected_belzoni_floor_center_model_xyz_m": [-round(chamber[1], 2), round(chamber[0], 2), round(chamber[2], 2)],
        "if_tip_corrected_detector_model_xy_m": aligned_detector.round(2).tolist(),
        "if_tip_corrected_detector_model_y_alternative_m": round(aligned_alternative[1], 2),
        "if_tip_corrected_detector_chamber_envelope_model_z_m": [round(z - mouth_shift[2], 2) for z in detector_z],
        "central_zed_to_detector_horizontal_m_with_base_center_match": round(float(np.linalg.norm(central_zed - [-detector_n, detector_e])), 2),
        "central_zed_to_detector_horizontal_m_with_tip_match": [round(float(np.linalg.norm(central_zed - station)), 2)
                                                                for station in [aligned_detector, aligned_alternative]],
        "scale_factor_needed_to_match_the_two_room_centers": round(float(surveyed_room_spacing / model_room_spacing), 3),
    }


if __name__ == "__main__":
    views = json.loads((REFERENCE / "anchors.json").read_text())["views"]
    measurements = json.loads((HERE / "landmarks.json").read_text())
    zed_estimates = json.loads((REFERENCE / "estimates.json").read_text())["results_by_assumed_rise_m"]
    survey = survey_positions()
    result = {"survey": survey, "results_by_assumed_rise_m": {}}
    for rise in (137, 143.5):
        center = zed_estimates[str(rise)]["zed_estimates"][4]["estimates_m"]
        central_zed = np.array([center["x"], center["y"]])
        result["results_by_assumed_rise_m"][str(rise)] = run(views, measurements, rise, survey, central_zed)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
