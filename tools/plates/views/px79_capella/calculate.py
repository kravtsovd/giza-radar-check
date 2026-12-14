"""Compute aperture, impulse-width and sampling checks from adjacent public metadata."""

import json
from math import acos, asin, atan, cos, degrees, dist, hypot, radians, sin, sqrt, tan
from pathlib import Path

C = 299_792_458.0
RECTANGULAR_HALF_POWER = 0.8858929413789


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w - z*v, z*u - x*w, x*v - y*u)


def difference(a, b):
    return tuple(x-y for x, y in zip(a, b))


def scale(a, coefficient):
    return tuple(value * coefficient for value in a)


def unit(a):
    return scale(a, 1 / hypot(*a))


def ground_component(vector, up):
    return difference(vector, scale(up, dot(vector, up)))


def angular_distance(a, b):
    return degrees(acos(min(1.0, max(-1.0, dot(unit(a), unit(b))))))


def wgs84_up(latitude_degrees, longitude_degrees):
    latitude, longitude = radians(latitude_degrees), radians(longitude_degrees)
    return (cos(latitude)*cos(longitude), cos(latitude)*sin(longitude), sin(latitude))


def baseline_model(slant_range, wavelength, length):
    half = length / 2
    angle = 2 * atan(half/slant_range)
    resolution = wavelength / (4 * sin(angle / 2))
    return {
        "full_baseline_m": length,
        "full_los_angle_deg": degrees(angle),
        "ideal_first_null_m": resolution,
        "ideal_rectangular_half_power_m": RECTANGULAR_HALF_POWER * resolution,
    }


def baseline_required(slant_range, wavelength, resolution, factor):
    angle = 2 * asin(factor*wavelength/(4*resolution))
    return 2 * slant_range * tan(angle/2)


def range_for_fixed_baseline(wavelength, length, resolution, factor):
    return sqrt((2*length*resolution/(factor*wavelength))**2 - (length/2)**2)


def analyze_sicd(metadata):
    lat, lon, _ = metadata["scp_lat_lon_h"]
    up = wgs84_up(lat, lon)
    azimuth_axis = metadata["grid_col"]["ecef_unit_vector"]
    incidence_factor = sin(radians(metadata["incidence_degrees"]))
    azimuth_horizontal_factor = hypot(*ground_component(azimuth_axis, up))
    grid = {}
    for name, direction, factor in (
        ("range", "grid_row", incidence_factor),
        ("azimuth", "grid_col", azimuth_horizontal_factor),
    ):
        item = metadata[direction]
        bw = item["support_bandwidth_cycles_per_m"]
        ipr = item["impulse_response_width_m"]
        spacing = item["sample_spacing_m"]
        grid[name] = {
            "slant_grid_ipr_m": ipr,
            "slant_grid_spacing_m": spacing,
            "approx_ground_ipr_m": ipr / factor,
            "approx_ground_spacing_m": spacing / factor,
            "bandwidth_cycles_per_m": bw,
            "ipr_times_bandwidth": ipr * bw,
            "sample_spacing_times_bandwidth": spacing * bw,
        }
    return grid


def analyze_cphd(metadata, sicd):
    samples = metadata["sampled_pvp"]
    first, center, last = samples[0], samples[2], samples[-1]
    origin = center["srp"]
    frequency = (center["fmin"] + center["fmax"]) / 2
    wavelength = C / frequency
    slant_range = metadata["reference_slant_range_m"]
    latitude, longitude, _ = sicd["scp_lat_lon_h"]
    up = wgs84_up(latitude, longitude)
    look_mid = unit(difference(center["tx"], origin))
    mid_range_ground = unit(ground_component(look_mid, up))
    az_ground = unit(cross(up, mid_range_ground))
    displacement = difference(last["tx"], first["tx"])
    az_track = unit(ground_component(displacement, up))
    az_product = unit(ground_component(sicd["grid_col"]["ecef_unit_vector"], up))
    los = [unit(difference(pulse["tx"], origin)) for pulse in samples]
    k_vectors = []
    for pulse, tx_unit in zip(samples, los):
        rx_unit = unit(difference(pulse["rx"], origin))
        k_vectors.append(tuple((tx + rx) * frequency / C for tx, rx in zip(tx_unit, rx_unit)))
    k_azimuth = [dot(k, az_ground) for k in k_vectors]
    bandwidth_az = max(k_azimuth) - min(k_azimuth)
    ground_los_locus = [ground_component(look, up) for look in los]
    actual_time = last["time"] - first["time"]
    arc = sum(dist(a["tx"], b["tx"]) for a, b in zip(samples, samples[1:]))
    requirement = []
    for resolution in (0.05, 0.06, 0.07, 0.25):
        full = baseline_required(slant_range, wavelength, resolution, RECTANGULAR_HALF_POWER)
        requirement.append({
            "target_ground_azimuth_ipr_m": resolution,
            "ideal_full_baseline_m": full,
            "ideal_half_baseline_m": full / 2,
            "ideal_full_dwell_at_measured_mean_platform_speed_s": full * actual_time / arc,
            "required_ground_range_bandwidth_hz_at_this_incidence": (
                RECTANGULAR_HALF_POWER * C / (2 * resolution * sin(radians(sicd["incidence_degrees"])))
            ),
        })
    return {
        "reference_slant_range_m": slant_range,
        "reference_platform_to_srp_incidence_deg": degrees(acos(dot(look_mid, up))),
        "effective_wavelength_m": wavelength,
        "full_dwell_s": actual_time,
        "full_ecef_chord_m": hypot(*displacement),
        "orbit_arc_from_four_chords_m": arc,
        "sample_derived_mean_platform_speed_m_s": arc / actual_time,
        "horizontal_projection_of_ecef_chord_m": hypot(*ground_component(displacement, up)),
        "effective_cross_range_baseline_ref_slant_range_m": slant_range * wavelength * bandwidth_az / 2,
        "tx_full_3d_los_rotation_deg": angular_distance(los[0], los[-1]),
        "tx_full_target_horizontal_bearing_sweep_deg": angular_distance(
            ground_los_locus[0], ground_los_locus[-1]
        ),
        "ground_azimuth_basis_vs_track_angle_deg_unsigned": min(
            angular_distance(az_ground, az_track), angular_distance(scale(az_ground,-1), az_track)
        ),
        "ground_azimuth_basis_vs_product_angle_deg_unsigned": min(
            angular_distance(az_ground, az_product), angular_distance(scale(az_ground,-1), az_product)
        ),
        "projected_azimuth_spatial_bandwidth_cycles_m": bandwidth_az,
        "geometry_ideal_half_power_ipr_m": RECTANGULAR_HALF_POWER / bandwidth_az,
        "geometry_ideal_first_null_m": 1 / bandwidth_az,
        "geometry_unweighted_slant_range_first_null_m": C / (2 * (center["fmax"] - center["fmin"])),
        "symmetric_80_km_end_to_end": baseline_model(slant_range, wavelength, 80_000),
        "symmetric_80_km_each_side": baseline_model(slant_range, wavelength, 160_000),
        "rectangular_full_80_km_max_slant_ranges_m_for_6_and_7_cm": {
            str(resolution): range_for_fixed_baseline(
                wavelength, 80_000, resolution, RECTANGULAR_HALF_POWER
            ) for resolution in (0.06, 0.07)
        },
        "required_full_baseline_dwell_and_range_bandwidth": requirement,
    }


def analyze_capella_extended(source, grid):
    image = source["image"]
    range_ipr = (
        image["range_window"]["broadening_factor"] * C / (2*image["processed_range_bandwidth"])
    )
    range_match = abs(range_ipr-image["range_resolution"])
    azimuth_match = abs(range_ipr-image["azimuth_resolution"])
    swapped = range_match > azimuth_match
    return {
        "range_ipr_from_bandwidth_hz_m": range_ipr,
        "range_metadata_label_is_swapped": swapped,
        "azimuth_ipr_recovered_from_correct_extended_field_m": (
            image["range_resolution"] if swapped else image["azimuth_resolution"]
        ),
        "slant_grid_range_ipr_from_sicd_m": grid["range"]["slant_grid_ipr_m"],
        "slant_grid_azimuth_ipr_from_sicd_m": grid["azimuth"]["slant_grid_ipr_m"],
        "sample_grid_ground_azimuth_spacing_m": image["pixel_spacing_row"],
        "sample_grid_ground_range_spacing_m": image["pixel_spacing_column"],
    }


def run(metadata):
    sicd = {key: analyze_sicd(value) for key, value in metadata["sicd"].items()}
    cphd = {
        key: analyze_cphd(value, metadata["sicd"][key.replace("-cphd","")])
        for key, value in metadata["cphd"].items()
    }
    capella_check = {
        key: analyze_capella_extended(value, sicd[key])
        for key, value in metadata["capella_extended"].items()
    }
    azimuth_vectors = [
        ground_component(
            metadata["sicd"][key]["grid_col"]["ecef_unit_vector"],
            wgs84_up(*metadata["sicd"][key]["scp_lat_lon_h"][:2]),
        ) for key in ("capella-sep","capella-oct")
    ]
    angle_between = angular_distance(*azimuth_vectors)
    iceye = metadata["iceye_stac"]
    wavelength = C / iceye["sar:center_frequency"]
    iceye_angle = radians(iceye["iceye:synthetic_aperture_angle"])
    return {
        "sicd_impulse_width_and_sampling": sicd,
        "cphd_geometry": cphd,
        "capella_extended_crosscheck": capella_check,
        "angle_between_ground_azimuth_axes_mod_180_deg": min(angle_between, 180 - angle_between),
        "iceye_giza_2025_06_02": {
            "metadata_azimuth_ipr_m": iceye["sar:resolution_azimuth"],
            "metadata_azimuth_grid_spacing_m": iceye["sar:pixel_spacing_azimuth"],
            "metadata_range_ipr_m": iceye["sar:resolution_range"],
            "range_ipr_matches_slant_width_c_over_2b_m": C/(2*iceye["iceye:pulse_bandwidth"]),
            "approx_ground_range_from_slant_m": iceye["sar:resolution_range"] / sin(
                radians(iceye["view:incidence_angle"])
            ),
            "theoretical_angle_based_first_null_m": wavelength/(4*sin(iceye_angle/2)),
        },
    }


if __name__ == "__main__":
    source = json.loads(Path(__file__).with_name("metadata.json").read_text())
    print(json.dumps(run(source), indent=2))
