"""Independent numerical checks of the CSG specification and dimensional readings."""

import json
from math import asin, cos, degrees, pi, radians, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sinc(x):
    return 1.0 if x == 0 else sin(pi * x) / (pi * x)


def half_power_full_width(a):
    lo, hi = 0.0, 1.0
    for _ in range(45):
        x = (lo + hi) / 2
        response = sinc(x) + (1 - a) * (sinc(x - 1) + sinc(x + 1)) / (2 * a)
        if response > 1 / sqrt(2):
            lo = x
        else:
            hi = x
    return lo + hi


def geometry(off_nadir_deg, radius_km, altitude_km):
    eta = radians(off_nadir_deg)
    orbit = radius_km + altitude_km
    incidence = asin(orbit * sin(eta) / radius_km)
    slant = orbit * cos(eta) - radius_km * cos(incidence)
    return degrees(incidence), slant


def numerics(evidence):
    raw = evidence["parameters"]
    asi = raw["asi"]
    paper = raw["journal"]
    radius_km, altitude_km = asi["earth_radius_assumed_km"], asi["orbital_mean_altitude_km"]
    c = 299792458
    wavelength = c / paper["carrier_hz"]
    nominal_slant_resolution = c / (2 * paper["chirp_bandwidth_hz"])
    no_weight = half_power_full_width(1.0)
    hamming_example = half_power_full_width(0.54)
    v = paper["platform_speed_m_s"]
    B = paper["doppler_bandwidth_hz"]

    def at_range(slant_km):
        slant_m = 1000 * slant_km
        r = wavelength * slant_m / 2
        return {
            "slant_km": round(slant_km, 3),
            "x_band_point_target_azimuth_rayleigh_at_12_6_km_m": [round(r / a, 4) for a in (12000, 6000)],
            "x_band_point_target_azimuth_rectangular_half_power_at_12_6_km_m": [
                round(no_weight * r / a, 4) for a in (12000, 6000)
            ],
            "aperture_for_0p8_m_rayleigh_azimuth_km": round(r / 0.8 / 1000, 3),
            "model_vertical_m_for_v6000_R_and_lambda_A": {
                "lambda_0p24_A84km": round(0.24 * slant_m / (2 * 84000), 4),
                "lambda_0p24_A42km": round(0.24 * slant_m / (2 * 42000), 4),
                "lambda_0p48_A84km": round(0.48 * slant_m / (2 * 84000), 4),
                "lambda_0p48_A42km": round(0.48 * slant_m / (2 * 42000), 4),
            },
        }

    table = {}
    for beam, angles in asi["off_nadir_deg_near_center_far"].items():
        geoms = [geometry(eta, radius_km, altitude_km) for eta in angles]
        inc_deg, slant_km = geoms[1]
        table[beam] = at_range(slant_km)
        table[beam].update({
            "incidence_deg_near_center_far": [round(inc, 3) for inc, _ in geoms],
            "slant_km_near_center_far": [round(slant, 3) for _, slant in geoms],
            "ideal_ground_range_rayleigh_from_400MHz_and_center_incidence_m": round(
                nominal_slant_resolution / sin(radians(inc_deg)), 4
            ),
            "flat_ground_spacing_if_slant_range_spacing_were_0p8_m": round(0.8 / sin(radians(inc_deg)), 4),
        })

    result = {
        "rf_wavelength_m": round(wavelength, 8),
        "ideal_slant_range_rayleigh_from_400MHz_m": round(nominal_slant_resolution, 6),
        "half_power_width_normalized_by_v_over_B": [round(no_weight, 6), round(hamming_example, 6)],
        "x_band_azimuth_by_doppler_rectangular_and_hamming_half_power_m": {
            "full_22khz": [round(v / B * x, 4) for x in (no_weight, hamming_example)],
            "half_11khz": [round(2 * v / B * x, 4) for x in (no_weight, hamming_example)],
        },
        "beam_geometry_spherical_estimate": table,
        "journal_650km_slant_substitution": at_range(650),
        "slant_range_which_gives_0p8m_rayleigh_for_12km_km": round(0.8 * 2 * 12000 / wavelength / 1000, 3),
        "grid_example_if_spatial_band_is_halved_and_then_critically_decimated_by_two_m": {
            mode: [spacing, round(2 * spacing, 3)] for mode, spacing in asi["scs_line_spacing_m"].items()
        },
        "grid_example_if_band_is_halved_and_ifft_length_kept_m": {
            mode: [spacing, spacing] for mode, spacing in asi["scs_line_spacing_m"].items()
        },
        "paper_15s_times_7km_s_full_and_half_km": [105.0, 52.5],
        "time_for_84km_at_7km_s_s": 12.0,
        "published_1_vs_later_1p6_for_same_pixel_count_scale_ratio": 1.6,
    }
    assert 59.5 < table["048"]["incidence_deg_near_center_far"][1] < 59.8
    assert result["journal_650km_slant_substitution"]["model_vertical_m_for_v6000_R_and_lambda_A"]["lambda_0p24_A84km"] == 0.9286
    assert result["grid_example_if_band_is_halved_and_ifft_length_kept_m"]["S2C"] == [0.56, 0.56]
    return result


evidence = json.loads((HERE / "source_readings.json").read_text())
evidence["computed"] = numerics(evidence)
(HERE / "survey.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
