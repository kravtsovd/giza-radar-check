"""Calculate geometry-based limits for idealized SAR vibration measurements."""

from datetime import datetime
import json
from math import ceil, cos, degrees, factorial, log10, pi, radians, sin, sqrt
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
C = 299792458
FC_SENTINEL_HZ = 5.405e9
FC_NISAR_HZ = 1.257e9
AZ_BAND_IW2_HZ = 313
RANGE_BAND_IW2_HZ = 48.3e6
AZ_IW2_METRES = 22.7
TOPS_MAX_AZ_STEERING_DEG = 0.6
ANTENNA_BEAM_WIDTH_AZ_DEG = 0.23
SENTINEL_INSTRUMENT_PRF_DESIGN_HZ = (1000, 3000)
NISAR_AZ_METRES = 7.0
NISAR_REFLECTOR_METRES = 12.0
NISAR_ALTITUDE_METRES = 747000
NISAR_LEFT_LOOK_ANGLES = (33, 47)
NISAR_NOMINAL_SPEED = 7500
SWEEP_RATE = 21


def phase_amplitude(carrier, displacement):
    return 4*pi*displacement*carrier/C


def j1(z):
    # Stable far inside the small phase-amplitude regime used here.
    return sum((-1)**k * (z/2)**(2*k+1) / (factorial(k)*factorial(k+1)) for k in range(6))


def sphere_slant(inc):
    r = 6371000
    cos_i = cos(radians(inc))
    return sqrt((r + NISAR_ALTITUDE_METRES)**2 - r*r*(1-cos_i*cos_i)) - r*cos_i


def span(orbit, key):
    nums = [r["geometry_75m"][key] for r in orbit]
    return {"minimum": min(nums), "median": median(nums), "maximum": max(nums)}


def main():
    orbit = [r for r in json.loads((HERE/"orbit-geometry.json").read_text())["rows"] if "geometry_75m" in r]
    g = lambda field: span(orbit, field)
    doppler = g("stationary_doppler_rate_magnitude_hz_per_s")
    observed_time = AZ_BAND_IW2_HZ/doppler["median"]
    slant = g("range_m")["median"]
    speed = g("ecef_speed_m_per_s")["median"]
    # Differentiation of r·v=0 along an approximately along-track ground axis
    # gives ground-projected zero-Doppler speed as R*R'' / projected speed.
    ground_v = slant * (doppler["median"]*(C/FC_SENTINEL_HZ)/2) / speed
    per_signal_hz = []
    for frequency in (2.0, 2.6, 5.0, 10.0, 30.0, 34.0, 100.0, 156.5, 240.0):
        looks = ceil(2*frequency*observed_time)
        per_signal_hz.append({
            "vibration_hz": frequency,
            "cycles_in_sentinel_target_aperture": frequency * observed_time,
            "ideal_first_sideband_ground_azimuth_offset_m": ground_v * frequency / doppler["median"],
            "minimum_uniform_independent_looks_for_nyquist": looks,
            "ideal_subaperture_az_resolution_m_at_minimum_looks": AZ_IW2_METRES * looks,
        })
    radar_ranges = [sphere_slant(x) for x in NISAR_LEFT_LOOK_ANGLES]
    nisar_lambda = C/FC_NISAR_HZ
    nisar_t = [nisar_lambda*r/(2*NISAR_NOMINAL_SPEED*NISAR_AZ_METRES) for r in radar_ranges]
    nisar_reflector_ill = [nisar_lambda*r/(NISAR_REFLECTOR_METRES*NISAR_NOMINAL_SPEED) for r in radar_ranges]
    phase_table = []
    for amplitude_mm in (0.01, 0.1, 1.0):
        for label, carrier in (("Sentinel-1 C", FC_SENTINEL_HZ), ("NISAR L", FC_NISAR_HZ)):
            phase = phase_amplitude(carrier, amplitude_mm / 1e3)
            power_ratio_db = 20 * log10(abs(j1(phase)))
            phase_table.append({"mission_band": label, "LOS_peak_displacement_mm": amplitude_mm,
                                "radians": phase, "degrees": degrees(phase),
                                "small_modulation_first_sideband_dBc_approx": power_ratio_db})
    shift_seconds = []
    for r in orbit:
        z = [
            datetime.fromisoformat(r[k]["zero_doppler_utc"])
            for k in ("sensitivity_0m", "geometry_75m", "sensitivity_225m")
        ]
        shift_seconds.append((max(z)-min(z)).total_seconds())
    out = {
        "conditional_only": "No complex target samples or field shot timestamps were used.",
        "sentinel": {
            "orbit_count": len(orbit),
            "carrier_hz": FC_SENTINEL_HZ,
            "wavelength_m": C/FC_SENTINEL_HZ,
            "range_m": g("range_m"),
            "two_way_range_time_s": g("two_way_range_time_s"),
            "look_azimuth_toward_satellite_deg": g("azimuth_toward_satellite_deg_clockwise_from_north"),
            "incidence_deg": g("incidence_from_ellipsoid_normal_deg"),
            "stationary_doppler_rate_magnitude_hz_per_s": doppler,
            "ground_zero_doppler_speed_linearized_m_s": ground_v,
            "max_geometric_time_change_between_0_225m_height_ms": 1000 * max(shift_seconds),
            "nominal_IW2_az_width_m": AZ_IW2_METRES,
            "nominal_IW2_processed_target_doppler_bandwidth_hz": AZ_BAND_IW2_HZ,
            "nominal_IW2_range_bandwidth_hz": RANGE_BAND_IW2_HZ,
            "nominal_IW2_slant_range_resolution_m_c_over_2b": C/(2*RANGE_BAND_IW2_HZ),
            "nominal_effective_target_aperture_s": observed_time,
            "nominal_physical_azimuth_beam_width_deg": ANTENNA_BEAM_WIDTH_AZ_DEG,
            "nominal_physical_azimuth_beam_width_m_at_slant": slant*radians(ANTENNA_BEAM_WIDTH_AZ_DEG),
            "instrument_prf_design_hz_not_scene_measurement": SENTINEL_INSTRUMENT_PRF_DESIGN_HZ,
            "nominal_max_azimuth_steering_deg": TOPS_MAX_AZ_STEERING_DEG,
            "nominal_squint_time_scale_s": (2*speed*sin(radians(TOPS_MAX_AZ_STEERING_DEG))
                                                  / ((C/FC_SENTINEL_HZ)*doppler["median"])),
            "nominal_fourier_scale_hz": 1/observed_time,
            "Hz_change_in_BR_like_sweep_during_target_aperture": SWEEP_RATE*observed_time,
            "nominal_IW2_ground_range_resolution_m_at_observed_incidence": C/(2*RANGE_BAND_IW2_HZ*sin(radians(g("incidence_from_ellipsoid_normal_deg")["median"]))),
            "azimuth_and_sublook_examples": per_signal_hz,
        },
        "nisar_design_estimates": {
            "carrier_hz": FC_NISAR_HZ,
            "wavelength_m": nisar_lambda,
            "incidence_deg_illustrative_range": NISAR_LEFT_LOOK_ANGLES,
            "slant_m_sphere_geometry": radar_ranges,
            "nominal_az_res_m": NISAR_AZ_METRES,
            "range_bandwidth_hz_main_and_side_catalog": [40e6, 5e6],
            "unweighted_nominal_slant_range_resolution_m": [C/(2*a) for a in (40e6, 5e6)],
            "estimated_ideal_aperture_s_from_range_and_azimuth_resolution": nisar_t,
            "estimated_illumination_s_order_of_magnitude_from_reflector": nisar_reflector_ill,
            "estimated_fourier_bin_scale_hz": [1/a for a in nisar_t[::-1]],
            "Hz_change_in_BR_like_sweep_during_nominal_aperture": [SWEEP_RATE*a for a in nisar_t],
        },
        "phase_and_isolated_point_sideband_examples": phase_table,
    }
    (HERE/"vibration-limits.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
