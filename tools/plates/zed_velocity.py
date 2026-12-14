"""Recalculate the acoustic and survey checks using only the adjacent input JSON."""

# an offset read in section and a physical path difference are separate quantities.
import json
from math import dist, hypot
from pathlib import Path


def polynomial(temperature, coefficients):
    value = 0.0
    for coefficient in reversed(coefficients):
        value = value * temperature + coefficient
    return value


def bisect_increasing(model, target, bounds):
    lower, upper = bounds
    if not model(lower) <= target <= model(upper):
        return None
    for _ in range(60):
        middle = (lower + upper) / 2
        if model(middle) < target:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def run(inputs):
    claim = inputs["claim"]
    speed = claim["speed_m_s"]
    frequency = claim["frequency_hz"]
    length = claim["length_m"]
    models = inputs["properties"]
    marczak = models["marczak"]["coefficients"]
    bilaniuk = models["bilaniuk_wong_148"]["coefficients"]
    pressure = models["belogolskii_sekoyan"]

    def atmospheric_speed(temperature):
        return polynomial(temperature, marczak)

    def pressurized_speed(temperature, pressure_head_m):
        gauge_mpa = pressure_head_m * 0.00980665
        correction = sum(
            polynomial(temperature, coefficients) * gauge_mpa**power
            for power, coefficients in enumerate(pressure["coefficients"], start=1)
        )
        return polynomial(temperature, bilaniuk) + correction

    cold_root = bisect_increasing(atmospheric_speed, speed, (0, 40))
    derivatives = [degree * coefficient for degree, coefficient in enumerate(marczak) if degree]
    temperature_scenarios = []
    for temperature in sorted([cold_root, *inputs["temperatures_c"]]):
        acoustic_speed = atmospheric_speed(temperature)
        wavelength = acoustic_speed / frequency
        temperature_scenarios.append({
            "temperature_c": temperature,
            "speed_m_s": acoustic_speed,
            "wavelength_at_128_hz_m": wavelength,
            "wavelength_minus_displayed_length_m": wavelength - length,
            "frequency_for_displayed_length_hz": acoustic_speed / length,
        })

    pressure_scenarios = []
    for head in inputs["water_heads_m"]:
        speed_at_root = pressurized_speed(cold_root, head)
        pressure_scenarios.append({
            "head_m": head,
            "absolute_mpa": 0.101325 + 0.00980665 * head,
            "speed_m_s_at_marczak_cold_root": speed_at_root,
            "speed_gain_at_fixed_temperature_m_s": (
                speed_at_root - pressurized_speed(cold_root, 0)
            ),
            "temperature_for_claimed_speed_c": bisect_increasing(
                lambda temperature: pressurized_speed(temperature, head), speed, (0, 40)
            ),
        })

    seawater_coefficients = models["chen_millero_at_zero_temperature_and_gauge_pressure"][
        "coefficients"
    ]

    def cold_diluted_seawater_speed(salinity):
        pure_water, linear, three_halves, quadratic = seawater_coefficients
        return pure_water + linear * salinity + three_halves * salinity**1.5 + quadratic * salinity**2

    survey = inputs["survey_in"]
    king = [
        sum(survey["king_wall_east_west_signed"]) / 2,
        sum(survey["king_wall_north_south_signed"]) / 2,
        survey["king_floor"],
    ]
    queen = [
        survey["queen_east_floor_edge"] - survey["queen_floor_length_east_west"] / 2,
        survey["queen_roof_ridge_north_signed"],
        survey["queen_floor_at_niche"],
    ]
    alternative_queen = [
        (survey["queen_east_floor_edge"] + survey["queen_west_ridge_east_signed"]) / 2,
        queen[1],
        queen[2],
    ]
    inch = 0.0254

    def separation(point_a, point_b):
        east, north, up = ((b - a) * inch for a, b in zip(point_a, point_b))
        return {
            "delta_queen_to_king_east_north_up_m": [east, north, up],
            "axial_north_south_m": abs(north),
            "horizontal_plane_m": hypot(east, north),
            "north_south_vertical_section_m": hypot(north, up),
            "three_dimensional_straight_line_m": hypot(east, north, up),
        }

    gallery_foot = survey["gallery_foot"]
    gallery_step_top = survey["gallery_step_top"]
    geometric_route_lower_bound = (
        dist(queen, gallery_foot) + dist(gallery_foot, gallery_step_top)
        + dist(gallery_step_top, king)
    ) * inch

    return {
        "arithmetic": {
            "claimed_speed_over_frequency_m": speed / frequency,
            "speed_required_for_displayed_length_m_s": length * frequency,
            "claimed_speed_minus_required_m_s": speed - length * frequency,
            "at_round_1400_m_s_and_128_hz_m": 1400 / frequency,
            "difference_between_claimed_and_round_speed_wavelengths_m": (speed - 1400) / frequency,
            "local_wavelength_per_speed_m_per_m_s": 1 / frequency,
            "local_wavelength_per_frequency_m_per_hz": -speed / frequency**2,
            "speed_shift_for_1_mm_at_fixed_frequency_m_s": frequency * 0.001,
            "local_frequency_shift_for_1_mm_at_fixed_speed_hz": speed / length**2 * 0.001,
            "local_wavelength_per_celsius_at_cold_solution_m": (
                polynomial(cold_root, derivatives) / frequency
            ),
            "local_wavelength_per_celsius_at_20_c_m": polynomial(20, derivatives) / frequency,
            "frequency_scenarios_at_fixed_claimed_speed": [
                {"frequency_hz": f, "wavelength_m": speed / f} for f in inputs["frequencies_hz"]
            ],
        },
        "water": {
            "temperature_for_claimed_speed_marczak_c": cold_root,
            "temperature_for_required_exact_speed_marczak_c": bisect_increasing(
                atmospheric_speed, length * frequency, (0, 40)
            ),
            "temperature_for_claimed_speed_bilaniuk_wong_148_c": bisect_increasing(
                lambda temperature: polynomial(temperature, bilaniuk), speed, (0, 40)
            ),
            "temperature_for_1400_c_over_nondecreasing_cold_branch_0_to_40": bisect_increasing(
                atmospheric_speed, 1400, (0, 40)
            ),
            "early_slide_speed_minus_marczak_m_s": [
                {"temperature_c": t, "speed_difference_m_s": printed_speed - atmospheric_speed(t)}
                for t, printed_speed in inputs["early_slide_distilled_water_table_c_and_m_s"]
            ],
            "early_slide_temperature_for_claimed_speed_using_linear_interpolation_c": (
                (speed - 1407) / (1449 - 1407) * 10
            ),
            "pressure_scenarios": pressure_scenarios,
            "cold_diluted_seawater_practical_salinity_for_claimed_speed": bisect_increasing(
                cold_diluted_seawater_speed, speed, (5, 40)
            ),
            "temperature_scenarios": temperature_scenarios,
        },
        "geometry": {
            "king_floor_plan_center_east_north_up_in": king,
            "queen_floor_plan_center_east_north_up_in": queen,
            "queen_mixed_height_center_proxy_east_north_up_in": alternative_queen,
            "king_floor_plan_center_east_north_up_m": [value * inch for value in king],
            "queen_floor_plan_center_east_north_up_m": [value * inch for value in queen],
            "floor_center_separation": separation(queen, king),
            "mixed_height_center_proxy_separation": separation(alternative_queen, king),
            "minimum_length_via_two_surveyed_gallery_waypoints_m": geometric_route_lower_bound,
        },
    }


if __name__ == "__main__":
    inputs = json.loads(Path(__file__).with_name("zed_velocity_inputs.json").read_text())
    print(json.dumps(run(inputs), indent=2))
