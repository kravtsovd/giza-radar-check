"""Forward transmission estimates for Khafre. Run with python3 transport.py."""

from bisect import bisect_right
from math import atan2, degrees, exp, hypot, isclose, log, log1p, radians, sqrt, tan


EAST_M, NORTH_M = 15.5, 4.0
HALF_BASE_M = 215.3 / 2
TOP_M = 136.4
BATTER = 1 / tan(radians(53 + 10 / 60))
DENSITY_G_CM3 = 2.2
IRON_DENSITY_G_CM3 = 7.874
IRON_DEPTH_M = 1.2

# PDG 2024 CSDA, table columns 1 and 9, converted from MeV to GeV.
# R is the mass thickness in g/cm^2. Bulk stone density is applied separately.
CALCIUM_CARBONATE = (
    (1.2, 663.7), (1.4, 771.9), (1.7, 931.7), (2.0, 1089), (2.5, 1347),
    (3.0, 1600), (20, 9361), (25, 11510), (30, 13620), (35, 15700),
    (40, 17750), (45, 19770), (50, 21770), (55, 23750), (60, 25700),
    (70, 29550), (80, 33330), (90, 37030), (100, 40670), (120, 47750),
    (140, 54600), (170, 64470), (200, 73900),
)
IRON = ((1.4, 888.5), (1.7, 1070), (2.0, 1248), (2.5, 1539))


def interpolate(value, xs, ys):
    index = bisect_right(xs, value)
    if not (xs[0] <= value <= xs[-1]):
        raise ValueError(f"{value} outside tabulated range")
    if index == len(xs):
        return ys[-1]
    fraction = (value - xs[index - 1]) / (xs[index] - xs[index - 1])
    return ys[index - 1] + fraction * (ys[index] - ys[index - 1])


def ray_geometry(rise_m, detector_z_m=0):
    """Return cos zenith and vertical path to the first exterior surface."""
    horizontal = hypot(EAST_M, NORTH_M)
    zenith_cos = rise_m / hypot(rise_m, horizontal)
    exits = [TOP_M - detector_z_m]
    for offset in (EAST_M, NORTH_M):
        axis_slope = -offset / rise_m
        for side in (-1, 1):
            slope = BATTER + side * axis_slope
            if slope > 0:
                exits.append((HALF_BASE_M - BATTER * detector_z_m - side * offset) / slope)
    return zenith_cos, min(exits)


def range_factor(vertical_path_m, vertical_air_m, exponent):
    return (1 - vertical_air_m / vertical_path_m) ** (-exponent)


def surface_flux(energy_gev, zenith_cos):
    """Guan et al. (2015), Eq. 2, Eq. 3 and Table 1."""
    c = zenith_cos
    p1, p2, p3, p4, p5 = 0.102573, -0.068287, 0.958633, 0.0407253, 0.817285
    c_star = sqrt((c * c + p1 * p1 + p2 * c**p3 + p4 * c**p5)
                  / (1 + p1 * p1 + p2 + p4))
    softened_energy = energy_gev + 3.64 / c_star**1.29
    pion = 1 / (1 + 1.1 * energy_gev * c_star / 115)
    kaon = 0.054 / (1 + 1.1 * energy_gev * c_star / 850)
    return 0.14 * softened_energy**-2.7 * (pion + kaon)


def integral_flux(energy_gev, zenith_cos, steps=480):
    """Log-energy midpoint quadrature up to 100 TeV."""
    lo = log(energy_gev)
    step = (log(100_000) - lo) / steps
    integral = 0.0
    for index in range(steps):
        energy = exp(lo + (index + 0.5) * step)
        integral += energy * surface_flux(energy, zenith_cos)
    return integral * step


def minimum_residual_column(zenith_cos):
    """Range in limestone equivalent to crossing the downstream iron."""
    rock_energies, rock_ranges = tuple(zip(*CALCIUM_CARBONATE))
    iron_energies, iron_ranges = tuple(zip(*IRON))
    iron_column = 100 * IRON_DENSITY_G_CM3 * IRON_DEPTH_M / zenith_cos
    post_rock_energy = interpolate(iron_column, iron_ranges, iron_energies)
    return interpolate(post_rock_energy, rock_energies, rock_ranges)


def surface_threshold(vertical_rock_m, zenith_cos, density=DENSITY_G_CM3, iron=True):
    """Energy that can cross the rock and then also fire the bottom counter."""
    rock_energies, rock_ranges = tuple(zip(*CALCIUM_CARBONATE))
    column = 100 * density * vertical_rock_m / zenith_cos
    if iron:
        column += minimum_residual_column(zenith_cos)
    return interpolate(column, rock_ranges, rock_energies)


def slab_air_in_ray(rise, total_air, radius, gap_m=1, slabs=5):
    """Vertical metres intersected in ideal coaxial discs with equal spacing."""
    half_acceptance_rise = radius * rise / hypot(EAST_M, NORTH_M)
    slab_thickness = total_air / slabs
    stack_height = total_air + (slabs - 1) * gap_m
    first_start = -stack_height / 2
    air = 0.0
    for index in range(slabs):
        slab_lo = first_start + index * (slab_thickness + gap_m)
        air += max(0, min(slab_lo + slab_thickness, half_acceptance_rise)
                   - max(slab_lo, -half_acceptance_rise))
    return air


def required_counts(fraction, sigma=5):
    """Ideal Asimov event count for an exactly known Poisson background."""
    return sigma**2 / (2 * ((1 + fraction) * log1p(fraction) - fraction))


def proposal_scatter(residual_mwe, intervening_mwe):
    """Projected scattering angle in degrees from Note 544 (1965), Eq. B-5."""
    return degrees(0.147 * sqrt(1 / residual_mwe - 1 / (residual_mwe + intervening_mwe)))


def main():
    print("Central ray to pyramid axis. Baseline assumed filled with solid rock.")
    print("rise  zenith  exit-rise  rock-path  vertical-air  ray-air  deficit(g/cm2)  "
          "vintage % excess (2.0,2.1)  modern % excess [range]  dense % deficit")
    for rise in (25, 30, 40):
        zenith_cos, path_vertical = ray_geometry(rise)
        zenith = degrees(atan2(sqrt(1 - zenith_cos**2), zenith_cos))
        path = path_vertical / zenith_cos
        threshold = surface_threshold(path_vertical, zenith_cos)
        baseline_flux = integral_flux(threshold, zenith_cos)
        ideal_counts = []
        for vertical_air in (5, 10, 18):
            air_threshold = surface_threshold(path_vertical - vertical_air, zenith_cos)
            modern_fraction = integral_flux(air_threshold, zenith_cos) / baseline_flux - 1
            scenarios = []
            for depth in (0, -3.55):
                cos_angle, vertical_path = ray_geometry(rise, depth)
                for density in (1.8, 2.2, 2.6):
                    for iron in (False, True):
                        solid = surface_threshold(vertical_path, cos_angle, density, iron)
                        cavity = surface_threshold(vertical_path - vertical_air, cos_angle, density, iron)
                        scenarios.append(integral_flux(cavity, cos_angle) / integral_flux(solid, cos_angle) - 1)
            lo, hi = min(scenarios), max(scenarios)
            vintage = 100 * (range_factor(path_vertical, vertical_air, 2.1) - 1)
            vintage_square = 100 * (range_factor(path_vertical, vertical_air, 2.0) - 1)
            dense = 100 * (1 - range_factor(path_vertical, -vertical_air, 2.1))
            assert 0 < modern_fraction and lo <= modern_fraction <= hi
            ideal_counts.append(round(required_counts(modern_fraction)))
            print(f"{rise:4d}  {zenith:6.2f}  {path_vertical:9.2f}  {path:9.2f}  "
                  f"{vertical_air:12d}  {vertical_air/zenith_cos:7.2f}  "
                  f"{100*DENSITY_G_CM3*vertical_air/zenith_cos:7.0f}  "
                  f"{vintage_square:10.2f}, {vintage:5.2f}  "
                  f"{100*modern_fraction:8.2f} [{100*lo:5.2f}, {100*hi:5.2f}]  {dense:6.2f}")
            assert isclose(integral_flux(air_threshold, zenith_cos, 1920),
                           integral_flux(air_threshold, zenith_cos), rel_tol=0.001)
        low_residual = minimum_residual_column(zenith_cos) / 100
        high_residual = low_residual + 5 * DENSITY_G_CM3 / zenith_cos
        intervening = rise * DENSITY_G_CM3 / zenith_cos
        scatter_range = (proposal_scatter(high_residual, intervening),
                         proposal_scatter(low_residual, intervening))
        print(f"      Modern solid surface threshold {threshold:.2f} GeV. "
              f"Proposal projected angle scale for extra muons "
              f"at 5 m air: {scatter_range[0]:.2f}-{scatter_range[1]:.2f} degrees.")
        clipped_air = [slab_air_in_ray(rise, thickness, 3) for thickness in (5, 10, 18)]
        clipped_excess = [100 * (range_factor(path_vertical, air, 2.1) - 1)
                          for air in clipped_air]
        print("      5 finite discs (3 m radius, 1 m gaps):")
        print(f"           intersected vertical air {[round(air, 2) for air in clipped_air]} m")
        print(f"           vintage excess {[round(excess, 2) for excess in clipped_excess]}%.")
        assert isclose(slab_air_in_ray(rise, 18, 100), 18)
        print(f"      Ideal 5-sigma baseline counts for 5/10/18 m: {ideal_counts}.")
    assert range_factor(100, 0, 2.1) == 1
    assert isclose(range_factor(100, 5, 2), 1/(0.95**2))
    assert required_counts(0.1) > required_counts(0.2)
    assert abs(radians(proposal_scatter(22, 200 - 22)) * 1000 - 30) < 1


if __name__ == "__main__":
    main()
