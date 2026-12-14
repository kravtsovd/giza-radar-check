"""Interpret Alvarez et al. (Science 167, 832-839), Figs. 5b and 8.

All angles are degrees. All rays point from the apparatus back toward the sky.
The local axes use the paper's cardinal labels. A projected map grid may
require a separate grid-convergence correction.
"""

# Fig. 5b's polar axis points north. Flat tangent angles would move the corner rays.
from math import acos, atan2, cos, degrees, hypot, isclose, radians, sin, tau


BIN_COUNT = 30
BIN_SIZE_DEG = 3
MIN_ANGLE_DEG = 45
NULL_HALF_ANGLE_DEG = 35


def bin_angles(row, column):
    """Return theta and phi for zero-based row and column, at the bin center."""
    if not (0 <= row < BIN_COUNT and 0 <= column < BIN_COUNT):
        raise ValueError("row and column must be zero-based indices in [0, 29]")
    return (
        MIN_ANGLE_DEG + BIN_SIZE_DEG * (row + 0.5),
        MIN_ANGLE_DEG + BIN_SIZE_DEG * (column + 0.5),
    )


def ray_enu(theta_deg, phi_deg):
    """Unit back-projection in east, north, up coordinates."""
    theta, phi = radians(theta_deg), radians(phi_deg)
    return -sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi)


def tangent_en(theta_deg, phi_deg):
    """Horizontal meters east and north per meter of vertical rise."""
    east, north, up = ray_enu(theta_deg, phi_deg)
    return east / up, north / up


def angles_from_displacement(east, north, up):
    """Return the paper's angles for a skyward displacement from the detector."""
    if up <= 0:
        raise ValueError("target must lie above the detector")
    return degrees(atan2(hypot(east, up), north)), degrees(atan2(up, -east))


def zenith_angle(theta_deg, phi_deg):
    """Angle from vertical. It differs from theta, whose polar axis is north."""
    east, north, up = ray_enu(theta_deg, phi_deg)
    return degrees(atan2(hypot(east, north), up))


def bin_solid_angle(row):
    """Geometric solid angle in steradians. It is independent of column."""
    theta_deg, _ = bin_angles(row, 0)
    theta_lo = radians(theta_deg - BIN_SIZE_DEG / 2)
    theta_hi = radians(theta_deg + BIN_SIZE_DEG / 2)
    return radians(BIN_SIZE_DEG) * (cos(theta_lo) - cos(theta_hi))


def _sanity_checks():
    def matches(actual, expected):
        return all(isclose(a, e, abs_tol=1e-12) for a, e in zip(actual, expected))

    assert bin_angles(0, 0) == (46.5, 46.5)
    assert bin_angles(14, 14) == (88.5, 88.5)
    assert bin_angles(15, 15) == (91.5, 91.5)
    assert bin_angles(29, 29) == (133.5, 133.5)
    assert matches(ray_enu(90, 90), (0, 0, 1))
    assert matches(ray_enu(0, 90), (0, 1, 0))
    assert matches(ray_enu(90, 0), (-1, 0, 0))
    assert matches(ray_enu(90, 180), (1, 0, 0))
    assert matches(ray_enu(180, 90), (0, -1, 0))
    assert isclose(zenith_angle(45, 45), 60)
    assert isclose(zenith_angle(90, 55), 35)
    centers_inside = 0
    for row in range(BIN_COUNT):
        for column in range(BIN_COUNT):
            theta, phi = bin_angles(row, column)
            ray = ray_enu(theta, phi)
            assert isclose(sum(component**2 for component in ray), 1)
            assert matches(angles_from_displacement(*ray), (theta, phi))
            east, north = tangent_en(theta, phi)
            assert (east > 0) == (column >= 15)
            assert (north > 0) == (row < 15)
            assert isclose(zenith_angle(theta, phi), degrees(acos(ray[2])))
            if zenith_angle(theta, phi) <= NULL_HALF_ANGLE_DEG:
                centers_inside += 1

    illustrative_central_target = angles_from_displacement(-15.6, -4, 40)
    assert matches(tangent_en(*illustrative_central_target), (-0.39, -0.10))
    print("900 direction norms, signs and angular round trips passed.")
    print(f"Geometric bin-center membership in 35-degree cone: {centers_inside}/900.")
    grid_area = BIN_COUNT * sum(bin_solid_angle(row) for row in range(BIN_COUNT))
    cone_area = tau * (1 - cos(radians(NULL_HALF_ANGLE_DEG)))
    print(f"Angular grid area {grid_area:.6f} sr. 35-degree cone area {cone_area:.6f} sr.")
    theta, phi = illustrative_central_target
    print(f"Illustrative base-center target with 40 m rise: theta={theta:.3f}, phi={phi:.3f}.")


if __name__ == "__main__":
    _sanity_checks()

