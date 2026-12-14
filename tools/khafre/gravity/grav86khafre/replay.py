#!/usr/bin/env python3
"""Gravity response of the Khafre claim on the historically surveyed interior."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import cos, hypot, pi, sin, sqrt
from pathlib import Path
import csv
import json

G = 6.67430e-11
UGAL = 1e8
HOST = 2300
CUBE_CENTERS = [(30, -11), (-50, -11)]
SHAFT_CENTERS = [
    (24.9553, -91.4878), (-50.3800, -95.9680), (31.9710, -41.2443),
    (-47.1375, -46.6637), (25.1616, 1.1252), (-48.2463, 7.4254),
    (16.6484, 68.1227), (-41.0288, 82.3049),
]
PASSAGE_E = 12.45
FLOOR_Z = -3.55
N_ENDS = (1.9, 64.86)


@lru_cache
def gauss(order):
    """Gauss-Legendre points and weights on [-1, 1]."""
    result = []
    for i in range(order):
        root = cos(pi * (i + .75) / (order + .5))
        for _ in range(12):
            previous, polynomial = 1.0, root
            for degree in range(2, order + 1):
                previous, polynomial = polynomial, (
                    (2 * degree - 1) * root * polynomial - (degree - 1) * previous
                ) / degree
            derivative = order * (previous - root * polynomial) / (1 - root**2)
            update = polynomial / derivative
            root -= update
            if abs(update) < 1e-15:
                break
        result.append((root, 2 / ((1 - root**2) * derivative**2)))
    return result


def cube_columns(centers, side, order):
    half = side / 2
    return [(cx + half*x, cy + half*y, half**2*wx*wy)
            for cx, cy in centers for (x, wx), (y, wy) in product(gauss(order), repeat=2)]


def shaft_columns(centers, radius, order):
    columns = []
    for cx, cy in centers:
        for x, weight in gauss(order):
            r = radius * (1 + x) / 2
            disk_weight = weight * radius / 2 * r * (2*pi / (order*4))
            for index in range(order*4):
                angle = 2*pi * index / (order*4)
                columns.append((cx + r*cos(angle), cy + r*sin(angle), disk_weight))
    return columns


def field(at, columns, top, bottom, contrast):
    """Signed down gravity in microgals, from exact integration in depth."""
    e, n, z = at
    shallow, deep = z + top, z + bottom
    total = 0.0
    for sx, sy, area in columns:
        r2 = (e-sx)**2 + (n-sy)**2
        total += area * (1/sqrt(r2 + shallow**2) - 1/sqrt(r2 + deep**2))
    return total * G * contrast * UGAL


def cube_masses(centers, side, center_depth, order):
    half = side / 2
    return [(x, y, center_depth + half*z, -HOST*area*half*w)
            for x, y, area in cube_columns(centers, side, order)
            for z, w in gauss(order)]


def equivalent_sigma(e, n, shallow_depth, masses):
    """Signed areal density of the exact equivalent source plane (untruncated)."""
    result = 0.0
    for sx, sy, depth, dm in masses:
        a = depth - shallow_depth
        r2 = (e-sx)**2 + (n-sy)**2
        result += dm*a / (2*pi*(r2 + a*a)**1.5)
    return result


def geopotential_and_plumb(at, masses):
    e, n, z = at
    potential, ge, gn = 0.0, 0.0, 0.0
    for sx, sy, depth, mass in masses:
        to_e, to_n = sx-e, sy-n
        distance = sqrt(to_e**2 + to_n**2 + (depth+z)**2)
        potential += G*mass / distance
        ge += G*mass*to_e / distance**3
        gn += G*mass*to_n / distance**3
    return (potential / 9.81 * 1_000,
            sqrt(ge*ge + gn*gn) / 9.81 * 180/pi * 3600)


def samples(lower, upper, intervals):
    return [lower + (upper-lower)*index/intervals for index in range(intervals+1)]


def solve(matrix, solution):
    """Gauss-Jordan elimination with pivoting for the small trend fit."""
    augmented = [row + [value] for row, value in zip(matrix, solution)]
    for pivot in range(len(solution)):
        largest = max(range(pivot, len(solution)), key=lambda i: abs(augmented[i][pivot]))
        augmented[pivot], augmented[largest] = augmented[largest], augmented[pivot]
        row = augmented[pivot]
        augmented[pivot] = [value/row[pivot] for value in row]
        for index, other in enumerate(augmented):
            if index != pivot:
                scale = other[pivot]
                augmented[index] = [value-scale*part for value, part in zip(other, augmented[pivot])]
    return [row[-1] for row in augmented]


def span(values):
    return max(values)-min(values)


def profile_summary(north, values):
    coords = [(2*n-north[0]-north[-1])/(north[-1]-north[0]) for n in north]
    output = {"first_uGal": values[0], "last_uGal": values[-1],
              "mean_uGal": sum(values)/len(values), "raw_span_uGal": span(values)}
    for term in (1, 2):
        powers = [sum(x**power for x in coords) for power in range(2*term+1)]
        slopes = solve([[powers[i+j] for j in range(term+1)] for i in range(term+1)],
                       [sum(y*x**i for x, y in zip(coords, values)) for i in range(term+1)])
        residual = [y-sum(a*x**i for i, a in enumerate(slopes)) for x, y in zip(coords, values)]
        output[f"degree_{term}_residual_span_uGal"] = span(residual)
    middle = len(values)//2
    if len(values) % 2:
        output["center_minus_endpoint_mean_uGal"] = values[middle] - (values[0]+values[-1])/2
    return output


def cube_uniform_limits(depth, max_sensor_below, length, mass):
    """Horizontal bounds along any level line segment, independent of plan placement."""
    nearest = depth - max_sensor_below
    gradient = 1.5 / 1.25**2.5 * G * mass * UGAL / nearest**3
    max_curvature = 3 * G * mass * UGAL / nearest**4
    return {
        "minimum_vertical_separation_m": nearest,
        "g_difference_uGal_bound": length*gradient,
        "height_derivative_uGal_per_m_bound": 2*G*mass*UGAL/nearest**3,
        "linear_interpolation_error_uGal_bound": max_curvature*length**2/8,
        "linear_interpolation_residual_span_uGal_bound": max_curvature*length**2/4,
    }


def equivalent_tail_bound(radius, uppermost, lowermost, sensor_radius, masses):
    """Bound g loss from cutting an equivalent layer off at a radius from (0,0)."""
    tail_mass = sum(abs(dm) * (depth-uppermost)
                    / hypot(depth-uppermost, radius-hypot(e,n))
                    for e,n,depth,dm in masses)
    return G * UGAL * tail_mass * lowermost / (radius-sensor_radius)**3


def equivalent_axis_validation(depth, layer_depth):
    """Integrate an independent one-point equivalent layer over its whole plane."""
    sensitivity = 0.0
    separation = depth-layer_depth
    for t, weight in gauss(40):
        u = (1+t)/2
        radius = separation*u/(1-u)
        dr_du = separation/(1-u)**2
        sigma = separation / (2*pi*(radius**2 + separation**2)**1.5)
        field_kernel = layer_depth/(radius**2 + layer_depth**2)**1.5
        sensitivity += sigma*field_kernel*2*pi*radius*dr_du*weight/2
    return sensitivity*depth**2-1


def main():
    here = Path(__file__).resolve().parent
    coordinates = samples(*N_ENDS, 126)
    points = [(PASSAGE_E, n, FLOOR_Z) for n in coordinates]
    names = {}
    codes = {}

    def add(key, columns, top, bottom, contrast):
        codes[key] = columns, top, bottom, contrast
        names[key] = [field(at, *codes[key]) for at in points]

    for depth in (568, 608, 648):
        add(f"cubes_80m_air_roof_{depth}", cube_columns(CUBE_CENTERS, 80, 8), depth, depth+80, -HOST)
    for side in (60, 100):
        add(f"cubes_{side}m_air_roof_648", cube_columns([(-10+side/2, -11), (-10-side/2, -11)], side, 8),
            648, 648+side, -HOST)
    for fill in (1000, 1800, 2200):
        add(f"cubes_80m_fill_{fill}_roof_648", cube_columns(CUBE_CENTERS, 80, 8), 648, 728, fill-HOST)
    add("cubes_80m_air_roof_648_shifted_35m_east_35m_north",
        cube_columns([(e+35, n+35) for e, n in CUBE_CENTERS], 80, 8), 648, 728, -HOST)

    for radius in (2, 5, 10):
        columns = shaft_columns(SHAFT_CENTERS, radius, 6)
        for top in (20, 50, 100, 400, 600):
            add(f"shafts_radius_{radius}_air_{top}_to_648", columns, top, 648, -HOST)
    columns = shaft_columns(SHAFT_CENTERS, 10, 6)
    add("shafts_radius_10_water_20_to_648", columns, 20, 648, 1000-HOST)
    add("shafts_radius_10_fill_1800_20_to_648", columns, 20, 648, 1800-HOST)
    add("shafts_radius_10_fill_2200_20_to_648", columns, 20, 648, 2200-HOST)
    add("shafts_radius_10_air_20_to_600", columns, 20, 600, -HOST)
    names["shafts_radius_10_air_648_minus_600"] = [
        a-b for a, b in zip(names["shafts_radius_10_air_20_to_648"], names["shafts_radius_10_air_20_to_600"])
    ]
    names["combined_air_shafts_depth_20_to_648_and_cubes_roof_648"] = [
        a+b for a,b in zip(names["shafts_radius_10_air_20_to_648"], names["cubes_80m_air_roof_648"])
    ]
    spacing = {}
    for intervals in (2, 4, 6, 16, 64):
        ns = samples(*N_ENDS, intervals)
        spacing[str(intervals+1)] = {
            name: profile_summary(ns, [field((PASSAGE_E,n,FLOOR_Z), *codes[name]) for n in ns])
            for name in ("cubes_80m_air_roof_648", "shafts_radius_10_air_20_to_648")
        }

    geometry_patch = defaultdict(list)
    for e, z in product((1.2, 12.45, 15.4), (FLOOR_Z, FLOOR_Z+1)):
        for name in ("cubes_80m_air_roof_648", "shafts_radius_10_air_20_to_648"):
            geometry_patch[name].append({"e_m": e, "z_m": z, **profile_summary(
                coordinates, [field((e,n,z), *codes[name]) for n in coordinates])})
    # The short 27 m line is an explicitly illustrative subset, not a station inventory.
    short_ns = samples(18, 45, 54)
    short_profile = {name: profile_summary(short_ns,
        [field((PASSAGE_E,n,FLOOR_Z), *codes[name]) for n in short_ns])
        for name in ("cubes_80m_air_roof_648", "shafts_radius_10_air_20_to_648")}

    max_cube_difference = 0.0
    max_shaft_difference = 0.0
    for point in points[::8]:
        max_cube_difference = max(max_cube_difference, abs(
            field(point, cube_columns(CUBE_CENTERS, 80, 16), 648, 728, -HOST)
            - field(point, *codes["cubes_80m_air_roof_648"])
        ))
        max_shaft_difference = max(max_shaft_difference, abs(
            field(point, shaft_columns(SHAFT_CENTERS, 10, 12), 20, 648, -HOST)
            - field(point, *codes["shafts_radius_10_air_20_to_648"])
        ))
    on_axis = 2*pi*G*(-HOST)*UGAL*(
        (648-20)+sqrt(20**2+10**2)-sqrt(648**2+10**2))
    shaft_calc = field((0,0,0), shaft_columns([(0,0)], 10, 8), 20, 648, -HOST)
    assert abs(shaft_calc-on_axis) < 1e-8
    assert max_cube_difference < 1e-8 and max_shaft_difference < 1e-5
    equivalent_error = equivalent_axis_validation(688, 100)
    assert abs(equivalent_error) < 1e-8

    bounds = {str(roof): {str(length): cube_uniform_limits(roof, 4, length, 2*HOST*80**3)
                         for length in (27, 63, 65, 100)} for roof in (568,608,648)}
    masses = cube_masses(CUBE_CENTERS, 80, 688, 6)
    layer_depth, layer_thickness = 100, 20
    density_samples = {
        str((x,y)): sum(equivalent_sigma(x,y,layer_depth+layer_thickness/2*t,masses)*w
                        for t,w in gauss(6))/(2*layer_thickness)
        for x,y in ((-10,-11), (0,0), (100,0), (400,0), (800,0), (1000,0))
    }
    regional_examples = {}
    for name, at in {"pyramid_center": (0,0,0),
                     "nearby_BGI_coordinate_only_approx": (212,767,0),
                     "farther_BGI_coordinate_only_approx": (-77,2657,0),
                     "SRI1_approx": (4794,2966,-50)}.items():
        geoid, plumb = geopotential_and_plumb(at, masses)
        regional_examples[name] = {"ENz_m": at, "cubes_uGal": field(at,*codes["cubes_80m_air_roof_648"]),
                                   "ideal_geoid_delta_mm": geoid, "plumb_abs_arcsec": plumb}
    geo_grid = [geopotential_and_plumb((e, 0, 0), masses) for e in range(-1500,1501,25)]
    output = {
        "measurement_status": "All computed values are predictions. See evidence.json for field observations and provenance.",
        "model": {"density_kg_m3": HOST, "shaft_centers_EN_m": SHAFT_CENTERS,
                  "cube_80m_centers_EN_m": CUBE_CENTERS, "modeled_interior_axis_E_m": PASSAGE_E,
                  "modeled_interior_Z_m": FLOOR_Z, "modeled_N_bounds_m": N_ENDS,
                  "units": "microgal (1e-8 m/s^2), positive down", "mass_deficit_two_dry_80m_cubes_kg": 2*HOST*80**3},
        "dense_interior_profile": {name: profile_summary(coordinates, values) for name, values in names.items()},
        "station_spacing_sensitivity": spacing,
        "short_27m_profile_illustrative_only": short_profile,
        "cross_section_height_sensitivity": geometry_patch,
        "uniform_level_line_bounds_two_80m_cubes_by_roof_then_length_m": bounds,
        "gravity_equivalent_100m_layer": {"layer_thickness_m": layer_thickness,
            "center_depth_m": layer_depth, "density_perturbation_at_EN_samples_kg_m3": density_samples,
            "finite_thickness_note": "Top to bottom density equals the corresponding depth-specific exact screen divided by thickness. Values reported as depth averages. The screen extends to infinity and has finite mass.",
            "max_error_from_truncating_layer_for_base_level_stations_within_1_km_uGal":
                {str(radius): equivalent_tail_bound(radius, 90, 110, 1000, masses)
                 for radius in (2000, 3000, 4000, 5000)}},
        "near_surface_scales": {
            "standard_free_air_scale_uGal_per_cm": 3.086,
            "infinite_slab_0_1m_equivalent_water_uGal": 2*pi*G*1000*.1*UGAL,
            "example_10m_by_10m_by_1m_slab_density_deficit_500_kg_m3_top_5m_directly_overhead_uGal":
                field((0,0,0), cube_columns([(0,0)],10,16), 5, 6, -500),
        },
        "geodetic_scale": regional_examples,
        "line_peak_plumb_arcsec": max(angle for _,angle in geo_grid),
        "validation": {"cube_quadrature_doubling_max_abs_error_uGal": max_cube_difference,
                       "shaft_quadrature_doubling_max_abs_error_uGal": max_shaft_difference,
                       "shaft_analytic_uGal": on_axis, "shaft_quadrature_uGal": shaft_calc,
                       "single_point_equivalent_whole_plane_axis_relative_error": equivalent_error},
    }
    (here/"calculations.json").write_text(json.dumps(output, indent=2)+"\n")
    with (here/"profile.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["north_m"]+[name+"_uGal" for name in names])
        writer.writerows(zip(coordinates, *names.values()))


if __name__ == "__main__":
    main()
