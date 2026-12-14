#!/usr/bin/env python3
"""Digitize Cairo University piezometers in Figure 12. Output JSON to stdout."""

import json
import math
import statistics as stats

FIGURE = "https://gi.copernicus.org/articles/8/29/2019/gi-8-29-2019-f12.jpg"
SURVEY = "https://www.academia.edu/32879091/Where_Precisely_are_the_Three_Pyramids_of_Giza"
GPS = "https://www.aeraweb.org/wp-content/uploads/2019/10/AG19_1.pdf#page=19"

# The plus symbols mark UTM intersections. Dots belong to the lat/lon graticule.
GRID = [
    (458, 143, 319500, 3318000), (1059, 143, 320000, 3318000),
    (1662, 143, 320500, 3318000), (458, 744, 319500, 3317500),
    (1059, 744, 320000, 3317500), (1662, 744, 320500, 3317500),
    (458, 1347, 319500, 3317000), (1059, 1347, 320000, 3317000),
    (1662, 1347, 320500, 3317000),
]

# Marker box centers, excluding nearby text and label offsets.
WELLS = {
    "PZ1": (1826, 1554, (16.0,)), "PZ6": (1729, 506, (15.9,)),
    "PZ7": (1423, 130, (19.4, 17.4)), "PZ8": (1592, 709, (15.7,)),
    "PZ9": (1648, 945, (14.2, 16.3)), "PZ10": (1727, 1124, (15.8,)),
    "PZ11": (1516, 858, (15.6,)), "PZ12": (1521, 742, (15.7,)),
    "PZ14": (1435, 851, (15.5,)), "PZ15": (1429, 698, (15.3,)),
    "PZ16": (1382, 703, (15.6,)),
}

FOOTPRINTS = {
    "Khufu": [(913, 153), (1165, 153), (1165, 411), (913, 411)],
    "Khafre": [(553, 551), (797, 551), (797, 787), (553, 787)],
    "Menkaure": [(366, 1038), (467, 1038), (467, 1140), (366, 1140)],
}

# Dash 2017 Table 1 gives cardinal local offsets, anchored at the 2018 GPS mast.
SURVEY_EN = {"Khufu": (0, 0), "Khafre": (-334.0, -354.4), "Menkaure": (-573.5, -740.1)}
KHUFU_MAST_LATLON = (29 + 58 / 60 + 45.05570 / 3600,
                      31 + 8 / 60 + 3.11209 / 3600)
SEMIMAJOR_M = 6378137
E2 = 0.0066943799901413165
EP2 = E2 / (1 - E2)
K0 = 0.9996


def linear_fit(pairs):
    x, y = zip(*pairs)
    slope = stats.covariance(x, y) / stats.variance(x)
    return slope, stats.mean(y) - slope * stats.mean(x)


def calibrate(anchors):
    sx, tx = linear_fit([(x, e) for x, y, e, n in anchors])
    sy, ty = linear_fit([(y, n) for x, y, e, n in anchors])
    return (sx, sy), lambda x, y: (sx * x + tx, sy * y + ty)


def fit_similarity(pixels, meters):
    p_center = sum(pixels) / len(pixels)
    m_center = sum(meters) / len(meters)
    scale_rotation = sum((m - m_center) * (p - p_center).conjugate()
                         for p, m in zip(pixels, meters))
    scale_rotation /= sum(abs(p - p_center)**2 for p in pixels)
    return p_center, m_center, scale_rotation


def utm_to_latlon(easting, northing):
    """EPSG:32636 inverse series, more accurate than source pixels here."""
    mu = northing / (K0 * SEMIMAJOR_M * (1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256))
    e1 = (1 - math.sqrt(1 - E2)) / (1 + math.sqrt(1 - E2))
    phi = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
           + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
           + 151 * e1**3 / 96 * math.sin(6 * mu) + 1097 * e1**4 / 512 * math.sin(8 * mu))
    sinp, cosp, tanp = math.sin(phi), math.cos(phi), math.tan(phi)
    rn = SEMIMAJOR_M / math.sqrt(1 - E2 * sinp**2)
    rm = SEMIMAJOR_M * (1 - E2) / (1 - E2 * sinp**2)**1.5
    t = tanp**2
    c = EP2 * cosp**2
    d = (easting - 500000) / (rn * K0)
    lat = phi - rn * tanp / rm * (d**2 / 2 - (5 + 3*t + 10*c - 4*c*c - 9*EP2)*d**4 / 24
                                + (61 + 90*t + 298*c + 45*t*t - 252*EP2 - 3*c*c)*d**6 / 720)
    lon = 33 + math.degrees((d - (1 + 2*t + c)*d**3 / 6
                            + (5 - 2*c + 28*t - 3*c*c + 8*EP2 + 24*t*t)*d**5 / 120) / cosp)
    return math.degrees(lat), lon


def local_to_latlon(origin, east_m, north_m):
    """Ellipsoid tangent metric. Series error under 0.1 m at these distances."""
    lat, lon = origin
    phi = math.radians(lat)
    f = 1 - E2 * math.sin(phi)**2
    rn = SEMIMAJOR_M / math.sqrt(f)
    rm = SEMIMAJOR_M * (1 - E2) / f**1.5
    return (lat + math.degrees(north_m / rm),
            lon + math.degrees(east_m / (rn * math.cos(phi))))


def latlon_offset(origin, point):
    lat, lon = point
    lat_per_north, lon_per_east = local_to_latlon(origin, 1, 1)
    return ((lon - origin[1]) / (lon_per_east - origin[1]),
            (lat - origin[0]) / (lat_per_north - origin[0]))


def rounded(values, digits=2):
    return [round(value, digits) for value in values]


def distance_to_segment(point, start, end):
    ax, ay = start
    dx, dy = end[0] - ax, end[1] - ay
    along = ((point[0] - ax)*dx + (point[1] - ay)*dy) / (dx*dx + dy*dy)
    along = min(1, max(0, along))
    return math.dist(point, (ax + along * dx, ay + along * dy))


def main():
    scales, register = calibrate(GRID)
    loo = [math.dist(calibrate(GRID[:index] + GRID[index+1:])[1](x, y), (e, n))
           for index, (x, y, e, n) in enumerate(GRID)]
    centers = {}
    optics = {}
    for name, corners in FOOTPRINTS.items():
        x, y = map(stats.mean, zip(*corners))
        utm = register(x, y)
        latlon = utm_to_latlon(*utm)
        survey_latlon = local_to_latlon(KHUFU_MAST_LATLON, *SURVEY_EN[name])
        optical_minus_survey = latlon_offset(survey_latlon, latlon)
        centers[name] = {
            "corners_xy_px": corners, "map_center_utm_m": rounded(utm),
            "map_center_lat_lon_deg": rounded(latlon, 7),
            "survey_check_lat_lon_deg": rounded(survey_latlon, 7),
            "map_minus_survey_east_north_m": rounded(optical_minus_survey),
        }
        optics[name] = complex(x, -y)

    khafre_center = centers["Khafre"]["map_center_utm_m"]
    p_center, m_center, a = fit_similarity(list(optics.values()),
                                            [complex(*SURVEY_EN[name]) for name in optics])
    khafre_survey = complex(*SURVEY_EN["Khafre"])
    khafre_polygon = [register(*corner) for corner in FOOTPRINTS["Khafre"]]
    wells = []
    for name, (x, y, water_height) in WELLS.items():
        point = register(x, y)
        latlon = utm_to_latlon(*point)
        east, north = (p - c for p, c in zip(point, khafre_center))
        repaired = a * (complex(x, -y) - p_center) + m_center
        wells.append({
            "name": name, "xy_px": [x, y], "water_height_m_as_printed": water_height,
            "e_n_epsg32636_m": rounded(point), "lat_lon_wgs84_deg": rounded(latlon, 6),
            "khafre_map_center_east_north_m_grid": rounded((east, north), 1),
            "khafre_map_center_distance_m": round(math.hypot(east, north), 1),
            "pyramid_only_refit_xy_from_khafre_m": rounded(((repaired - khafre_survey).real,
                                                         (repaired - khafre_survey).imag), 1),
            "pyramid_only_refit_khafre_distance_m": round(abs(repaired - khafre_survey), 1),
            "khafre_map_base_distance_m": round(min(
                distance_to_segment(point, start, end) for start, end in
                zip(khafre_polygon, khafre_polygon[1:] + khafre_polygon[:1])
            ), 1),
        })
    result = {
        "sources": {"figure12": FIGURE, "survey_offsets": SURVEY, "gps_datum_tie": GPS},
        "source_image_size_px": [2067, 1876], "origin_px": "top left",
        "grid_anchors_x_y_e_n": GRID, "grid_scale_e_n_m_per_px": rounded(scales, 6),
        "loo_grid_rms_m": round(math.sqrt(stats.mean(x*x for x in loo)), 3),
        "loo_grid_max_m": round(max(loo), 3),
        "independent_optical_footprint_checks": centers,
        "pyramid_only_refit_scale_m_per_px": round(abs(a), 6),
        "pyramid_only_refit_control_error_m": {
            name: round(abs(a * (point - p_center) + m_center - complex(*SURVEY_EN[name])), 1)
            for name, point in optics.items()
        },
        "absolute_uncertainty_note": (
            "Precision of pixel picks is a few meters. The printed grid and optical landmarks "
            "do not coincide at this precision. Pyramid-only refit extrapolates away from the "
            "controls and gives a sensitivity check, not surveyed positions."
        ),
        "wells_sorted_by_map_center_distance": sorted(wells, key=lambda row: row["khafre_map_center_distance_m"]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
