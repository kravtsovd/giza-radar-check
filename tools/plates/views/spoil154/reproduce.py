"""Reproduce the historical image and map ties from published pixel picks.

Run with NumPy and SciPy: python reproduce.py > evidence.json
Plan frame is local east/north in metres, with the Khufu centre as origin.
Image coordinates use x right, y down, with origin at the upper left.
"""
import json
from math import cos, radians

import numpy as np
from scipy.optimize import least_squares

ORIGIN = (31.134190, 29.979175)
METRES_PER_DEGREE = np.array([111319.49 * cos(radians(ORIGIN[1])), 110852])
LOCATIONS = {
    "proposal_pin": (31.12645884070324, 29.980015453969678),
    "ridge_midpoint": (31.12638875, 29.98013125),
    "ridge_west_end": (31.12592875, 29.98011375),
    "ridge_east_end": (31.12685375, 29.98011375),
    "east_foot_of_whole_complex": (31.12710125, 29.98006625),
    "west_lobe_of_whole_complex": (31.12574125, 29.98025875),
    "west_north_toe": (31.12617375, 29.98021375),
    "west_south_toe": (31.12617375, 29.97996625),
    "east_north_toe": (31.12660125, 29.98018375),
    "east_south_toe": (31.12660125, 29.97996125),
}
SOURCES = {
    "claim": "https://www.youtube.com/watch?v=cJ9TaBeqcZs&t=3156s",
    "pin": "https://www.secondsphinx.it/",
    "project_plan": "https://archaeologicalrescue.org/wp-content/uploads/2026/06/28.jpg",
    "pyramid_corners": "https://www.academia.edu/32879091/Where_Precisely_are_the_Three_Pyramids_of_Giza",
    "optical_reference": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=31.124%2C29.973%2C31.136%2C29.983&bboxSR=4326&imageSR=4326&size=1800%2C1500&format=jpg&f=json",
    "perring_scan": "https://images.thegreatsphinxofgiza.com/galleries/gallery-2/detail-web/v1/n01-01-howard-vyse1842bd3-0014-76b2518a30.jpg",
    "perring_published": "https://upload.wikimedia.org/wikipedia/commons/4/45/Operations_Carried_on_at_the_Pyramids_of_Gizeh_in_1837-_with_an_Account_of_a_Voyage_into_Upper_Egypt_in_3_Vols.Vol-I_%28IA_dli.granth.37584%29.pdf#page=26",
    "erbkam_scan": "https://images.thegreatsphinxofgiza.com/galleries/gallery-2/detail-web/v1/n01-02-lepsius-plan-of-giza-deaeea7664.jpg",
    "erbkam_archive": "https://old-digitalcollections.nypl.org/items/510d47d9-57e4-a3d9-e040-e00a18064a99",
    "reisner_plan": "https://giza.fas.harvard.edu/mapsandplans/5611/full/",
    "reisner_diary_1912_feb26_28": "https://giza.fas.harvard.edu/diarypages/2976/full/",
    "reisner_diary_1912_feb28_mar1": "https://giza.fas.harvard.edu/diarypages/3381/full/",
    "spoil_1925": "https://giza.fas.harvard.edu/diarypages/4741/full/",
    "junker_1912": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/junker_vorbericht_1912.pdf#page=4",
    "junker_1913": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/junker_vorbericht_1913.pdf#page=4",
    "junker_1914": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/junker_vorbericht_1914.pdf#page=5",
    "junker_1927": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/junker_vorbericht_1927.pdf#page=6",
    "junker_1927_plan": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/junker_vorbericht_1927.pdf#page=85",
    "junker_1927_diary": "https://giza.fas.harvard.edu/diarypages/55758/full/",
    "janosi_phases": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/janosi_oesterreich.pdf#page=108",
    "janosi_railway_photo": "https://d1g9lvwdq3dcse.cloudfront.net/images/MFA-images/Giza/GizaImage/full/library/janosi_oesterreich.pdf#page=31",
    "spelt_archive": "https://www.helveticarchives.ch/detail.aspx?ID=162820",
    "spelt_print": "https://upload.wikimedia.org/wikipedia/commons/3/3b/Spelterini_Pyramids.jpg",
    "spelt_full_frame": "https://commons.wikimedia.org/wiki/File:CH-NB_Photoglob-Wehrli_EAD-WEHR-32044-B.tiff",
    "spelt_3840_jpeg": "https://thumb.wikimedia.org/wikipedia/commons/thumb/4/4f/CH-NB_Photoglob-Wehrli_EAD-WEHR-32044-B.tiff/lossy-page1-3840px-CH-NB_Photoglob-Wehrli_EAD-WEHR-32044-B.tiff.jpg",
    "bavarian_archive": "https://www.gda.bayern.de/de/aktuelles/04/07/2019/04-07-2019-digitale-kulturvermittlung-kleine-archivalienkunde/index.html",
    "bavarian_image": "https://www.gda.bayern.de/mam/typo3/user_upload/Medien_fuer_Aktuelles/2019/bild_bayhsta__bs-palaestina505_bu4.jpg",
    "awm_photo": "https://www.awm.gov.au/collection/C976816",
    "egyptian_1936_index": "https://gizapyramids.org/static/html/air.jsp",
    "egyptian_1936": "https://gizapyramids.org/static/html/giza1936zoomify.jsp",
}
PYRAMIDS = {
    "Khufu": [(-115.4, 115.1), (115.0, 115.3), (115.3, -115.1), (-115.1, -115.3)],
    "Khafre": [(-441.8, -246.9), (-226.5, -246.6), (-226.1, -461.9), (-441.5, -462.2)],
    "Menkaure": [(-626.1, -687.1), (-520.5, -687.7), (-520.9, -793.1), (-626.5, -792.7)],
}
PLAN_PIXELS = {
    "Perring_1329x1000": {
        "Khufu": [(289, 512), (287, 387), (408, 389), (410, 512)],
        "Khafre": [(480, 686), (480, 574), (595, 574), (596, 687)],
        "Menkaure": [(720, 789), (722, 735), (777, 735), (778, 789)],
        "G2000": (264, 671),
    },
    "Erbkam_2676x2140": {
        "Khufu": [(2094, 1086), (2098, 1355), (1834, 1358), (1827, 1091)],
        "Khafre": [(1674, 713), (1677, 955), (1433, 958), (1431, 715)],
        "Menkaure": [(1185, 521), (1188, 633), (1073, 634), (1073, 520)],
        "G2000": (2134, 732),
    },
}
HEMIUNU_OPTICAL_PICK = (892, 546)
G2000_OPTICAL_PICK = (895, 355)


def ground(lonlat):
    return (np.asarray(lonlat) - ORIGIN) * METRES_PER_DEGREE


def lonlat(en):
    return np.asarray(en) / METRES_PER_DEGREE + ORIGIN


def raster_to_lonlat(pixel, bbox=(31.124, 29.973, 31.136, 29.983), size=(1800, 1500)):
    min_lon, min_lat, max_lon, max_lat = bbox
    return np.array([min_lon, max_lat]) + np.asarray(pixel) / size * [
        max_lon - min_lon, min_lat - max_lat
    ]


def raster_ground(pixel):
    return ground(raster_to_lonlat(pixel))


def complex_xy(value):
    return complex(*value)


def real_xy(value):
    return np.array([value.real, value.imag])


def reflect_en(east_north):
    east, north = east_north
    return complex(north, east)


def fit_sim(source, destination):
    matrix = np.c_[source, np.ones(len(source))]
    return np.linalg.lstsq(matrix, destination, rcond=None)[0]


def rounded(value, n=3):
    return np.round(value, n).tolist()


def plan_checks():
    world = [en for corners in PYRAMIDS.values() for en in corners]
    locations = {key: ground(value) for key, value in LOCATIONS.items()}
    rows = {}
    for name, image in PLAN_PIXELS.items():
        sign = -1 if name.startswith("Perring") else 1
        project_frame = lambda en: sign * reflect_en(en)
        source = np.array([project_frame(en) for en in world])
        dest = np.array([complex_xy(point) for name in PYRAMIDS for point in image[name]])
        scale, offset = fit_sim(source, dest)
        marker = project_frame(locations["proposal_pin"])
        fit_pin = scale * marker + offset
        lo = {}
        for i, p in enumerate(PYRAMIDS):
            use = np.arange(len(source)) // 4 != i
            s, t = fit_sim(source[use], dest[use])
            omitted_pin = s * marker + t
            lo[p] = {
                "pin_xy_px": rounded(real_xy(omitted_pin)),
                "shift_m": round(abs(omitted_pin - fit_pin) / abs(scale), 3),
                "heldout_pyramid_rms_m": round(float(np.sqrt(
                    np.mean(np.abs(s * source[~use] + t - dest[~use]) ** 2))) / abs(s), 3),
            }
        g2000 = scale * project_frame(raster_ground(G2000_OPTICAL_PICK)) + offset
        rows[name] = {
            "picks_NW_NE_SE_SW_and_G2000_xy_px": image,
            "similarity_px_per_m": round(abs(scale), 4),
            "control_rms_m": round(float(np.sqrt(
                np.mean(np.abs(scale * source + offset - dest) ** 2))) / abs(scale), 3),
            "heldout_G2000_m": round(abs(g2000 - complex_xy(image["G2000"])) / abs(scale), 3),
            "locations_xy_px": {
                k: rounded(real_xy(scale * project_frame(v) + offset)) for k, v in locations.items()
            },
            "omit_whole_pyramid": lo,
        }
    return rows


def lower_distance(point, vertices):
    point, vertices = np.asarray(point), np.asarray(vertices)
    a, b = vertices[:-1], vertices[1:]
    distance = b - a
    ratio = np.clip(np.sum((point - a) * distance, axis=1) / np.sum(distance ** 2, axis=1), 0, 1)
    foot = a + ratio[:, None] * distance
    return float(np.min(np.linalg.norm(point - foot, axis=1)))


def excavation_plan_check():
    corners = [(1341, 538), (1341, 763), (1115, 763), (1116, 537)]
    outline_early = [(1228, 239), (1280, 239), (1280, 245), (1291, 251), (1340, 254)]
    outline_far_west = [(1288, 29), (1294, 16), (1302, 17), (1304, 24), (1312, 18), (1342, 25)]
    scale, offset = fit_sim(
        [reflect_en(point) for point in PYRAMIDS["Khufu"]],
        [complex_xy(point) for point in corners],
    )
    g4000_scan = np.array([1254, 251])
    g4000_en = raster_ground(HEMIUNU_OPTICAL_PICK)
    g4000_fit = real_xy(scale * reflect_en(g4000_en) + offset)
    locations = {}
    for name, pos in LOCATIONS.items():
        xy = real_xy(scale * reflect_en(ground(pos)) + offset)
        locations[name] = {
            "xy_px": rounded(xy),
            "approx_m_to_western_trace_of_1926_27_group": round(lower_distance(xy, outline_far_west) / abs(scale), 2),
            "approx_m_to_western_trace_of_1912_14_1926_group": round(lower_distance(xy, outline_early) / abs(scale), 2),
        }
    return {
        "image_size_1p2_px_per_pdf_pt": [1429, 817],
        "picks_NW_NE_SE_SW_xy_px": corners,
        "fit_scale_px_per_m": round(abs(scale), 4),
        "scale_bar_200_m_pick_px": [[1128, 810], [1325, 810]],
        "heldout_G4000_pick_and_fit_xy_px": [g4000_scan.tolist(), rounded(g4000_fit)],
        "heldout_G4000_error_m": round(float(np.linalg.norm(g4000_fit - g4000_scan)) / abs(scale), 3),
        "west_edge_trace_1912_14_1926_xy_px": outline_early,
        "west_edge_trace_1926_27_xy_px": outline_far_west,
        "locations": locations,
        "interpretation": "Distances to traced excavation outlines. Disposal destinations are not mapped.",
    }


def reisner_plan_check():
    # Rotate the source so north points approximately upward, then resize to 1100 px wide.
    plan = {"G2000": (612, 235), "G4000": (605, 456)}
    order = ["G2000", "G4000"]
    source = [complex_xy(raster_ground(p)) for p in [G2000_OPTICAL_PICK, HEMIUNU_OPTICAL_PICK]]
    destination = [complex_xy((plan[k][0], -plan[k][1])) for k in order]
    scale, offset = fit_sim(source, destination)
    locations = {
        "G2180_centre": (853.5, 295.25),
        "G4980_centre": (854.5, 342),
        "G2170_centre": (826.25, 266.5),
        "G2200_north_end_proxy": (827, 291),
        "G2220_centre": (811.25, 177.5),
        "Khufu_west_side_NW_pyramid_or_enclosure": (1073, 326),
        "Khufu_west_side_SW_pyramid_or_enclosure": (1056, 690),
    }

    def convert(pixel):
        return real_xy((complex(pixel[0], -pixel[1]) - offset) / scale)

    rows = {}
    for label, pixel in locations.items():
        pos = convert(pixel)
        offset_from_pin = pos - ground(LOCATIONS["proposal_pin"])
        rows[label] = {
            "xy_px": pixel,
            "lon_lat": rounded(lonlat(pos), 8),
            "delta_from_pin_east_north_m": rounded(offset_from_pin, 1),
            "distance_from_pin_m": round(float(np.linalg.norm(offset_from_pin)), 1),
        }
    return {
        "image_size": [1100, 733],
        "fitted_picks": plan,
        "fit_px_per_m": round(abs(scale), 4),
        "scale_bar_100_m_pick_px": [[177, 645], [176, 486]],
        "rows": rows,
        "approx_position_allowance_m": 25,
        "note": "Named buildings locate work and track vicinity only. G2200 north end is a rough proxy. The two Khufu points may mark the enclosure and are diagnostics only.",
    }


PHOTO_LEVELS = {
    "Khufu": (60., 198.5), "Khafre": (70., 206.4), "Menkaure": (75., 136.),
}
PICTURES = {
    "Switzerland_1904_print_1800x1320": {
        "Khufu": [(1159, 231), (1054, 318), (1095, 360), (1260, 352)],
        "Khafre": [(852, 165), (777, 242), (789, 282), (933, 273)],
        "Menkaure": [(575, 186), (546, 228), (573, 238), (620, 229)],
    },
    "Bavaria_1917_18_4182x2961": {
        "Khufu": [(2289, 1481), (2089, 1636), (2333, 1718), (2434, 1692)],
        "Khafre": [(2023, 1225), (1836, 1369), (2062, 1450), (2164, 1433)],
        "Menkaure": [(1684, 1095), (1607, 1162), (1707, 1185), (1745, 1177)],
    },
}


def xyz_points(labels):
    xyz, groups = [], []
    indices = {k: i for i, k in enumerate(("NW", "NE", "SE", "SW"))}
    for name, corners in PYRAMIDS.items():
        z_base, z_apex = PHOTO_LEVELS[name]
        for point in labels:
            if point == "apex":
                e, n = np.mean(corners, axis=0)
                xyz.append([e, n, z_apex])
            else:
                xyz.append([*corners[indices[point]], z_base])
            groups.append(name)
    return np.array(xyz), np.array(groups)


def pinhole(xyz, p):
    e, n, height, bearing, dip, roll, focal_px, cx, cy = p
    bearing, dip, roll = np.radians([bearing, dip, roll])
    forward = np.array([np.sin(bearing) * np.cos(dip), np.cos(bearing) * np.cos(dip), np.sin(dip)])
    right = np.array([np.cos(bearing), -np.sin(bearing), 0.])
    up = np.cross(right, forward)
    photo_right = right * np.cos(roll) + up * np.sin(roll)
    photo_up = up * np.cos(roll) - right * np.sin(roll)
    rays = np.asarray(xyz) - [e, n, height]
    depth = rays @ forward
    return np.stack([cx + focal_px * (rays @ photo_right) / depth, cy - focal_px * (rays @ photo_up) / depth], axis=-1)


def fit_camera(xyz, pixel, swiss):
    if swiss:
        lower = [-950, -4500, 150, 180, -65, -30, 350, 670, 480]
        upper = [4800, 2600, 1800, 340, -4, 30, 6300, 1130, 820]
        height, sigma, cx, cy, dip, roll, f = 650, 80, 900, 660, -18, 0, 1200
        starts = [(1450, 200, 255), (1300, -700, 300), (1500, -100, 280)]
    else:
        lower = [-950, -4500, 150, 175, -75, -40, 350, 1750, 1000]
        upper = [4800, 3400, 3800, 340, 5, 40, 9000, 2400, 1880]
        height, sigma, cx, cy, dip, roll, f = 1000, 600, 2090, 1480, -28, 10, 2100
        starts = [(2000, 700, 255), (1800, -700, 300), (1700, -100, 280)]

    def loss(p):
        return np.r_[(pinhole(xyz, p) - pixel).ravel(),
                     (p[7] - cx) / 50, (p[8] - cy) / 50, (p[2] - height) / sigma]

    return min(
        (least_squares(loss, [e, n, height, az, dip, roll, f, cx, cy],
                       bounds=(lower, upper), loss="soft_l1", f_scale=4)
         for e, n, az in starts),
        key=lambda trial: trial.cost,
    ).x


def dlt(xyz, pixel, centre):
    xyz = np.c_[xyz / 500, np.ones(len(xyz))]
    uv = (pixel - centre) / 500
    zero = np.zeros_like(xyz)
    design = np.column_stack((xyz, zero, -xyz * uv[:, 0, None],
                              zero, xyz, -xyz * uv[:, 1, None])).reshape(-1, 12)
    matrix = np.linalg.svd(design, full_matrices=False)[-1][-1].reshape(3, 4)

    def project(points):
        rays = np.atleast_2d(points) / 500
        v = np.c_[rays, np.ones(len(rays))] @ matrix.T
        return v[:, :2] / v[:, 2, None] * 500 + centre

    return project


def rms(delta):
    return float(np.sqrt(np.mean(np.sum(np.asarray(delta) ** 2, axis=-1))))


def view_geometry(project, xyz, pixel):
    site = np.array([*ground(LOCATIONS["proposal_pin"]), 76.6])
    pin = project(np.atleast_2d(site))[0]
    local_gain_px_per_m = (project(site + np.eye(3)) - pin).T
    locations = [(*ground(position), 76.6) for position in LOCATIONS.values()]
    mapped = dict(zip(LOCATIONS, project(locations)))
    lengths = [
        np.linalg.norm(mapped["ridge_west_end"] - mapped["ridge_east_end"]),
        np.linalg.norm(mapped["west_north_toe"] - mapped["west_south_toe"]),
        np.linalg.norm(mapped["east_north_toe"] - mapped["east_south_toe"]),
    ]
    return {
        "control_rms_px": round(rms(project(xyz) - pixel), 3),
        "proposed_pin_xy_px": rounded(pin),
        "local_dxy_per_m_east_north_up": rounded(local_gain_px_per_m),
        "proposed_pin_xy_px_at_trial_h68_and_h84_m": rounded(project([
            [*site[:2], 68.0], [*site[:2], 84.0]
        ])),
        "locations_xy_px_at_h76p6_m": {k: rounded(v) for k, v in mapped.items()},
        "projected_length_then_two_projected_widths_px": rounded(lengths),
    }


def photo_models():
    rows = {}
    for name, picks in PICTURES.items():
        swiss = name.startswith("Switzerland")
        pixel = np.array([p for values in picks.values() for p in values])
        assignments = [("apex", "SE", "NE", "NW"), ("apex", "SW", "SE", "NE")]
        variants = {}
        for labels in assignments:
            xyz, groups = xyz_points(labels)
            p = fit_camera(xyz, pixel, swiss)
            result = view_geometry(lambda x: pinhole(x, p), xyz, pixel)
            result["assumed_camera_fit_ENh_bearing_dip_roll_f_cx_cy"] = rounded(p)
            variants["_".join(labels)] = result
        labels = assignments[1] if swiss else assignments[0]
        xyz, groups = xyz_points(labels)
        use = groups != "Menkaure"
        withheld = fit_camera(xyz[use], pixel[use], swiss)
        data = view_geometry(lambda x: pinhole(x, withheld), xyz[use], pixel[use])
        data["omitted_Menkaure_rms_px"] = round(rms(pinhole(xyz[~use], withheld) - pixel[~use]), 3)
        variants["pinhole_without_Menkaure"] = data
        if not swiss:
            variants["projective_fit_same_pyramid_controls"] = view_geometry(
                dlt(xyz, pixel, [2100, 1500]), xyz, pixel)
        rows[name] = {
            "image_xy_px_by_pyramid": picks,
            "assumed_base_and_apex_heights_m": PHOTO_LEVELS,
            "camera_variants": variants,
            "note": "Uncalibrated camera and approximate heights. Image coverage only. No local object used to fit or verify a particular ridge.",
        }
    return rows


def same_exposure_check(swiss_models):
    # 960-wide previews of the book print and National Library scan. Each pair
    # is the centre of a 29 px template and its best local correlation match.
    correspondences = [
        [[618, 128], [626, 121]], [[455, 100], [457, 92]],
        [[306, 102], [303, 94]], [[551, 157], [556, 151]],
        [[458, 172], [460, 167]], [[308, 189], [306, 184]],
        [[788, 159], [802, 153]], [[680, 307], [690, 307]],
        [[457, 495], [460, 502]], [[290, 547], [288, 555]],
        [[356, 270], [356, 268]], [[571, 138], [577, 132]],
        [[585, 185], [591, 180]], [[529, 134], [533, 127]],
    ]
    first, second = np.asarray(correspondences).transpose(1, 0, 2)
    source = first * [1800 / 960, 1320 / 704]
    destination = second * [3840 / 960, 2851 / 713]
    m = np.c_[source, np.ones(len(source))]
    transform = np.linalg.lstsq(m, destination, rcond=None)[0]
    return {
        "pairs_xy_on_960wide_previews": correspondences,
        "affine_print_to_archive_JPEG": rounded(transform, 7),
        "tie_rms_archive_px": round(rms(m @ transform - destination), 3),
        "marker_on_3840_x_2851_archive_JPEG": {
            name: rounded(np.r_[fit["proposed_pin_xy_px"], 1] @ transform)
            for name, fit in swiss_models["camera_variants"].items()
        },
        "note": "The two copies share the exposure. This fit transfers picks but does not provide another viewpoint.",
    }


def aerial_1936_check():
    # Historic 1040x800 crop and fixed 1040x940 modern detail image. Fits do not use the marker.
    old = [(444, 367), (653, 557)]
    modern = [(532, 286), (756, 436)]
    modern_bbox = (31.1253, 29.97875, 31.1279, 29.9811)
    size = (1040, 940)
    scale, offset = fit_sim([complex_xy(p) for p in old], [complex_xy(p) for p in modern])

    def pixel_at(world):
        w, s, e, n = modern_bbox
        lon, lat = world
        return np.asarray([(lon - w) / (e - w), (n - lat) / (n - s)]) * size

    target = pixel_at(LOCATIONS["proposal_pin"])
    historic_bank_manual_ends = [(237, 474), (662, 471)]
    bank_fit = [real_xy(complex_xy(p) * scale + offset) for p in historic_bank_manual_ends]
    foot_distance_m = lower_distance(ground(raster_to_lonlat(target, modern_bbox, size)),
                                     [ground(raster_to_lonlat(p, modern_bbox, size)) for p in bank_fit])
    control_old = (307, 367)
    control_real = (359, 287)
    control_fit = real_xy(scale * complex_xy(control_old) + offset)
    err = ground(raster_to_lonlat(control_fit, modern_bbox, size)) - ground(
        raster_to_lonlat(control_real, modern_bbox, size))
    return {
        "old_map_source_1936": SOURCES["egyptian_1936"],
        "historic_bank_ends_as_approx_visual_picks_1936_xy_px": historic_bank_manual_ends,
        "historic_bank_ends_transferred_into_modern_xy_px": rounded(bank_fit),
        "marker_to_line_between_visual_bank_ends_m": round(foot_distance_m, 3),
        "crop_and_rotation": {"tile_base": "https://gizapyramids.org/static/images/giza1936/", "tile_level": 5, "tile_x_range_first_inclusive_last_exclusive": [16, 23], "tile_y_range_first_inclusive_last_exclusive": [4, 11], "rotate_counterclockwise_deg": 90, "crop_xyxy": [260, 550, 1300, 1350]},
        "archived_crop_scope": "Northwest sector, manually extracted and north-up in the earlier mound check. Use the visible tomb anchors and chevron to recover the crop.",
        "old_crop_size_px": [1040, 800],
        "modern_detail_lon_lat_bbox": modern_bbox,
        "modern_size_px": size,
        "fitted_old_picks_and_modern_picks": [old, modern],
        "proposed_pin_modern_xy_px": rounded(target),
        "proposed_pin_old_crop_xy_px": rounded(real_xy((complex_xy(target) - offset) / scale)),
        "heldout_chevron_old_observed_and_modern_observed_xy_px": [control_old, control_real],
        "heldout_chevron_modern_predicted_xy_px": rounded(control_fit),
        "heldout_chevron_east_north_error_m": rounded(err),
        "heldout_chevron_distance_error_m": round(float(np.linalg.norm(err)), 3),
    }


def main():
    pin = ground(LOCATIONS["proposal_pin"])
    hemiunu = raster_ground(HEMIUNU_OPTICAL_PICK) - pin
    photo_rows = photo_models()
    result = {
        "as_of": "2026-12-14",
        "scope": "Surface history in the red proposal pin locality. No subsurface interpretation.",
        "sources": SOURCES,
        "location_lon_lat_WGS84": LOCATIONS,
        "modern_optical_picks_xy_px": {"G2000": G2000_OPTICAL_PICK, "G4000": HEMIUNU_OPTICAL_PICK},
        "plane_origin_lon_lat": ORIGIN,
        "proposal_pin_EN_m": rounded(pin),
        "G4000_offset_from_pin_E_N_m": rounded(hemiunu),
        "G4000_distance_from_pin_m": round(float(np.linalg.norm(hemiunu)), 3),
        "historic_maps": plan_checks(),
        "excavation_map": excavation_plan_check(),
        "diary_landmarks": reisner_plan_check(),
        "historic_oblique_images": photo_rows,
        "two_editions_of_Spelterini_exposure": same_exposure_check(photo_rows["Switzerland_1904_print_1800x1320"]),
        "military_aerial_1936": aerial_1936_check(),
        "excavation_records": {
            "1912": {"mean_known_rail_m": 170, "carts_daily": [600, 700], "main_reported_direction": "north",
                     "earlier_heap_reworked": "1903/04 heap, 30 January through 4 February 1912"},
            "1913": {"named_rail_length_approx_m": 300, "named_route": "Westbahn"},
            "1927": {"average_daily_reported_volume_m3_all_destinations": 950,
                     "rough_carts_daily_all_destinations": 2000,
                     "reported_excavation_area_m2": 15000,
                     "explicit_destinations": "westward toward a wadi and an old quarry by the southern boundary of the middle western field",
                     "pin_specific_placement": None},
        },
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
