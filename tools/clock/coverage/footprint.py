#!/usr/bin/env python3
"""Measure surveyed-pyramid coverage in three public Umbra SICD pixel grids."""

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
A = 6378137.0
F = 1 / 298.257223563


def dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def diff(first, second):
    return tuple(a - b for a, b in zip(first, second))


def lerp(first, second, f=0.5):
    return tuple(a + f * (b - a) for a, b in zip(first, second))


def norm(vector):
    return math.sqrt(dot(vector, vector))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def cross2(a, b):
    return a[0]*b[1] - a[1]*b[0]


def solve2(first, second, y):
    determinant = cross2(first, second)
    return (cross2(y, (first[1], second[1])) / determinant,
            cross2((first[0], second[0]), y) / determinant)


def llh(lat, lon, height):
    phi, theta = map(math.radians, (lat, lon))
    s, c = math.sin(phi), math.cos(phi)
    north = A / math.sqrt(1 - F*(2-F)*s*s)
    return ((north+height)*c*math.cos(theta), (north+height)*c*math.sin(theta),
            (north*(1-F)**2+height)*s)


def local_point(lat, lon, height):
    phi, theta = map(math.radians, (lat, lon))
    s, c, t, w = math.sin(phi), math.cos(phi), math.sin(theta), math.cos(theta)
    east, north, up = (-t, w, 0), (-s*w, -s*t, c), (c*w, c*t, s)
    center = llh(lat, lon, height)

    def transform(enu):
        return tuple(a + enu[0]*b + enu[1]*d + enu[2]*e
                     for a, b, d, e in zip(center, east, north, up))

    return transform


def poly_value_and_derivative(c, t):
    value = derivative = 0.0
    for coeff in reversed(c):
        derivative = derivative*t + value
        value = value*t + coeff
    return value, derivative


class Scene:
    """For constant COA, exact geometric range/range-rate invert linearly in PFA metres."""

    def __init__(self, date, receipt, prefix):
        # recover only the named SICD header and verify the public byte hash before projection.
        source=HERE / (date + ".xml")
        if source.is_file():data=source.read_bytes()
        else:
            from urllib.request import Request,urlopen
            assert prefix.startswith("https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/")
            url=f"{prefix}{receipt['task_id']}/{receipt['name']}/{receipt['name']}_SICD.nitf"
            with urlopen(Request(url,headers={"Range":"bytes=-196608"}),timeout=60) as h:
                assert h.status==206
                raw=h.read(196609)
            assert len(raw)==196608
            a=raw.index(b"<SICD ")
            b=raw.index(b"</SICD>",a)+len(b"</SICD>")
            data=raw[a:b]
        assert hashlib.sha256(data).hexdigest() == receipt["xml_sha256"]
        root = ET.fromstring(data)
        for element in root.iter():
            element.tag = element.tag.split("}")[-1]

        def nums(parent, names):
            return tuple(float(root.findtext(parent + "/" + name)) for name in names)

        def poly(path, exponent_name):
            pieces = root.findall(path + "/Coef")
            return [float(item.text) for item in sorted(pieces, key=lambda item: int(item.attrib[exponent_name]))]

        self.shape = tuple(map(int, nums("ImageData", ("NumRows", "NumCols"))))
        self.scp_rc = nums("ImageData/SCPPixel", ("Row", "Col"))
        self.start = nums("ImageData", ("FirstRow", "FirstCol"))
        self.scp_rc = diff(self.scp_rc, self.start)
        self.spacing = tuple(float(root.findtext(f"Grid/{axis}/SS")) for axis in ("Row", "Col"))
        self.scp_llh = nums("GeoData/SCP/LLH", ("Lat", "Lon", "HAE"))
        self.scp = nums("GeoData/SCP/ECF", "XYZ")
        self.sensor = nums("SCPCOA/ARPPos", "XYZ")
        self.velocity = nums("SCPCOA/ARPVel", "XYZ")
        self.inc, self.az = nums("SCPCOA", ("IncidenceAng", "AzimAng"))
        tc = root.find("Grid/TimeCOAPoly")
        assert tc.attrib == {"order1": "0", "order2": "0"}
        assert root.findtext("ImageFormation/ImageFormAlgo") == "PFA"
        t = float(tc.findtext("Coef"))
        assert abs(t-float(root.findtext("SCPCOA/SCPTime"))) < 1e-9
        alpha, alpha_dot = poly_value_and_derivative(poly("PFA/PolarAngPoly", "exponent1"), t)
        scale, scale_prime = poly_value_and_derivative(poly("PFA/SpatialFreqSFPoly", "exponent1"), alpha)
        c, s = math.cos(alpha), math.sin(alpha)
        self.matrix = ((scale*c, scale*s),
                       (alpha_dot*(scale_prime*c-scale*s), alpha_dot*(scale_prime*s+scale*c)))
        self.reference = self.range_and_rate(self.scp)
        valid = root.findall("ImageData/ValidData/Vertex")
        self.valid = hull([tuple(float(v.findtext(k)) for k in ("Row", "Col")) for v in valid])
        self.url = f"{prefix}{receipt['task_id']}/{receipt['name']}/{receipt['name']}_SICD.nitf"

    def range_and_rate(self, p):
        los = diff(self.sensor, p)
        distance = norm(los)
        return distance, dot(los, self.velocity)/distance

    def project(self, p):
        x = solve2(*self.matrix, diff(self.range_and_rate(p), self.reference))
        return tuple(k + v/d for k, v, d in zip(self.scp_rc, x, self.spacing))

    def ground(self, rc, at_height, initial=(0, 0)):
        xy = initial
        for _ in range(5):
            p = self.project(at_height((*xy, 0)))
            step_e = diff(self.project(at_height((xy[0]+1, xy[1], 0))), p)
            step_n = diff(self.project(at_height((xy[0], xy[1]+1, 0))), p)
            row_slope = (step_e[0], step_n[0])
            col_slope = (step_e[1], step_n[1])
            step = solve2(row_slope, col_slope, diff(rc, p))
            xy = tuple(a+b for a, b in zip(xy, step))
        assert norm(diff(rc, self.project(at_height((*xy, 0))))) < 1e-5
        return xy


def hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return points

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and cross2(diff(out[-1], out[-2]), diff(p, out[-2])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]

    return half(points) + half(reversed(points))


def area(poly):
    if len(poly) < 3:
        return 0.0
    origin = poly[0]
    return abs(sum(cross2(diff(a, origin), diff(b, origin)) for a, b in zip(poly[1:], poly[2:]))) / 2


def intersect(subject, clipper):
    if len(clipper) < 3:
        return []
    for edge_start, edge_end in zip(clipper, clipper[1:] + clipper[:1]):
        if not subject:
            break
        edge = diff(edge_end, edge_start)
        result = []
        prev = subject[-1]
        a = cross2(edge, diff(prev, edge_start))
        for current in subject:
            b = cross2(edge, diff(current, edge_start))
            if (a < 0) != (b < 0):
                result.append(lerp(prev, current, a/(a-b)))
            if b >= 0:
                result.append(current)
            prev, a = current, b
        subject = result
    return subject


def rectangle(center, sizes):
    height, width = sizes
    r = center[0] - height//2 - 0.5
    c = center[1] - width//2 - 0.5
    return [(r, c), (r+height, c), (r+height, c+width), (r, c+width)]


def surface_area(points):
    origin = points[0]
    return sum(norm(cross(diff(a, origin), diff(b, origin))) / 2
               for a, b in zip(points[1:], points[2:]))


def model(site, pointed=False):
    half_side = site["base_side_m"]/2
    current_height = site["current_top_pavement_m"]
    original_height = site["virtual_original_apex_pavement_m"]
    north_to_east = math.radians(site["pyramid_axes_north_clockwise_deg"])

    def rotate(p):
        e, n, u = p
        c, s = math.cos(north_to_east), math.sin(north_to_east)
        return (c*e + s*n, -s*e + c*n, u)

    # Base vertices counterclockwise seen from above: SW, SE, NE, NW.
    xy = [(-1,-1), (1,-1), (1,1), (-1,1)]
    base = [rotate((x*half_side, y*half_side, 0)) for x, y in xy]
    radius = 0 if pointed else half_side*(1-current_height/original_height)
    top = [rotate((x*radius, y*radius, current_height)) for x, y in xy]
    faces = {}
    for i, side in enumerate(("south", "east", "north", "west")):
        j = (i+1) % 4
        faces[side] = [base[i], base[j], top[j]] + ([] if pointed else [top[i]])
    if not pointed:
        faces["summit"] = top
    return base, top, faces, rotate


def projected_geometry(scene, enu, mesh):
    base, top, faces, _ = mesh
    project = lambda p: scene.project(enu(p))
    polygons = {}
    max_edge_error = 0
    for name, points in faces.items():
        rc = [project(p) for p in points]
        for a, b, aa, bb in zip(points, points[1:]+points[:1], rc, rc[1:]+rc[:1]):
            exact = project(lerp(a, b))
            max_edge_error = max(max_edge_error, norm(diff(exact, lerp(aa, bb))))
        center = tuple(sum(p[i] for p in points)/len(points) for i in range(3))
        p0, p1, p2 = map(enu, points[:3])
        normal = cross(diff(p1, p0), diff(p2, p0))
        los = diff(scene.sensor, enu(center))
        polygons[name] = (hull(rc), surface_area(points), dot(normal, los)/(norm(normal)*norm(los)))
    corners = hull([project(p) for p in base])
    silhouette = hull([project(p) for p in base + top])
    return corners, silhouette, polygons, max_edge_error


def measure(crop, geom, spacing):
    base, silhouette, faces, _ = geom
    scale = math.prod(spacing)
    result = {}
    for label, polygon in (("base_pavement", base), ("projected_silhouette_union", silhouette)):
        full_area = area(polygon)
        covered = area(intersect(polygon, crop))
        result[label] = {"total_image_m2": full_area*scale, "covered_image_m2": covered*scale,
                         "covered_fraction": covered/full_area}
    face_results = {}
    for name, (polygon, physical, cosine) in faces.items():
        total = area(polygon)
        coverage = area(intersect(polygon, crop))
        fraction = coverage/total
        face_results[name] = {
            "face_sensor_dot_cosine": cosine,
            "actual_face_area_model_m2": physical,
            "actual_face_area_inside_m2": physical*fraction,
            "full_projected_image_m2": total*scale,
            "inside_projected_image_m2": coverage*scale,
            "fraction": fraction,
        }
    result["faces"] = face_results
    result["physical_sloped_face_fraction"] = (
        sum(v["actual_face_area_inside_m2"] for k, v in face_results.items() if k != "summit")
        / sum(v["actual_face_area_model_m2"] for k, v in face_results.items() if k != "summit")
    )
    result["summed_planar_faces_image_m2"] = sum(v["inside_projected_image_m2"] for v in face_results.values())
    return result


def crop_result(scene, center, sizes, nominal_geom):
    crop = rectangle(center, sizes)
    image_extent = [(-0.5,-0.5), (scene.shape[0]-0.5,-0.5),
                    (scene.shape[0]-0.5,scene.shape[1]-0.5), (-0.5,scene.shape[1]-0.5)]
    useable = intersect(intersect(crop, image_extent), scene.valid)
    result = measure(useable, nominal_geom, scene.spacing)
    crop_area = math.prod(sizes)
    result.update(
        center_row_col=center,
        half_open_index_bounds=[[int(crop[0][i]+0.5), int(crop[2][i]+0.5)] for i in range(2)],
        cropped_image_plane_size_m=[count*k for count,k in zip(sizes,scene.spacing)],
        valid_data_area_fraction=area(useable)/crop_area,
        array_area_fraction=area(intersect(crop, image_extent))/crop_area,
        fraction_of_requested_crop_covered_by_silhouette=(
            result["projected_silhouette_union"]["covered_image_m2"]/(crop_area*math.prod(scene.spacing))
        ),
    )
    return result, useable


def flat_shadow(scene, enu, mesh):
    """Cast the solid onto local pavement along an away-from-sensor ray."""
    center = enu((0, 0, 0))
    los = diff(scene.sensor, center)
    e, n, u = [dot(los, diff(enu(axis), center))
               for axis in ((1,0,0), (0,1,0), (0,0,1))]
    ground_base = hull([(p[0],p[1]) for p in mesh[0]])
    shadowed = hull(ground_base + [(p[0]-p[2]*e/u, p[1]-p[2]*n/u) for p in mesh[1]])
    base_pixels = hull([scene.project(enu((*p,0))) for p in ground_base])
    shadow_pixels = hull([scene.project(enu((*p,0))) for p in shadowed])
    return ground_base, shadowed, base_pixels, shadow_pixels


def outside_shadow_in_crop(crop, base_pixels, shadow_pixels, spacing):
    hit = area(intersect(shadow_pixels, crop)) - area(intersect(base_pixels, crop))
    return max(0.0, hit) * math.prod(spacing)


def pair_overlap_in_crop(crop, faces, spacing):
    units = math.prod(spacing)
    return {f"{n1}+{n2}": area(intersect(intersect(a[0],b[0]),crop))*units
            for (n1,a),(n2,b) in combinations(faces.items(),2)}


def inside(rc, poly):
    return len(poly) >= 3 and all(cross2(diff(b,a),diff(rc,a)) >= 0
                                 for a,b in zip(poly,poly[1:]+poly[:1]))


def hann_at_point(rc, center, shape):
    """Nominal Hann weight on factor-two block-averaged pixels."""
    taper = 1.0
    for point, middle, size in zip(rc,center,shape):
        first = middle-size//2
        reduced_coordinate = (point-first-0.5)/2
        if not 0 <= reduced_coordinate <= size//2-1:
            return 0.0
        taper *= math.sin(math.pi*reduced_coordinate/(size//2-1))**2
    return taper


def compute(date, record, inputs):
    scene = Scene(date, record, inputs["scene_transport"]["s3_prefix"])
    site, windows = inputs["pyramid"], inputs["windows"]
    lat, lon = site["base_center_lat_lon_deg"]
    z = site["pavement_msl_m"] + site["egm2008_m"]
    enu = local_point(lat, lon, z)
    mesh = model(site)
    nominal_geo = projected_geometry(scene, enu, mesh)
    base, summit = (scene.project(enu((0,0,h))) for h in (0, site["current_top_pavement_m"]))
    summit_offset = diff(summit, base)
    layover_en = scene.ground(summit, enu)
    target_ll = windows["v3_target_lat_lon_deg"]
    proposed_rc = scene.project(llh(*target_ll, scene.scp_llh[2]))
    v3_center = tuple(round(x) for x in proposed_rc)
    at_terrain_hae = tuple(map(round, scene.project(llh(*target_ll, z))))
    v2_center = windows["v2_fixed_center_row_col"]
    image_middle = tuple(x//2 for x in scene.shape)
    march_ss = windows["issue34_reference_row_col_ss_m"]
    matched_sizes = tuple(2*round(1200*a/b/2) for a,b in zip(march_ss,scene.spacing))
    matched_spacing = round(2000*march_ss[1]/scene.spacing[1])
    matched_guard = round(1024*march_ss[1]/scene.spacing[1])
    crop_specs = {
        "v3_1200_at_author_target_scp_hae": (v3_center, (1200,1200)),
        "v2_800_literal_fixed_rc": (v2_center, (800,800)),
        "v2_800_at_each_array_middle_hypothetical": (image_middle, (800,800)),
        "800_at_v3_target_hypothetical": (v3_center, (800,800)),
        "1200_at_surveyed_pavement_center_hypothetical": (tuple(map(round, base)), (1200,1200)),
        "issue34_matched_area_scp_hae": (v3_center, matched_sizes),
        "issue34_matched_area_at_75_74_hae": (at_terrain_hae, matched_sizes),
    }
    feature_results, chips = {}, {}
    useable_by_chip = {}
    ground_base, shadow_en, base_pixels, shadow_pixels = flat_shadow(scene, enu, mesh)
    for name, (center, sizes) in crop_specs.items():
        chips[name], useable_by_chip[name] = crop_result(scene, center, sizes, nominal_geo)
        chips[name]["pair_projected_overlap_image_m2"] = pair_overlap_in_crop(
            useable_by_chip[name], nominal_geo[2], scene.spacing
        )
        chips[name]["exterior_flat_pavement_shadow_image_m2"] = outside_shadow_in_crop(
            useable_by_chip[name],base_pixels,shadow_pixels,scene.spacing
        )
        chips[name]["summit_center_in_valid_crop"] = inside(summit, useable_by_chip[name])
    for key, f in inputs["features"].items():
        physical = mesh[3](f["enu_pyramid_axes_m"])
        rc = scene.project(enu(physical))
        feature_results[key] = {
            "enu_true_m": physical,
            "row_col_if_projected": rc,
            "pavement_equivalent_EN_m": scene.ground(rc, enu),
            "contains": {},
            "nominal_registration_hann_weight": {},
        }
        for name, poly in useable_by_chip.items():
            feature_results[key]["contains"][name] = inside(rc, poly)
            center,sizes = crop_specs[name]
            feature_results[key]["nominal_registration_hann_weight"][name] = hann_at_point(
                rc, center, sizes
            )
    gallery_low, gallery_high = [
        feature_results[name]["enu_true_m"] for name in
        ("grand_gallery_lower_floor","grand_gallery_upper_floor_at_south_door")
    ]
    gallery_rc = [scene.project(enu(lerp(gallery_low,gallery_high,k/64))) for k in range(65)]
    gallery = {name: all(inside(rc,poly) for rc in gallery_rc)
               for name,poly in useable_by_chip.items()}
    envelope = inputs["grand_gallery_envelope"]
    gallery_outline = hull([
        scene.project(enu((e+offset,n,u+height)))
        for e,n,u in (gallery_low,gallery_high)
        for offset in (-envelope["east_half_width_m"],envelope["east_half_width_m"])
        for height in (0,envelope["vertical_clearance_m"])
    ])
    controls = {}
    silhouette_columns = [p[1] for p in nominal_geo[1]]
    silhouette_col_min,silhouette_col_max = min(silhouette_columns),max(silhouette_columns)
    for name in ("issue34_matched_area_scp_hae", "issue34_matched_area_at_75_74_hae"):
        center, sizes = crop_specs[name]
        offsets = [i*matched_spacing for i in (-3,-2,-1,1,2,3)]
        col_bounds = [center[1]+offsets[0]-sizes[1]//2-matched_guard,
                      center[1]+offsets[-1]+sizes[1]//2+matched_guard]
        control_rows = []
        for shift in offsets:
            row, crop = crop_result(scene,(center[0],center[1]+shift),sizes,nominal_geo)
            col_start,col_stop = row["half_open_index_bounds"][1]
            control_rows.append({
                "delta_column_px": shift,
                "center_row_col": row["center_row_col"],
                "valid_data_area_fraction": row["valid_data_area_fraction"],
                "pyramid_projected_silhouette_fraction": row["projected_silhouette_union"]["covered_fraction"],
                "pyramid_physical_sloped_face_fraction": row["physical_sloped_face_fraction"],
                "column_clearance_to_any_silhouette_px": max(
                    0.0, col_start-0.5-silhouette_col_max, silhouette_col_min-col_stop+0.5
                ),
                "exterior_flat_pavement_shadow_image_m2": outside_shadow_in_crop(
                    crop,base_pixels,shadow_pixels,scene.spacing
                ),
            })
        controls[name] = {
            "size_row_col_px": sizes,
            "adjacent_control_step_col_px": matched_spacing,
            "guard_col_px": matched_guard,
            "full_strip_col_bounds": col_bounds,
            "full_strip_fits_array": 0 <= col_bounds[0] and col_bounds[1] <= scene.shape[1],
            "controls": control_rows,
        }
    margin = windows["v3_size_px"]//2 + windows["v3_guard_cols"]
    col_lo = v3_center[1] + min(windows["v3_control_delta_cols"]) - margin
    col_hi = v3_center[1] + max(windows["v3_control_delta_cols"]) + margin
    slices = {}
    for name in ("v3_1200_at_author_target_scp_hae", "v2_800_literal_fixed_rc",
                 "v2_800_at_each_array_middle_hypothetical", "800_at_v3_target_hypothetical",
                 "issue34_matched_area_scp_hae", "issue34_matched_area_at_75_74_hae"):
        fractions = {"base_pavement": [], "projected_silhouette_union": [], "physical_sloped_faces": []}
        for elev in (-3, 0, 3):
            shifted = local_point(lat, lon, z+elev)
            for de in (-2, 2):
                for dn in (-2, 2):
                    shift = lambda p: shifted((p[0]+de, p[1]+dn, p[2]))
                    for height,pointed in ((137.0,False),(138.5,False),(138.8,False),(138.5,True)):
                        g = projected_geometry(scene, shift, model(
                            dict(site,current_top_pavement_m=height), pointed=pointed
                        ))
                        m = measure(useable_by_chip[name], g, scene.spacing)
                        fractions["base_pavement"].append(m["base_pavement"]["covered_fraction"])
                        fractions["projected_silhouette_union"].append(m["projected_silhouette_union"]["covered_fraction"])
                        fractions["physical_sloped_faces"].append(m["physical_sloped_face_fraction"])
        slices[name] = {k: [min(v), max(v)] for k, v in fractions.items()}
    result = {
        "sicd_nitf_url": scene.url,
        "sicd_nitf_name": record["name"] + "_SICD.nitf",
        "sicd_xml_sha256": record["xml_sha256"],
        "sicd_local_size_and_xml_match_public": record["local_size_and_xml_match_public"],
        "shape": scene.shape,
        "scp_row_col": scene.scp_rc,
        "spacing_row_col_m": scene.spacing,
        "scp_llh": scene.scp_llh,
        "provider_incidence_azimuth_deg": [scene.inc,scene.az],
        "author_default_target_row_col": proposed_rc,
        "issue34_target_at_75_74_row_col": scene.project(llh(*target_ll,z)),
        "author_target_pavement_equivalent_EN_m": scene.ground(proposed_rc, enu),
        "base_center_row_col": base,
        "summit_center_row_col": summit,
        "summit_minus_base_row_col_px": summit_offset,
        "summit_minus_base_row_col_image_m": [x*k for x,k in zip(summit_offset,scene.spacing)],
        "summit_minus_base_equivalent_EN_on_pavement_m": layover_en,
        "summit_minus_base_equivalent_distance_on_pavement_m": norm(layover_en),
        "far_field_H_cot_incidence_check_m": site["current_top_pavement_m"]/math.tan(math.radians(scene.inc)),
        "base_corners_row_col": [scene.project(enu(p)) for p in mesh[0]],
        "summit_corners_row_col": [scene.project(enu(p)) for p in mesh[1]],
        "entrance_and_gallery_if_geometrically_projected": feature_results,
        "contains_entire_grand_gallery_floor_axis_projection_sampled_at_65_points": gallery,
        "grand_gallery_conservative_envelope_row_col": gallery_outline,
        "contains_conservative_grand_gallery_envelope": {
            name: all(inside(rc,poly) for rc in gallery_outline)
            for name,poly in useable_by_chip.items()
        },
        "max_exact_projection_vs_vertex_chord_midpoint_error_px": nominal_geo[3],
        "v3_full_default_strip_col_indices": [col_lo,col_hi],
        "v3_full_default_strip_fits_array": 0 <= col_lo and col_hi <= scene.shape[1],
        "windows": chips,
        "issue34_transfer_controls": controls,
        "flat_pavement_shadow": {
            "model": "Uniform opaque solid and straight rays from ARP at the pyramid centre; no terrain, steps or material response.",
            "shadowed_EN_hull_including_base_m": shadow_en,
            "external_flat_ground_shadow_area_m2": max(0.0, area(shadow_en)-area(ground_base)),
        },
        "min_max_geometry_sensitivity_fractions": slices,
        "literal_v2_pavement_equivalent_EN_from_pyramid_base_m": scene.ground(v2_center, enu),
    }
    if date == "2023-03-08":
        result["difference_from_published_v3_center_px"] = diff(proposed_rc, windows["march_author_rc"])
    return result


def main():
    inputs = json.loads((HERE / "inputs.json").read_bytes())
    results = {day: compute(day, metadata, inputs) for day, metadata in inputs["scene_transport"]["scenes"].items()}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
