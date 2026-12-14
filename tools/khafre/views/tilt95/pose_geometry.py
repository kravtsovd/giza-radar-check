"""Direction-only comparison with the two printed Lynch poses.

Historical poses: Lynch, LBL-2180 / CONF-730541-4, pp. 7-8 (Figs. 7-8).
https://digital.library.unt.edu/ark:/67531/metadc1024842/m2/1/high_res_d/4426923.pdf
Detector comparison point: Alvarez et al., Science 167 (1970), p. 834.
https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=3

Run from any directory with Python 3. Optional --overlay uses Pillow and the
local west.png and ne_b.png crops. Every computation uses scalar arithmetic.
"""
import argparse
from itertools import product
import json
from math import acos, atan2, cos, degrees, hypot, radians, sin, sqrt, tan
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DETECTOR = (15.5, 4.0, 0.0)
TRANSLATIONS = {"base": (0.0, 0.0, 0.0), "tip": (-5.19, -4.36, 3.22)}
# True azimuths assumed from descriptors, rather than measured compass angles.
AXES = {"west": (270.0, 45.0), "ne": (45.0, 35.0)}
# The first tuple gives the illustrative apex and horizon picks, in crop px.
# Remaining tuples bracket plausible visual picks, rather than statistical errors.
REGISTRATION = {
    "west": ((270, 151, 304), (249, 136, 283), (292, 181, 327)),
    "ne": ((257, 286, 321), (247, 273, 311), (273, 297, 330)),
}
# Petrie 1883, p. 125 for E/N; Lehner 1997 for approximate base level difference.
LANDMARKS = {"west": (0.0, 0.0, 136.4), "ne": (13165.8*0.0254, 13931.6*0.0254, 128.5)}


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def subtract(a, b):
    return tuple(x-y for x, y in zip(a, b))


def angles(ray):
    e, n, z = ray
    return degrees(atan2(e, n)) % 360, degrees(atan2(z, hypot(e, n)))


def frame(azimuth, elevation):
    a, h = map(radians, (azimuth, elevation))
    up = (-sin(a)*sin(h), -cos(a)*sin(h), cos(h))
    right = (cos(a), -sin(a), 0.0)
    view = (sin(a)*cos(h), cos(a)*cos(h), sin(h))
    return right, up, view


def sep(ray, view):
    projection = dot(ray, view)/sqrt(dot(ray, ray))
    return degrees(acos(min(1.0, max(-1.0, projection))))


def minimum_axis_sep(bounds, axis):
    """Maximize the direction cosine over the solid exterior box."""
    # A tangency in a face interior has its own stationary point. The point on
    # the face parallel to the look vector is exact for a ray intersecting it.
    candidate = list(product(*bounds))
    for dimension, endpoints in enumerate(bounds):
        other = [k for k in range(3) if k != dimension]
        if axis[dimension] != 0:
            for face in endpoints:
                t = face/axis[dimension]
                ray = tuple(t*k for k in axis)
                if t > 0 and all(bounds[k][0] <= ray[k] <= bounds[k][1] for k in other):
                    return 0.0
        for side in product(*(bounds[k] for k in other)):
            ray = [0.0, 0.0, 0.0]
            for k, value in zip(other, side):
                ray[k] = value
            # Stationary point of (a + b*t)/sqrt(c + t*t) along this edge.
            a, c = dot(ray, axis), dot(ray, ray)
            if a:
                ray[dimension] = axis[dimension]*c/a
                if endpoints[0] <= ray[dimension] <= endpoints[1]:
                    candidate.append(tuple(ray))
    return min(sep(p, axis) for p in candidate)


def detector_box(row, shift):
    x, y, zlo, zhi, dx, dy = row
    e, n, _ = subtract((y+shift[0], -x+shift[1], 0.0), DETECTOR)
    return ((e-dy/2, e+dy/2), (n-dx/2, n+dx/2), (zlo+shift[2], zhi+shift[2]))


def tangent(ray, pose, parity):
    right, up, view = frame(*AXES[pose])
    denominator = dot(ray, view)
    if denominator <= 0:
        return None
    return parity*dot(ray, right)/denominator, dot(ray, up)/denominator


def fitted_camera(pose, picks, parity):
    apex = subtract(LANDMARKS[pose], DETECTOR)
    u, v = tangent(apex, pose, parity)
    px, py, horizon = picks
    k = tan(radians(AXES[pose][1]))
    f = (horizon-py)/(v+k)
    return (px-f*u, horizon-f*k, f)


def uv_to_px(ray, pose, camera, parity):
    uv = tangent(ray, pose, parity)
    if uv is None:
        return None
    cx, cy, f = camera
    return cx+f*uv[0], cy-f*uv[1]


def rounded(vals):
    return [round(v, 2) for v in vals]


def run():
    source = json.loads((ROOT.parents[2] / "data/evidence/khafre/muons"/"coverage.json").read_text())
    results = {
        "convention": "azimuth clockwise from true north, elevation above horizontal",
        "geometry_inputs": "angles90/coverage.json movie layouts, local +x=South and +y=East",
        "detector_comparison_ENZ_m": DETECTOR,
        "axis_az_and_el_deg": AXES,
        "landmark_az_and_el_deg": {p: rounded(angles(subtract(q, DETECTOR))) for p, q in LANDMARKS.items()},
        "display_registration": {},
        "geometries": {},
    }
    for pose, (middle, low, high) in REGISTRATION.items():
        camera = fitted_camera(pose, middle, +1)
        possible = [fitted_camera(pose, picks, +1) for picks in product(*zip(low, high))]
        fs = [v[2] for v in possible]
        results["display_registration"][pose] = dict(
            anchor_crop_x_y_horizon_px=middle,
            anchor_plausible_low=low,
            anchor_plausible_high=high,
            nominal_cx_cy_f_px=rounded(camera),
            f_range_from_pick_brackets_px=rounded((min(fs), max(fs))),
            scale_is_conditional=True,
        )
    for geometry in ("137_movie", "137_h20_scaled_base"):
        results["geometries"][geometry] = {}
        for tie, shift in TRANSLATIONS.items():
            rows = []
            for i, row in enumerate(source["movie"][geometry]["layout"][:4], start=1):
                bounds = detector_box(row, shift)
                center = tuple((low+high)/2 for low, high in bounds)
                corners = list(product(*bounds))
                item = dict(
                    landmark=i,
                    center_az_and_el_deg=rounded(angles(center)),
                    minimum_corner_elevation_deg=round(min(angles(p)[1] for p in corners), 2),
                    maximum_elevation_deg=round(degrees(atan2(bounds[2][1], hypot(
                        *(0.0 if a <= 0 <= b else min(abs(a), abs(b)) for a, b in bounds[:2])
                    ))), 2),
                    minimum_axis_separation_deg={},
                    center_axis_separation_deg={},
                    center_crop_xy_px={},
                    illustrative_crop_px_ranges={},
                    reverse_center_crop_xy_px={},
                )
                for pose, axis in AXES.items():
                    view = frame(*axis)[2]
                    item["minimum_axis_separation_deg"][pose] = round(minimum_axis_sep(bounds, view), 2)
                    item["center_axis_separation_deg"][pose] = round(sep(center, view), 2)
                    middle, low, high = REGISTRATION[pose]
                    for parity in (+1, -1):
                        camera = fitted_camera(pose, middle, parity)
                        key = f"{pose}_{parity:+d}"
                        pixel = uv_to_px(center, pose, camera, parity)
                        reverse = uv_to_px(tuple(-v for v in center), pose, camera, parity)
                        item["center_crop_xy_px"][key] = rounded(pixel) if pixel else None
                        item["reverse_center_crop_xy_px"][key] = rounded(reverse) if reverse else None
                        if pixel:
                            probes = [uv_to_px(center, pose, fitted_camera(pose, picks, parity), parity)
                                      for picks in product(*zip(low, high))]
                            item["illustrative_crop_px_ranges"][key] = [rounded((min(v), max(v))) for v in zip(*probes)]
                rows.append(item)
            results["geometries"][geometry][tie] = rows
    return results


def write_overlays(results):
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    colors = ("#ffca39", "#ff8ea4", "#9fe8ff", "#a0f2ad")
    for pose, file in (("west", "west"), ("ne", "ne_b")):
        crop = Image.open(HERE/f"{file}.png").convert("L").filter(ImageFilter.GaussianBlur(2))
        crop = ImageOps.autocontrast(crop, cutoff=0.5).convert("RGB")
        canvas = Image.new("RGB", (2*crop.width, crop.height+70), "#152030")
        overlay = ImageDraw.Draw(canvas)
        overlay.text((10, 5), "Illustrative projection only. Printed dot brightness is not a count map.", fill="white")
        for panel, parity in enumerate((+1, -1)):
            xshift = panel*crop.width
            canvas.paste(crop, (xshift, 42))
            overlay.text((xshift+10, 23), "Sky facing" if parity > 0 else "Mirrored horizontal orientation", fill="white")
            g = results["display_registration"][pose]
            x, y, hz = g["anchor_crop_x_y_horizon_px"]
            overlay.line((xshift, hz+42, xshift+crop.width, hz+42), fill="#ffaa50", width=1)
            overlay.line((xshift+x-4, y+42, xshift+x+4, y+42), fill="#ffaa50", width=2)
            overlay.line((xshift+x, y+38, xshift+x, y+46), fill="#ffaa50", width=2)
            for item, color in zip(results["geometries"]["137_h20_scaled_base"]["base"], colors):
                p = item["center_crop_xy_px"][f"{pose}_{parity:+d}"]
                if p is None:
                    continue
                px, py = p
                if 10 <= px < crop.width-10 and 10 <= py < crop.height-10:
                    px, py = px+xshift, py+42
                    overlay.ellipse((px-5, py-5, px+5, py+5), outline=color, width=2)
                    overlay.text((px+7, py-6), str(item["landmark"]), fill=color)
        overlay.text((10, crop.height+50), "Orange marks are trial apex and horizon picks. Circles show conditional exterior centers.", fill="white")
        canvas.save(HERE/f"{pose}-illustrative.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", action="store_true")
    args = parser.parse_args()
    output = run()
    (HERE/"directions.json").write_text(json.dumps(output, indent=2)+"\n")
    if args.overlay:
        write_overlays(output)


if __name__ == "__main__":
    main()
