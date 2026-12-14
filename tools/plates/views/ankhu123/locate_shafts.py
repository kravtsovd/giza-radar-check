#!/usr/bin/env python3
"""Project the Giza V foldout onto an optical frame via Harvard EG002029.

All inputs are hand measurements in picks.json. No network or imagery is needed
for calculation. For independent remeasurement use the public links in that file.
"""
import json
import math
from pathlib import Path


def metre_scale(latitude):
    """WGS84 local scale (east and north metres per degree)."""
    e2 = 0.0066943799901413165
    phi = math.radians(latitude)
    k = 1 - e2 * math.sin(phi)**2
    s = 6378137 * math.pi / 180
    return s * math.cos(phi) / math.sqrt(k), s * (1 - e2) / k**1.5


def pixel_ll(image, point):
    west, south, east, north = image["extent_WGS84"]
    w, h = image["size"]
    return [west + (point.real + .5)*(east-west)/w, north - (point.imag + .5)*(north-south)/h]


def fit(ties, axes=(1, 1)):
    """Least-squares rotation, positive isotropic scaling and translation.

    Page x and y are pixels. Optical x and y must first become metres because
    longitude and latitude pixels have different widths at this latitude.
    """
    x = [complex(a, b) for _, a, b, _, _ in ties]
    y = [complex(u*axes[0], v*axes[1]) for _, _, _, u, v in ties]
    mx, my = sum(x)/len(x), sum(y)/len(y)
    c = sum((a-mx).conjugate()*(b-my) for a, b in zip(x, y))/sum(abs(a-mx)**2 for a in x)
    return c, my-c*mx


def apply(transform, pt):
    return transform[0] * pt + transform[1]


def project(first, second, point):
    return apply(second, apply(first, point))


def errors(ties, transform, axes, units=1.0):
    dist = {}
    for label, x, y, u, v in ties:
        target = complex(u*axes[0], v*axes[1])
        dist[label] = abs(transform(complex(x, y))-target)*units
    return {"n": len(ties), "rms_m": round(math.sqrt(sum(v*v for v in dist.values())/len(dist)), 3),
            "max_m": round(max(dist.values()), 3),
            "errors_m": {k: round(v, 3) for k, v in dist.items()}}


def summarize(data):
    src = data["sources"]
    image = src["O"]
    west, south, east, north = image["extent_WGS84"]
    e, n = metre_scale(29.98)
    axes = ((east-west)*e/image["size"][0], (north-south)*n/image["size"][1])
    pin = src["pin"]["lon_lat"]
    mast = src["mast"]
    west_face_e = ((mast["lon_lat"][0]-pin[0])*e
                   - mast["offset_from_gpmp_origin_e_n_m"][0] - mast["mean_casing_side_m"]/2)
    ridge = {k: pixel_ll(src["ridge"], complex(*pt)) for k, pt in src["ridge"]["picks_xy"].items()}
    h, j, c = fit(data["H_to_O"], axes), fit(data["J_to_H"]), fit(data["C_to_H"])
    j_to_o = lambda pt: project(j, h, pt)
    c_to_o = lambda pt: project(c, h, pt)
    checks = data["J_to_O_unfitted_checks"]
    bar = [complex(*xy) for xy in src["J"]["printed_30m_bar_J_xy"]]

    def geo(loc):
        pix = complex(loc.real/axes[0], loc.imag/axes[1])
        ll = pixel_ll(image, pix)
        dx, dy = (ll[0]-pin[0])*e, (ll[1]-pin[1])*n
        return {"optical_xy_px": [round(pix.real, 2), round(pix.imag, 2)],
                "lon_lat_WGS84": [round(x, 8) for x in ll],
                "east_north_from_pin_m": [round(dx, 2), round(dy, 2)],
                "horizontal_distance_from_pin_m": round(math.hypot(dx, dy), 2),
                "west_of_Khufu_west_face_m": round(west_face_e-dx, 2),
                "east_of_main_midpoint_m": round((ll[0]-ridge["main_midpoint"][0])*e, 2)}

    # Drop a whole tomb at a time so the other corner of one structure
    # cannot supply the control we are trying to remove.
    alternatives = []
    for name in ("J_to_H", "H_to_O"):
        ties = data[name]
        for block in sorted({row[0].rsplit(" ", 1)[0] for row in ties}):
            retained = [row for row in ties if row[0].rsplit(" ", 1)[0] != block]
            alternatives.append((fit(retained), h) if name == "J_to_H" else (j, fit(retained, axes)))

    def report(x, y):
        point = complex(x, y)
        loc = j_to_o(point)
        return {**geo(loc), "max_shift_dropping_one_building_m":
                round(max(abs(project(a, b, point)-loc) for a, b in alternatives), 3)}

    frame = [report(*p) for p in src["J"]["map_border_outer_J_xy"]]
    minimum = min(r["east_north_from_pin_m"][0] for r in frame)
    gaps = {k: round(minimum-(p[0]-pin[0])*e, 2) for k, p in ridge.items()}
    rock = {k: report(x, y) for k, (x, y, _) in data["rock_observations_J_xy_and_printed_pages"].items()}
    detail = fit(data["A_to_J"])
    extra = apply(detail, complex(*src["A"]["intrusive_shaft_S4450_xy"]))
    rock["S4450"] = report(extra.real, extra.imag)
    rock["S4450"]["inferred_J_xy"] = [round(extra.real, 2), round(extra.imag, 2)]
    lip_e = (ridge["extended_east_foot"][0]-pin[0])*e
    first_center = min(r["east_north_from_pin_m"][0] for r in rock.values())
    return {
        "source_check_utc": data["source_check_utc"],
        "units": "Local WGS84, x east and y south in fitting. In offsets, north is positive.",
        "east_north_m_per_degree": [round(e, 3), round(n, 3)],
        "optical_x_y_m_per_pixel": [round(v, 7) for v in axes],
        "J_30m_printed_bar_in_projected_m": round(abs(j_to_o(bar[0])-j_to_o(bar[1])), 3),
        "A_to_J_unfitted": errors(data["A_to_J_unfitted_checks"], lambda p: apply(detail, p),
                                  (1, 1), abs(j[0])*abs(h[0])),
        "J_to_H_fit": errors(data["J_to_H"], lambda p: apply(j, p), (1, 1), abs(h[0])),
        "H_to_O_fit": errors(data["H_to_O"], lambda p: apply(h, p), axes),
        "C_to_H_fit": errors(data["C_to_H"], lambda p: apply(c, p), (1, 1), abs(h[0])),
        "C_to_O_unfitted": errors(data["C_to_O_unfitted_checks"], c_to_o, axes),
        "J_to_O_unfitted_including_weak_candidates": errors(checks, j_to_o, axes),
        "J_to_O_unfitted_excluding_two_tentative_candidates": errors(
            [r for r in checks if not r[0].startswith("tentative")], j_to_o, axes),
        "H_or_J_tomb_deletion_trials": len(alternatives),
        "J_rock_observation_placements": rock,
        "pin_west_of_Khufu_west_face_m": round(west_face_e, 2),
        "J_printed_frame_corners_not_trench_limits": frame,
        "J_printed_frame_west_of_Khufu_west_face_m": [
            f(r["west_of_Khufu_west_face_m"] for r in frame) for f in (min, max)],
        "J_printed_frame_minimum_east_of_pin_m": minimum,
        "J_printed_frame_minimum_east_of_optical_picks_m": gaps,
        "minimum_shaft_center_east_of_extended_foot_m": round(first_center-lip_e, 2),
        "assumption": "Only if target stops at or west of the chosen optical foot.",
        "stress_test": {"assumed_west_shift_of_map_m": 20, "assumed_east_shift_of_foot_m": 10,
                        "remaining_shaft_center_gap_m": round(first_center-lip_e-20-10, 2),
                        "remaining_frame_gap_m": round(gaps["extended_east_foot"]-20-10, 2),
                        "meaning": "Sensitivity example, not confidence limits or an excavation boundary."},
    }


if __name__ == "__main__":
    values = json.loads(Path(__file__).with_name("picks.json").read_text(encoding="utf-8"))
    print(json.dumps(summarize(values), indent=2))
