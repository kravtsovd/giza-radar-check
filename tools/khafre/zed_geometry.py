"""Visibility of drawings from an offset point. Coordinates in metres ENU or unregistered local xy.

Source scans, digitization and method:
https://github.com/kravtsovd/giza-radar-check/issues/37
https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831
The integrated angular sectors are geometric measures. No random pose is assumed.
"""
from __future__ import annotations
import math
import json
import argparse
from pathlib import Path
from itertools import product
import numpy as np

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831"
BOOK = "https://www.macrolibrarsi.it/data/cop/zoom/g/giza-la-citta-svelata-744854-2.jpg"
TURN = "https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4688s"
PAPER = "https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=3"
APP = (15.5, 4.0, 0.0)
TAN = math.tan(math.radians(35))


def rounded(x):
    if isinstance(x, (float, np.floating)):
        return round(float(x), 8)
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, np.ndarray):
        return rounded(x.tolist())
    if isinstance(x, (tuple, list)):
        return [rounded(a) for a in x]
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return x


# the book and moving model are separate. Pixel axes in the book are mapped toward the same side rooms.
def book(rise=137.0, registered=False, shift=(0.0, 0.0, 0.0), radius=0.0):
    dx, dy, dz = shift
    xs = (48 + dx) * 215 / 164
    ys = (38.5 + dy) * 215 / 165
    top = rise * (32 + dz) / 119
    c = np.array(
        [[-xs / 2, ys / 2], [xs / 2, ys / 2], [-xs / 2, -ys / 2], [xs / 2, -ys / 2], [0.0, 0.0]]
    )
    if registered:
        # The apparent midpoint of the four green roofs is (311,213.25).
        c += np.array([(314.0 - 311.0) * 215 / 164, (213.25 - 204.0) * 215 / 165])
    return np.c_[c, np.tile([0.0, top, 2 * radius, 2 * radius], (len(c), 1))]


def movie(data, rise=137):
    q = data["results_by_assumed_rise_m"][f"{rise:g}"]["zed_estimates"]
    assert [x["landmark"] for x in q] == [1, 2, 3, 4, 5]
    return np.array(
        [
            [t[k] for k in ("x", "y", "base_z", "roof_z", "footprint_x", "footprint_y")]
            for t in [item["estimates_m"] for item in q]
        ],
        float,
    )


def adapt(unit, height=None, pin="base", width=1.0):
    v = unit.copy()
    v[:, 4:] *= width
    if height is not None:
        if pin == "top":
            v[:, 2] = v[:, 3] - height
        elif pin == "base":
            v[:, 3] = v[:, 2] + height
        elif pin == "mid":
            midpoint = v[:, 2:4].mean(axis=1)
            v[:, 2], v[:, 3] = midpoint - height / 2, midpoint + height / 2
        else:
            raise ValueError(pin)
    return v


def in_local(az, det):
    a = np.radians(az)
    x, y = det[:2]
    return np.stack((x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)), axis=-1)


def distance(q, unit, shape):
    d = q[:, None, :] - unit[None, :, :2]
    if shape == "rectangle":
        d = np.maximum(0, abs(d) - unit[None, :, 4:] / 2)
    m = np.linalg.norm(d, axis=-1)
    if shape == "circle":
        m = np.maximum(m - unit[None, :, 4] / 2, 0)
    return m


# rotate the detector into the drawing. Membership can only change at an expanded side or corner.
def crossing_angles(det, unit, shape, angle=35.0):
    e, n, h = det
    radial = math.hypot(e, n)
    alpha = math.atan2(n, e)
    cuts = {0.0, 360.0}
    if radial < 1e-12:
        return sorted(cuts)

    def solve(x, y, c):
        r = radial * math.hypot(x, y)
        if r < 1e-12 or abs(c) > r + 1e-10:
            return
        d = math.acos(max(-1, min(1, c / r)))
        for s in (-1, 1):
            cuts.add(round(math.degrees(alpha - math.atan2(y, x) - s * d) % 360, 11))

    for x, y, base, top, w1, w2 in unit:
        radius = (top - h) * math.tan(math.radians(angle))
        if shape == "circle":
            radius += w1 / 2
        if shape == "rectangle":
            for s in [-1, 1]:
                solve(1, 0, x + s * (w1 / 2 + radius))
                solve(0, 1, y + s * (w2 / 2 + radius))
            points = [(x + dx * w1 / 2, y + dy * w2 / 2) for dx, dy in product([-1, 1], repeat=2)]
        else:
            points = [(x, y)]
        for a, b in points:
            solve(a, b, (radial**2 + a * a + b * b - radius**2) / 2)
    return sorted(cuts)


def report(unit, det, shape, angle=35.0, audit=False):
    cuts = np.asarray(crossing_angles(det, unit, shape, angle))
    dl = np.diff(cuts)
    mid = (cuts[1:] + cuts[:-1]) / 2
    limit = (unit[:, 3] - det[2]) * np.tan(np.radians(angle))

    def visible(a):
        return distance(in_local(a, det), unit, shape) < limit[None, :]

    mask = visible(mid)
    if audit:
        dense = np.arange(0.0125, 360, 0.025)
        seg = np.searchsorted(cuts, dense) - 1
        assert np.array_equal(mask[seg], visible(dense))
    outer = mask[:, :-1].sum(1)
    total = mask.sum(1)
    hist = lambda v, k: np.bincount(v, weights=dl, minlength=k + 1)
    no_outer = outer == 0
    phases = []
    for j, val in enumerate(no_outer & mask[:, -1]):
        if val:
            if phases and phases[-1][1] == cuts[j]:
                phases[-1][1] = cuts[j + 1]
            else:
                phases.append([cuts[j], cuts[j + 1]])
    return dict(
        degrees_by_structure=dl @ mask,
        degree_hist_outer=hist(outer, 4),
        degree_hist_all=hist(total, 5),
        middle_only_deg=dl @ (no_outer & mask[:, -1]),
        middle_only_arcs_deg=phases,
        none_deg=dl @ (total == 0),
        all_deg=dl @ (total == 5),
        any_outer_deg=dl @ (outer > 0),
        min_count=int(total.min()),
        max_count=int(total.max()),
    )


def extrema(unit, det):
    r = np.linalg.norm(unit[:, :2], axis=1)
    d = math.hypot(*det[:2])
    return dict(
        radius=r,
        min_horizontal_distance=abs(r - d),
        max_horizontal_distance=r + d,
        entry_rise_range=np.c_[abs(r - d) / TAN, (r + d) / TAN],
        top_cone_radius=(unit[:, 3] - det[2]) * TAN,
    )


def book_check():
    out = {}
    for rise, registered in product([137.0, 143.5], (False, True)):
        root = book(rise, registered)
        title = f"{rise:g}" + ("_frame" if registered else "_center")
        o = dict(
            layout=root,
            extrema=extrema(root, APP),
            centers=report(root, APP, "point", audit=True),
            centered_detector=report(root, (0, 0, 0), "point"),
            radii_m={},
        )
        for r in (3, 5, 7, 10):
            q = book(rise, registered, radius=r)
            o["radii_m"][str(r)] = dict(
                shifted=report(q, APP, "circle", audit=True),
                centered=report(q, (0, 0, 0), "circle"),
            )
        tested = []
        for sh in product([-4, 0, 4], [-4, 0, 4], [-3, 0, 3]):
            a = book(rise, registered, sh, radius=5)
            tested.append(
                [
                    *sh,
                    report(a, APP, "point")["any_outer_deg"],
                    report(a, APP, "circle")["any_outer_deg"],
                ]
            )
        o["sensitivity_dx_dy_dz_px_then_outer_degrees_centers_and_radius5"] = tested
        out[title] = o
    return out


def movie_check(data):
    out = {}
    for h in (137, 143.5):
        unit = movie(data, h)
        layouts = {"movie": unit, "half_width": adapt(unit, width=0.5)}
        for tag in ("base", "mid", "top"):
            layouts["h20_" + tag] = adapt(unit, 20.0, tag)
            layouts["h20_scaled_" + tag] = adapt(
                unit, 20.0, tag, width=(20 / (unit[:, 3] - unit[:, 2]))[:, None]
            )
        for name, a in layouts.items():
            row = dict(layout=a, extrema=extrema(a, APP), exposures={})
            for k, det in [
                ("main", APP),
                ("centered", (0, 0, 0)),
                ("low", (15.5, 4, -2.2)),
                ("east13", (13.5, 4, 0)),
            ]:
                row["exposures"][k] = dict(
                    detector=det,
                    roof_centers=report(a, det, "point", audit=k == "main"),
                    footprint=report(a, det, "rectangle", audit=k == "main"),
                )
            out[f"{h:g}_" + name] = row
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("estimates", type=Path)
    a = p.parse_args()
    data = json.loads(a.estimates.read_text())
    print(
        json.dumps(
            rounded(
                dict(
                    plan=PLAN,
                    sources=[BOOK, TURN, PAPER],
                    convention="Each row x,y,bottom,top,width x,width y in drawing metres. Local +x at angle phi counterclockwise from east. Cones use 35 degrees from vertical. Histograms give degrees at counts 0 through 4 or 5. A box at peak height is an exterior bound.",
                    book=book_check(),
                    movie=movie_check(data),
                )
            ),
            allow_nan=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
