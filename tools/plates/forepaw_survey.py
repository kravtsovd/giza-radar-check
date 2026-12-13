"""Check the position drawn at 1:34 in https://youtu.be/3qGzfZHWbZE?t=94 .
Use measured survey grid fields. The display coordinate labels in the 2018
description are swapped. No latitude conversion or estimated map offset is needed.
"""
import argparse
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

FOLDER = Path(__file__).resolve().parent
SOURCES = {
    "survey": ("https://web.archive.org/web/20230301id_/https://www.dashfoundation.org/downloads/archaeology/survey/GDFS-2018-12xii18.kmz",
               "ed0faca84e77dfc3b2e08d7f75767c650755f669a5c01c5e66644ae85f5b4bf5"),
    "corners": ("https://web.archive.org/web/20230301id_/https://www.dashfoundation.org/downloads/archaeology/survey/Giza-Corner-Points-2v17.kmz",
                "02bded8e81b5fabbf41dba0668207c4ffe85efba7eaef552b39640dc8903c439"),
}
VIDEO = "https://www.youtube.com/watch?v=3qGzfZHWbZE"
PAPER = "https://content.scirp.org/pdf/ad_2019083015220504.pdf#page=36"


def parse(path, kind):
    # read verified placemarks only. The file includes descriptions, styles and external links.
    b = Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest() != SOURCES[kind][1]:
        raise ValueError(kind + " source digest differs")
    with ZipFile(io.BytesIO(b)) as z:
        doc, = [p for p in z.infolist() if p.filename.endswith(".kml")]
        if doc.file_size > 32000000:
            raise ValueError("invalid survey")
        root = ET.fromstring(z.read(doc))
    result = {}
    for count, item in enumerate(root.findall(".//{*}Placemark"), 1):
        desc = re.sub(r"<[^<>]+>", " ", item.findtext("{*}description"))
        match = re.search(r"Northing: *([0-9.]+) Easting: *([0-9.]+) Elevation[;:] *([-0-9.]+)", desc)
        n, e, h = map(float, match.groups())
        key = int(item.findtext("{*}name")) if kind == "survey" else count
        if key in result:
            raise ValueError(key)
        result[key] = (e, n, h, desc)
    return result


def check(survey, corners):
    # measure three perpendicular offsets from the sketch. The corner is the tip of the outer toe, not the longest middle toe.
    base = {k: p for k, p in survey.items() if "Feature Description:  Sphinx baseline" in p[3]}
    holes = {k: p for k, p in survey.items() if "Feature Description:  Drilling hole" in p[3]}
    assert len(survey) == 4569 and len(holes) == 21 and len(corners) == 15
    features = {k: int(re.search(r"Feature: *(\d+)", p[3])[1]) for k, p in holes.items()}
    assert len(set(features.values())) == len(features)
    tip = max(range(18917, 18926), key=lambda k: base[k][0])
    step = min(range(18512, 18526), key=lambda k: base[k][1])
    assert (tip, step) == (18922, 18522)
    east, rear_easting = base[tip][0], base[step][0]
    p1, p2 = base[18526], base[18527]
    origin = (east-2.875, (p1[1]+p2[1])/2+1)
    closest = sorted((math.dist(origin, v[:2]), k) for k, v in holes.items())
    k = closest[0][1]
    x, y, z, _ = holes[k]
    assert p1[0] < x < p2[0]
    edge = p1[1]+(p2[1]-p1[1])*(x-p1[0])/(p2[0]-p1[0])
    r = lambda v: round(v, 4)
    dist = [r(east-x), r(x-rear_easting), r(y-edge)]
    obs = [2.875, 3.2, 1.]
    assert features[k] == 53128
    def vec(row):
        return [r(row[i] - (x, y, z)[i]) for i in range(3)]
    within = sorted(j for j, p in survey.items() if math.dist(origin, p[:2]) < .25)
    claw_tip = max((j for j,p in base.items() if y-7 < p[1] < y), key=lambda j:base[j][0])
    south_tip = max((j for j,p in base.items() if y-17 < p[1] < y-8), key=lambda j:base[j][0])
    return {
        "archives": SOURCES, "clip": VIDEO, "figure_28_29": PAPER,
        "reading": "Exploratory identification. No direct evidence of hole date or drill bearing in the survey.",
        "video_seconds": {"sketch": [81, 96], "core_labels": [146, 147], "wider_table": [148, 150]},
        "frame_pixels_1280x720": {"sketch_at_94": [515, 220, 755, 430],
            "hole_1_label_at_146": [[1127,471],[898,569],[670,330],[863,271]],
            "hole_1_second_label_at_146": [[858,608],[585,720],[361,449],[573,356]]},
        "dip_evidence": "Sheets beside the samples at 1 m and 2 m say Hole 1 and 45 degrees. They do not show a deviation survey.",
        "survey_points": len(survey), "drill_centers": len(holes),
        "drill_centers_by_distance_m": [[k,features[k],r(d)] for d,k in closest],
        "any_survey_point_within_25_cm": within,
        "candidate_id": k, "feature": features[k], "height_asl_m": z,
        "landmark_ids": {"outer_toe": tip,"rear_step": step,"side": [18526,18527]},
        "landmarks_ENU_m_from_candidate": {str(j):vec(base[j]) for j in
            [tip,step,18526,18527,18537,claw_tip,south_tip]},
        "distances": ["west of front of outer toe", "east of back step", "north of flank"],
        "sketch_m": [[2.85,2.90],[3.20],[1.0]], "survey_m": dist,
        "survey_minus_sketch_midpoint_m": [r(a-b) for a,b in zip(dist,obs)],
        "alternate_toe_minus_collar_easting_m": r(base[18537][0]-x),
        "north_paw_farthest": claw_tip, "south_paw_farthest": south_tip,
        "north_minus_south_toe_front_easting_m": r(base[claw_tip][0]-base[south_tip][0]),
        "base_centers_ENU_m_from_candidate": {"Khufu": vec(corners[5]), "Khafre": vec(corners[10])},
        "depth_m_for_10_m_path_at_45_deg": r(10*math.sin(math.pi/4)),
        "path_m_for_5_m_depth_at_45_deg": r(5/math.sin(math.pi/4)),
        "caution": "The three offsets share landmarks. A match is not a formal probability or a chamber test."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey")
    parser.add_argument("corners")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = check(parse(args.survey, "survey"), parse(args.corners, "corners"))
    out = FOLDER / "forepaw_survey.json"
    if args.check:
        if json.loads(out.read_bytes()) != json.loads(json.dumps(data)):
            raise ValueError("different result")
    else:
        out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(data["candidate_id"], data["survey_m"], data["drill_centers_by_distance_m"][:2])


if __name__ == "__main__":
    main()

