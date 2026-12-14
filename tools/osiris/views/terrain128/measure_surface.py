#!/usr/bin/env python3
"""Sample the public I3S terrain surface along the frozen Osiris chord."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from PIL import Image
import requests

HERE = Path(__file__).resolve().parent
LAYER = "https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0"
GEOID_URL = "https://cdn.proj.org/us_nga_egm96_15.tif"
ITEM = "https://www.arcgis.com/sharing/rest/content/items/361144e4d2684049bc840117bd5dfdd5?f=pjson"
DESIGN = "https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json"
SURVEY = "https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations"
# Frozen X50 geometry, reproduced without loading any radar inputs.
ENDPOINTS = np.array([[29.97589267, 31.13380073, 75.855], [29.9755428, 31.13527728, 61.905]])
DISTANCE_STEP_DENOMINATOR = 147.685
OFFSETS = (-10, -5, 0, 5, 10)
EDGE_STATIONS = (0, 10, 20, 30, 40, 60, 80, 100, 120, 128, 134, 140, 148, 177, 249)
WGS84 = 6378137.0
ECC2 = 1 - (1 - 1 / 298.257223563) ** 2
METRES_PER_DEGREE = np.array([96505.0, 110852.0])
MAST_LL = np.array([31 + 8 / 60 + 3.11209 / 3600, 29 + 58 / 60 + 45.05570 / 3600])
MAST_EN = np.array([499999.623, 100000.260])
# Ground points from Table 3.1 and the station notes. Values are E, N, Alexandria height.
SURVEY_STATIONS = {
    "GCF1": (500120.037, 99388.414, 43.02, "in the top of a bedrock outcrop"),
    "GCF2": (499933.77, 99539.32, 60.01, "bedrock at the northwest corner of Central Field quarry"),
    "GCF3": (499882.99, 99447.09, 57.63, "top of the quarry ledge"),
    "GCF4": (499928.26, 99283.99, 45.68, "bedrock at the south end of the quarry ledge"),
    "GCF5": (499961.36, 99635.91, 60.44, "bedrock north of the upper causeway"),
    "GCF6": (500103.86, 99597.12, 46.49, "rock shoulder immediately north of the causeway"),
    "GII.1": (499867.35, 99664.27, 75.00, "on a masonry block near the stairs"),
    "GS1": (500413.56, 99537.48, 23.17, "top of third-course masonry in the Sphinx Temple"),
    "GP10": (500104.684, 100150.18, 59.070, "bedrock beyond Khufu's north base"),
}


def xyz(llh):
    lat, lon, h = np.asarray(llh).T
    phi, lam = np.radians(lat), np.radians(lon)
    n = WGS84 / np.sqrt(1 - ECC2 * np.sin(phi) ** 2)
    return np.column_stack(((n + h) * np.cos(phi) * np.cos(lam),
                            (n + h) * np.cos(phi) * np.sin(lam),
                            (n * (1 - ECC2) + h) * np.sin(phi)))


def geodetic(xyz_positions):
    x, y, z = xyz_positions.T
    radius = np.hypot(x, y)
    lat = np.arctan2(z, radius * (1 - ECC2))
    for _ in range(8):
        n = WGS84 / np.sqrt(1 - ECC2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + ECC2 * n * np.sin(lat), radius)
    h = radius / np.cos(lat) - n
    return np.column_stack((np.degrees(lat), np.degrees(np.arctan2(y, x)), h))


def chord():
    ends = xyz(ENDPOINTS)
    ecef = ends[0] + np.arange(250)[:, None] * (ends[1] - ends[0]) / DISTANCE_STEP_DENOMINATOR
    return geodetic(ecef)


def north_normal():
    phi, lam = np.radians(ENDPOINTS[0, :2])
    up = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
    normal = np.cross(up, np.diff(xyz(ENDPOINTS), axis=0)[0])
    return normal / np.linalg.norm(normal)


def make_path():
    base = chord()
    points = {d: geodetic(xyz(base) + d * north_normal()) for d in OFFSETS}
    return base, points


def survey_ll(en):
    return MAST_LL + (np.asarray(en) - MAST_EN) / METRES_PER_DEGREE


def read_resource(session, url, cap):
    data = bytearray()
    with session.get(url, timeout=10, stream=True) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=16384):
            data.extend(chunk)
            if len(data) > cap:
                raise ValueError(f"Exceeded byte cap at {url}")
    return bytes(data)


def uncompress(data):
    return gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data


class Geoid:
    def __init__(self, source):
        self.sha256 = hashlib.sha256(source).hexdigest()
        self.raster = Image.open(io.BytesIO(source))
        self.dx, self.dy, _ = self.raster.tag_v2[33550]
        _, _, _, self.west, self.north, _ = self.raster.tag_v2[33922]
        assert self.raster.tag_v2[34735][11] == 2  # RasterPixelIsPoint.

    def sample(self, lon_lat):
        lon, lat = lon_lat
        x, y = (lon - self.west) / self.dx, (self.north - lat) / self.dy
        i, j = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - i, y - j
        im = self.raster
        return ((1 - fy) * ((1 - fx) * im.getpixel((i, j)) + fx * im.getpixel((i + 1, j)))
                + fy * ((1 - fx) * im.getpixel((i, j + 1)) + fx * im.getpixel((i + 1, j + 1))))


def mesh_nodes(session, metadata_dir):
    for page in range(13):
        archived = metadata_dir / f"work-esri-node{page}.gz" if metadata_dir else None
        url = f"{LAYER}/nodepages/{page}"
        data = archived.read_bytes() if archived and archived.exists() else read_resource(session, url, 150_000)
        yield from json.loads(uncompress(data))["nodes"]


def mesh_tiles(session, positions, metadata_dir):
    for node in mesh_nodes(session, metadata_dir):
        if node.get("children") or "mesh" not in node:
            continue
        obb = node["obb"]
        center = np.array(obb["center"])
        radius = np.linalg.norm(obb["halfSize"])
        if min(np.linalg.norm((positions - center[:2]) * METRES_PER_DEGREE, axis=1)) > radius + 0.5:
            continue
        resource = node["mesh"]["geometry"]
        url = f"{LAYER}/nodes/{resource['resource']}/geometries/0"
        raw = read_resource(session, url, 1_700_000)
        binary = uncompress(raw)
        n, f = struct.unpack_from("<II", binary)
        assert n == resource["vertexCount"] and f == 0 and n % 3 == 0 and resource["definition"] == 0
        xyz_local = np.frombuffer(binary, dtype="<f4", count=n * 3, offset=8).reshape(-1, 3, 3)
        triangles = xyz_local.astype("f8") + center
        xy = (triangles[:, :, :2] - MAST_LL) * METRES_PER_DEGREE
        z = triangles[:, :, 2]
        mins, maxs = xy.min(axis=1), xy.max(axis=1)
        yield (xy, z, mins, maxs, {
            "node": node["index"], "url": url, "center_lon_lat_egm96_m": center.tolist(), "vertices": n,
            "download_bytes": len(raw), "decompressed_sha256": hashlib.sha256(binary).hexdigest(),
        })


def sample_mesh(lon_lat, tiles):
    point = (lon_lat - MAST_LL) * METRES_PER_DEGREE
    hits = []
    for xy, z, lower, upper, meta in tiles:
        if (point < lower.min(axis=0)).any() or (point > upper.max(axis=0)).any():
            continue
        valid = ((point >= lower) & (point <= upper)).all(axis=1)
        local, heights = xy[valid] - point, z[valid]
        if not len(local):
            continue
        a, b, c = np.moveaxis(local, 1, 0)
        ab, ac = b - a, c - a
        det = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (ac[:, 0] * a[:, 1] - ac[:, 1] * a[:, 0]) / det
            v = (ab[:, 1] * a[:, 0] - ab[:, 0] * a[:, 1]) / det
        inside = (abs(det) > 1e-8) & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
        heights = heights[inside]
        zh = heights[:, 0] + u[inside] * (heights[:, 1] - heights[:, 0]) + v[inside] * (heights[:, 2] - heights[:, 0])
        for h, tri in zip(zh, local[inside]):
            span = np.linalg.norm(tri - np.roll(tri, 1, axis=0), axis=1).max()
            hits.append((float(h), meta["node"], float(span)))
    if not hits:
        return None
    high = max(hits)
    return {"egm96_m": round(high[0], 4), "tile": high[1], "triangle_max_horizontal_edge_m": round(high[2], 3),
            "vertical_spread_of_intersecting_faces_m": round(high[0] - min(hits)[0], 3)}


def station_check(tiles, geoid):
    results = {}
    for name, (e, n, height, placement) in SURVEY_STATIONS.items():
        loc = survey_ll([e, n])
        samples = [sample_mesh(survey_ll([e + de, n + dn]), tiles) for dn in (-3, 0, 3) for de in (-3, 0, 3)]
        results[name] = {"gpmp_east_north_m": [e, n], "wgs84_lon_lat": loc.tolist(),
                         "survey_height_m_alexandria": height, "placement": placement,
                         "egm96_geoid_undulation_m": round(geoid.sample(loc), 5), "mesh_3m_grid": samples}
    return results


def transverse_sections(base, tiles):
    offsets = np.arange(-20, 15)
    out = []
    for i in EDGE_STATIONS:
        positions = geodetic(xyz(base[i:i + 1]) + offsets[:, None] * north_normal())
        hits = [sample_mesh(loc, tiles) for loc in positions[:, [1, 0]]]
        out.append({"P": i, "mesh_cross_track_profile": [
            {"offset_m": int(offset), **(hit or {})} for offset, hit in zip(offsets, hits)
        ]})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, help="Optional cached public node pages")
    parser.add_argument("--geoid", type=Path, help="Optional public-domain PROJ EGM96 grid")
    args = parser.parse_args()
    base, paths = make_path()
    controls = np.vstack([survey_ll([e + de, n + dn]) for e, n, _, _ in SURVEY_STATIONS.values()
                          for dn in (-3, 0, 3) for de in (-3, 0, 3)])
    sections_limits = [geodetic(xyz(base[list(EDGE_STATIONS)]) + d * north_normal())[:, [1, 0]]
                       for d in (-20, 14)]
    xy = np.vstack([path[:, [1, 0]] for path in paths.values()] + [controls, *sections_limits])
    with requests.Session() as session:
        geoid = Geoid(args.geoid.read_bytes() if args.geoid else read_resource(session, GEOID_URL, 3_000_000))
        tiles = list(mesh_tiles(session, xy, args.metadata_dir))
    paths_out = []
    for i, (lat, lon, ellipsoid) in enumerate(base):
        data = {"P": i, "lat_lon_hae_chord": [float(lat), float(lon), float(ellipsoid)], "passes": {}}
        for offset, path in paths.items():
            loc = path[i, [1, 0]]
            hit = sample_mesh(loc, tiles)
            value = geoid.sample(loc)
            item = {"lon_lat": loc.tolist(), "N_egm96_m": round(value, 6)}
            if hit is not None:
                item.update(hit)
                item["mesh_ellipsoid_m"] = round(hit["egm96_m"] + value, 4)
                item["surface_minus_chord_m"] = round(hit["egm96_m"] + value - path[i, 2], 4)
            data["passes"][offset] = item
        paths_out.append(data)
    print(json.dumps({
        "mesh_layer": LAYER, "mesh_item": ITEM, "geoid_url": GEOID_URL, "geoid_sha256": geoid.sha256,
        "survey_source": SURVEY, "design_source": DESIGN,
        "chord_endpoints_lat_lon_hae_m": ENDPOINTS.tolist(),
        "chord_ecef_step_denominator": DISTANCE_STEP_DENOMINATOR,
        "height_relation": "Ellipsoid height h = gravity-related height H + EGM96 undulation N.",
        "offset_direction": "Positive cross-track points approximately north, away from the causeway.",
        "tile_sources": [row[-1] for row in tiles], "survey_station_checks": station_check(tiles, geoid),
        "profiles": paths_out,
        "transverse_surface_sections": transverse_sections(base, tiles),
    }, indent=2))


if __name__ == "__main__":
    main()
