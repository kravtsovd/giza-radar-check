#!/usr/bin/env python3
"""Sample a public Giza surface mesh using local tiles and no textures."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import requests

from measure_contours import GRID_CHECKS, PIN, SCALE, ll_from_map, map_from_en

HERE = Path(__file__).resolve().parent
LAYER = "https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0"
ITEM = "https://www.arcgis.com/sharing/rest/content/items/361144e4d2684049bc840117bd5dfdd5?f=pjson"
METRES_PER_DEGREE = np.array([96505, 110852])
# Only leaves near the ridge and held-out control points. Keep requests serial.
NODE_IDS = (104, 145, 224, 247, 354, 374, 277, 298, 302, 432, 462, 487)


def resource(url, filename, cap, fetch):
    path = HERE / filename
    if not path.exists():
        if not fetch:
            raise SystemExit("Pass --fetch to obtain the bounded public inputs")
        chunks = bytearray()
        with requests.get(url, stream=True, timeout=12) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=16384):
                chunks.extend(chunk)
                if len(chunks) > cap:
                    raise ValueError(f"Response exceeded {cap} bytes")
        path.write_bytes(chunks)
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw


def load_tiles(fetch):
    metadata = {}
    for page in sorted({i // 64 for i in NODE_IDS}):
        source = resource(f"{LAYER}/nodepages/{page}", f"work-esri-node{page}.gz", 100_000, fetch)
        metadata.update({n["index"]: n for n in json.loads(source)["nodes"]})
    results = {}
    for ident in NODE_IDS:
        node = metadata[ident]
        assert not node.get("children")
        layout = node["mesh"]["geometry"]
        assert layout["resource"] == ident and layout["definition"] == 0
        url = f"{LAYER}/nodes/{ident}/geometries/0"
        source = resource(url, f"work-esri-mesh{ident}.bin", 3_000_000, fetch)
        count, feature_count = struct.unpack_from("<II", source)
        assert count == layout["vertexCount"] and feature_count == 0 and count % 3 == 0
        local = np.frombuffer(source, dtype="<f4", offset=8, count=3 * count).reshape((-1, 3, 3))
        tris = local.astype(np.float64) + np.asarray(node["obb"]["center"], dtype=np.float64)
        results[ident] = (tris, {
            "node": ident, "url": url, "center_lon_lat_egm96_m": node["obb"]["center"],
            "uncompressed_bytes": len(source), "uncompressed_sha256": hashlib.sha256(source).hexdigest(),
            "vertex_count": count,
        })
    return results


def intersect(point, height_data):
    """Return the uppermost mesh face and triangle size at a lon/lat point."""
    results = []
    for ident, (tris, _) in height_data.items():
        if ((tris[:, :, :2].min(axis=(0, 1)) > point) | (tris[:, :, :2].max(axis=(0, 1)) < point)).any():
            continue
        rel = (tris[:, :, :2] - point) * METRES_PER_DEGREE
        inside_rect = ((rel.min(axis=1) <= 0) & (rel.max(axis=1) >= 0)).all(axis=1)
        coords = rel[inside_rect]
        if not len(coords):
            continue
        a, b, c = np.moveaxis(coords, 1, 0)
        ab, ac = b - a, c - a
        det = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (ac[:, 0] * a[:, 1] - ac[:, 1] * a[:, 0]) / det
            v = (ab[:, 1] * a[:, 0] - ab[:, 0] * a[:, 1]) / det
        inside_tri = (abs(det) > 1e-8) & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7)
        z = tris[inside_rect, :, 2][inside_tri]
        z_at_point = z[:, 0] + u[inside_tri] * (z[:, 1] - z[:, 0]) + v[inside_tri] * (z[:, 2] - z[:, 0])
        for value, triangle in zip(z_at_point, coords[inside_tri]):
            max_edge = np.linalg.norm(triangle - np.roll(triangle, 1, axis=0), axis=1).max()
            results.append((float(value), ident, float(max_edge)))
    if not results:
        return None
    height, ident, max_edge = max(results)
    return dict(height_m_egm96=round(height, 3), node=ident, max_projected_triangle_edge_m=round(max_edge, 3),
                vertical_spread_of_overlaps_m=round(height - min(item[0] for item in results), 3))


def sample_profile(data, origin, cross):
    profile = []
    for north in range(-42, 31):
        xy = [origin[0] + cross * SCALE[0], origin[1] - north * SCALE[1]]
        height = intersect(ll_from_map(xy), data)
        profile.append({"north_m_from_aera_crest_axis": north, **(height or {})})
    return profile


def summarize_profile(profile, origin, easting):
    samples = {point["north_m_from_aera_crest_axis"]: point for point in profile}
    if any("height_m_egm96" not in point for point in samples.values()):
        raise ValueError("Profile intersects an unsampled mesh area")
    peak = max(range(-22, 5), key=lambda i: samples[i]["height_m_egm96"])
    height = samples[peak]["height_m_egm96"]
    crest = ll_from_map((origin[0] + easting * SCALE[0], origin[1] - peak * SCALE[1]))
    cuts = {d: [round(height - samples[peak + sign * d]["height_m_egm96"], 3)
                for sign in (1, -1)] for d in (12, 15, 20)}
    return {
        "crest_lon_lat": crest,
        "crest_height_m_egm96": height,
        "crest_north_m_from_aera_axis": peak,
        "north_south_crest_relief_m": cuts,
        "max_triangle_edge_within_15m_m": max(
            samples[i]["max_projected_triangle_edge_m"] for i in range(peak - 15, peak + 16)
        ),
    }


def sample_control(ident, data):
    (e, n), _, surveyed_height = GRID_CHECKS[ident]
    values = []
    for dn in (-3, 0, 3):
        for de in (-3, 0, 3):
            height = intersect(ll_from_map(map_from_en((e - 500000 + de, n - 100000 + dn))), data)
            values.append({"east_north_m": [de, dn], **(height or {})})
    return {"survey_height_m_alexandria": surveyed_height, "lon_lat": ll_from_map(map_from_en((e-500000, n-100000))),
            "mesh_xyz": values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    data = load_tiles(args.fetch)
    plots = json.loads((HERE / "contours.json").read_text())
    profiles = []
    for section in plots["cross_ridge_profiles"]:
        origin = section["crest_cross_section_pdf_xy_pt"]
        rows = {str(e): sample_profile(data, origin, e) for e in (-3, 0, 3)}
        profiles.append({
            "origin_pdf_xy_pt": origin,
            "aera_crest_lon_lat": section["crest_cross_section_lon_lat"],
            "summary_by_east_offset_m": {
                offset: summarize_profile(profile, origin, int(offset)) for offset, profile in rows.items()
            },
            "profiles_by_east_offset_m": rows,
        })
    print(json.dumps({
        "source": LAYER, "service_item": ITEM, "z_datum": "EGM96 (EPSG:5773)",
        "nodes": [meta for _, meta in data.values()],
        "profiles": profiles,
        "piras_marker": {"lon_lat": PIN, **intersect(PIN, data)},
        "control_points": {ident: sample_control(ident, data) for ident in ("GP8", "GP10")},
    }, indent=2))


if __name__ == "__main__":
    main()
