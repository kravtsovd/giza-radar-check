"""Audit archived summary numbers with Python's standard library."""
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
PINS = json.loads((BASE / "source_pins.json").read_text())
NX, NY, NZ = 64, 64, 32
WIDTH, DEPTH = 800.0, 460.0
DX, DY, DZ = WIDTH / NX, WIDTH / NY, DEPTH / NZ
N_ALL = NX * NY * NZ
V_CELL = DX * DY * DZ
VOLUME_ALL = V_CELL * N_ALL
BACKGROUND = 3500.0
TRANSITION = 0.05 * BACKGROUND
SPEED_P50 = 0.70 * BACKGROUND
BIG_ROOM_VOLUME_M3 = 930000.0


def read_verified(pin):
    # pin external byte strings and never execute the listed upstream code.
    source=BASE / pin["relative_path"]
    if source.is_file():data=source.read_bytes()
    else:
        from urllib.request import urlopen
        assert pin["raw_url"].startswith("https://raw.githubusercontent.com/Bender1011001/GeoAnomalyMapper/")
        with urlopen(pin["raw_url"],timeout=40) as r:data=r.read(pin["bytes"]+1)
    assert len(data) == pin["bytes"]
    assert hashlib.sha256(data).hexdigest() == pin["sha256"]
    git_blob = f"blob {len(data)}\0".encode() + data
    assert hashlib.sha1(git_blob).hexdigest() == pin["git_blob_sha1"]
    return data


def full_grid_fraction_above(n_component, p_mean, p_test):
    # Missing scores may all be zero and the component's high scores can be 1.
    conservative_mean = p_mean - 0.000001
    count_at_or_below = math.floor(n_component * (1 - conservative_mean) / (1 - p_test))
    return (n_component - min(n_component, count_at_or_below)) / N_ALL


def speed_for_score(p):
    return SPEED_P50 + TRANSITION * math.log((1 - p) / p)


def distance_m(a, b):
    lat_a, lon_a = map(math.radians, a)
    lat_b, lon_b = map(math.radians, b)
    u = math.sin((lat_b - lat_a) / 2) ** 2
    v = math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_b - lon_a) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(u + v))


def nad27_to_wgs84(lat_lon):
    # EPSG:1173, Clarke 1866 to WGS84 via a geocentric translation.
    lat, lon = map(math.radians, lat_lon)
    a, b = 6378206.4, 6356583.8
    e2 = 1 - (b / a) ** 2
    prime_vertical = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    x = prime_vertical * math.cos(lat) * math.cos(lon) - 8
    y = prime_vertical * math.cos(lat) * math.sin(lon) + 160
    z = prime_vertical * (1 - e2) * math.sin(lat) + 176
    a = 6378137.0
    b = a * (1 - 1 / 298.257223563)
    e2 = 1 - (b / a) ** 2
    hxy = math.hypot(x, y)
    theta = math.atan2(z * a, hxy * b)
    wgs_lat = math.atan2(z + (e2 * (a / b) ** 2) * b * math.sin(theta) ** 3,
                         hxy - e2 * a * math.cos(theta) ** 3)
    return [math.degrees(wgs_lat), math.degrees(math.atan2(y, x))]


def verify_component(component):
    n = component["voxel_count"]
    assert component["volume_m3"] == n * V_CELL
    extents = sorted(component["extent_m"])
    aspect = [extents[2] / extents[0], extents[1] / extents[0]]
    assert aspect == component["aspect_ratios"]
    assert (max(aspect) < 2) == (component["shape_classification"] == "SPHERICAL")
    z = component["depth_m"]
    depth_priority = 0.65 * z / DEPTH + 0.35 * component["depth_range_m"][1] / DEPTH
    speed_drop = (BACKGROUND - component["mean_wave_speed_ms"]) / (BACKGROUND - 300.0)
    edge_score = min(component["edge_sharpness"] / 0.3, 1)
    evidence = (
        0.45 * component["mean_void_probability"] + 0.25 * speed_drop
        + 0.15 * edge_score + 0.15 * component["artificiality_score"]
    )
    deep_score = evidence * (1 + 0.75 * depth_priority) / 1.75
    assert math.isclose(depth_priority, component["depth_priority_score"], abs_tol=1e-7)
    assert math.isclose(evidence, component["void_evidence_score"], abs_tol=1e-7)
    assert math.isclose(deep_score, component["deep_target_score"], abs_tol=1e-7)
    assert component["surface_anomaly_at_centroid"] is None
    assert component["fused_confidence_score"] == component["deep_target_score"]
    return {"id": component["id"], "voxel_count": n, "volume_m3": n * V_CELL,
            "recomputed_deep_score": deep_score, "extent_m": component["extent_m"],
            "c_mean_ms": component["mean_wave_speed_ms"], "p_mean": component["mean_void_probability"]}


def audit_scene(record):
    assert record["resolution_profile"] == "quick"
    assert record["data_source"] == "sentinel1_cband"
    components = record["top_deep_targets"]
    assert len(components) == record["anomaly_count"]
    main = max(components, key=lambda component: component["voxel_count"])
    n = main["voxel_count"]
    other_n = N_ALL - n
    assert main["extent_m"] == [WIDTH, WIDTH, DEPTH]
    assert 0 < other_n < NX * NY
    p = main["mean_void_probability"]
    xyz = main["centroid_m"]
    index_sums = [
        (xyz[0] + WIDTH / 2) / DX * n - n / 2,
        (xyz[1] + WIDTH / 2) / DY * n - n / 2,
        xyz[2] / DZ * n - n / 2,
    ]
    assert all(abs(s - round(s)) < 1e-7 for s in index_sums)
    mid = DEPTH / 2.0
    excluded_centroid = [
        -n * xyz[0] / other_n,
        -n * xyz[1] / other_n,
        (N_ALL * mid - n * xyz[2]) / other_n,
    ]
    z_extent_max = (mid - DZ / 2) * other_n / n
    assert abs(xyz[2] - mid) <= z_extent_max
    z_nodes_deep = sum(k / (NZ - 1) >= 0.80 for k in range(NZ))
    n_deep = z_nodes_deep * NX * NY
    separation_plane = NZ * NY
    return {
        "target": record["target_name"],
        "target_coordinates_lat_lon": record["coordinates"],
        "locked_product_ids": record["locked_product_ids"],
        "declared_acquisition_from_chip_filename": record["outputs"]["target_local_slc"].split("\\")[-1]
        .removesuffix("_target_local.npy"),
        "product_lock_enforced": record["locked_product_enforced"],
        "embedding_prior_used": record["embedding_prior_used"],
        "components": [verify_component(component) for component in components],
        "largest_component_grid_fraction": n / N_ALL,
        "centroid_xyz_m": xyz,
        "centroid_offset_from_box_middepth_m": xyz[2] - mid,
        "centroid_possible_range_m_given_only_count": [mid - z_extent_max, mid + z_extent_max],
        "component_integer_xyz_lattice_index_sums": list(map(round, index_sums)),
        "complement_n": other_n,
        "complement_centroid_xyz_m": excluded_centroid,
        "full_grid_lower_fraction_strictly_above_score": {
            str(t): full_grid_fraction_above(n, p, t) for t in (0.5, 0.8, 0.9, 0.95)
        },
        "deepest_normalized_z_gte_0p8_grid_rows": z_nodes_deep,
        "fraction_of_those_rows_in_main_component_at_least": (n_deep - other_n) / n_deep,
        "component_score_deficit_from_unity": n * (1 - p),
        "score_deficit_of_a_full_yz_separation_plane_at_score_0p5": 0.5 * separation_plane,
    }


def main():
    verified = {key: read_verified(pin) for key, pin in PINS.items()}
    scenes = {key: audit_scene(json.loads(verified[key]))
              for key in ("carlsbad", "negative_plains", "unknown_scan")}
    nps_entrance_nad27 = [32 + 10 / 60 + 37 / 3600, -(104 + 26 / 60 + 26 / 3600)]
    nps_entrance = nad27_to_wgs84(nps_entrance_nad27)
    amphitheater = [32.176925, -104.441256]
    target = scenes["carlsbad"]["target_coordinates_lat_lon"]
    target = [target["lat"], target["lon"]]
    entrance_offset = distance_m(target, nps_entrance)
    component = scenes["carlsbad"]["components"][0]
    map_box = [120, 225, 1335, 885]
    map_entrance = [1130, 677]
    map_radius = max(math.hypot(x - map_entrance[0], y - map_entrance[1]) * 152.4 / (548 - 351)
                     for x in (map_box[0], map_box[2]) for y in (map_box[1], map_box[3]))
    known_room_comparison = {
        "nps_natural_entrance_nad27_lat_lon": nps_entrance_nad27,
        "nps_natural_entrance_wgs84_lat_lon_epsg1173": nps_entrance,
        "nps_bat_amphitheater_lat_lon": amphitheater,
        "earth_mean_radius_m": 6371008.8,
        "distance_entrance_to_declared_target_m": entrance_offset,
        "distance_amphitheater_to_declared_target_m": distance_m(target, amphitheater),
        "distance_amphitheater_to_converted_entrance_m": distance_m(amphitheater, nps_entrance),
        "nominal_800m_square_circumradius_m": WIDTH / math.sqrt(2),
        "min_entrance_to_nominal_square_m": entrance_offset - WIDTH / math.sqrt(2),
        "historic_mapped_passages_outer_radius_rounded_up_m": 1000,
        "historic_map_outline_bounding_box_ltrb_px": map_box,
        "historic_map_natural_entrance_approx_px": map_entrance,
        "historic_map_500ft_scale_ticks_x_px": [351, 548],
        "historic_map_radius_before_rounding_up_m": map_radius,
        "min_historical_outlines_to_nominal_square_m": entrance_offset - WIDTH / math.sqrt(2) - 1000,
        "surveyed_Big_Room_volume_m3_approx": BIG_ROOM_VOLUME_M3,
        "carlsbad_reported_component_over_Big_Room_volume": component["volume_m3"] / BIG_ROOM_VOLUME_M3,
        "upper_bound_on_IoU_if_testing_literal_Big_Room_volume": BIG_ROOM_VOLUME_M3 / component["volume_m3"],
        "Big_Room_volume_box_fraction": BIG_ROOM_VOLUME_M3 / VOLUME_ALL,
        "whole_Big_Room_volume_in_model_cell_equivalents": BIG_ROOM_VOLUME_M3 / V_CELL,
    }

    output = {
        "source_pins": PINS,
        "grid_xyz": [NX, NY, NZ],
        "grid_cell_sizes_xyz_m": [DX, DY, DZ],
        "grid_volume_m3": VOLUME_ALL,
        "grid_cell_volume_m3": V_CELL,
        "grid_middepth_m": DEPTH / 2,
        "background_velocity_ms": BACKGROUND,
        "model_velocity_ms_at_score_thresholds": {
            str(t): speed_for_score(t) for t in (0.35, 0.5, 0.8, 0.9, 0.95)
        },
        "apparent_depth_input_m_if_capped_rule_and_defaults_apply": DEPTH / 2,
        "scenes": scenes,
        "range_of_main_centroid_depths_m": max(s["centroid_xyz_m"][2] for s in scenes.values())
        - min(s["centroid_xyz_m"][2] for s in scenes.values()),
        "all_three_masks_overlap_fraction_on_shared_index_grid_at_least": 1
        - sum(scene["complement_n"] for scene in scenes.values()) / N_ALL,
        "carlsbad_geography_and_literal_Big_Room_comparison": known_room_comparison,
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
