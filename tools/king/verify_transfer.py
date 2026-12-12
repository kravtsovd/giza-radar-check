"""Verify the frozen King's Chamber transfer bundle without reading imagery.

Python 3.10+ with NumPy and SciPy. JSON goes to stdout on success only.
The embedded receipt and output pins identify this snapshot. The King replay
NPZ pins come from the frozen public manifest, independently of those receipts.
"""

import argparse
from datetime import datetime
import hashlib
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from zipfile import BadZipFile, ZipFile

for variable in (
    "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from scipy.fft import next_fast_len
from scipy.linalg import cholesky, solve_triangular

DAYS = ("20240916", "20241004", "20250602")
SITES = ("Khufu", "Khafre", "Menkaure")
GROUPS = ("sentinel", "primary", "controls", "secondary")
KING_WINS = [31, 32, 31]
GRID = np.r_[np.arange(-150, 0), np.arange(1, 151)] / 2
RECIPES = tuple(product(("adjacent", "lag8", "fixed"), ("along", "elevation"),
                        (0.24, 0.30, 0.48), ("ordinary", "whitened")))
LOCKED = ("adjacent", "along", 0.48, "whitened")
LOCKS = {
    "transfer_lock.sha256": "ea9cd881de23f3720a150a1bba25e21b009a970e72ebdbc197865fe8d91dbe4d",
    "height_plan.sha256": "93819d3cea292274b090c4949ec69485f04bf33aa5ea0480719cb62e65e3725d",
    "heights.sha256": "763622ddf604e0afa397a5b4b1d95936b96c0b9b8c4529bf95d80b6221ecf09f",
    "king_code.sha256": "af0382df668822040d5ec923633432e370d6fb9e00ae248c01321324c04b4c04",
    "king_protocol.sha256": "c6b2a980e848788ef0e8b3b66ce33d1faa9a3ac06f3b7a01f774fb9f7caf02e3",
    "king_results.sha256": "6788cc30547ebab5cd9d7496e5d2d30ecc2a87e74f2357ab78e658b45cf4eeee",
}
PUBLIC = {
    "score.py": "60aa73d9851c36ab19ce781b198863b4717d85268b66ad59608d88726ff231c4",
    "20240916-source.json": "eaeb812e62ae622bebbd8bf9c724d62fa05300a1cdd20c20f30025fd09ec4647",
    "20241004-source.json": "53f32b38ec562761a720915163693d3eb1da6ef8dbe550a37b51c2b475788c45",
    "20250602-source.json": "0181c66d007639ab5b98091eb26c27e73b112053b698024863a8dd98df35c347",
    "20240916.npz": "defd90e6b8283428476e0e609161161357bb877f421a3c05517f2373a7f7d74b",
    "20241004.npz": "5744f053e56d729377f9d6f53aa6d81516e53b4b8a69ea4da02ceba40b6c8242",
    "20250602.npz": "899c8cca0de0a03d267a9ae165e12fca470bdfe2194d5113ae50d82d0ea12b96",
}
RESULTS = {
    "20240916_receipt.json": "f2bdaa97162819c835616b2c42e964bb6f65e8c352641e28a660695748bfb278",
    "20241004_receipt.json": "00e22e789ecc46ecd37c8f09cbcfa1ea699d734a8e439a2e3d1d99764526a2a7",
    "20250602_receipt.json": "0106510def445f4416102cc7e319a09c98004565e954b182da8f98b6da2cdaa9",
    "transfer_result.json": "a666b0f716183d2b68fc71d414d82b781103529c04ff8319ae11a32025e9b795",
    "transfer_profiles.json": "ea1230b751449feac10557b53eae3966a8a453d2a2b1cd506506e6fdc4658988",
    "height_comparisons.json": "09517cbbe1d35a3aba8b0128ea22e1029f329a03a1d832e68fcb8b32e3abb4a1",
    "height_intervals.json": "89e258f383a57a8ff82e6c95f7bdc1b198ed841b304cec5d068995d965f714b3",
}
MAX_FILE_BYTES = 8 * 1024 * 1024
GUARD_M = 1e-6
KING_COLUMNS = np.r_[0:33, -32:0]


class Invalid(ValueError):
    """Evidence did not meet the frozen contract."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def close(actual, expected, message, atol=0, rtol=0):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and
            np.allclose(actual, expected, atol=atol, rtol=rtol), message)


def ordered(value, expected, message):
    require(isinstance(value, dict) and tuple(value) == tuple(expected), message)


def check_root(path):
    def allowed(parts):
        markers = {"blind", "validation", "sealed"}
        return not any(markers.intersection(re.split(r"[^a-z]+", part.lower())) for part in parts)

    require(allowed(path.parts), "input outside King scope")
    path = path.resolve(strict=True)
    require(allowed(path.parts) and path.is_dir(), "input outside King scope")
    return path


class Bundle:
    """Read only allowlisted basenames. Hash and parse the same bytes."""

    def __init__(self, root):
        self.root = check_root(root)
        self.verified = {}

    def read(self, name, pin):
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in (".", ".."),
                "unsafe member name")
        require(re.fullmatch(r"[0-9a-f]{64}", pin) is not None, "invalid SHA-256 pin")
        try:
            fd = os.open(self.root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_FILE_BYTES,
                        f"{name}: expected a small regular file")
                raw = stream.read(MAX_FILE_BYTES + 1)
        except OSError:
            raise Invalid(f"{name}: missing or unsafe bundle member") from None
        require(len(raw) <= MAX_FILE_BYTES, f"{name}: oversized input")
        require(hashlib.sha256(raw).hexdigest() == pin, f"{name}: SHA-256 mismatch")
        self.verified[name] = pin
        return raw


def object_entries(items):
    value = dict(items)
    require(len(value) == len(items), "duplicate JSON key")
    return value


def invalid_number(_):
    raise Invalid("non-finite JSON number")


def json_data(raw):
    def number(value):
        parsed = float(value)
        require(math.isfinite(parsed), "non-finite JSON number")
        return parsed

    return json.loads(raw, object_pairs_hook=object_entries, parse_constant=invalid_number,
                      parse_float=number)


def load_npz(raw, schema):
    with ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        require([m.filename for m in members] == [f"{key}.npy" for key in schema],
                "NPZ member keys or order")
        require(sum(m.file_size for m in members) <= MAX_FILE_BYTES, "NPZ expanded size")
        arrays = {}
        for member, (key, (dtype, shape)) in zip(members, schema.items()):
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                require(version == (1, 0), "unexpected NPY header version")
                dimensions, fortran, found = np.lib.format.read_array_header_1_0(stream)
                type_ok = found.kind == "U" and 0 < found.itemsize <= 256 if dtype == "U" else found == np.dtype(dtype)
                require(type_ok and dimensions == shape and not fortran, f"{key}: NPZ dtype or shape")
                payload = stream.read()
                require(len(payload) == math.prod(shape) * found.itemsize, f"{key}: NPZ payload size")
                values = np.frombuffer(payload, dtype=found).reshape(shape)
                require(dtype == "U" or np.isfinite(values).all(), f"{key}: non-finite array")
                arrays[key] = values
    return arrays


def packet_schema(count, height_dtype):
    columns = count * 33 + 32
    return {
        "time": ("<f8", (192,)), "track": ("<c16", (192, columns)),
        "k": ("<f8", (192, columns)), "power": ("<f4", (columns,)),
        "rc": ("<f8", (columns, 2)), "enu0": ("<f8", (columns, 2)),
        "points": ("<f8", (columns, 3)), "names": ("U", (count,)),
        "height": (height_dtype, (count,)),
    }


def public_schema():
    schema = {
        "spacing": ("<f8", (2,)), "power": ("<f4", (131,)),
        "lat_lon_hae": ("<f8", (131, 3)), "native_row_col": ("<f8", (131, 2)),
        "east_north": ("<f8", (131, 2)), "look_times": ("<f8", (193,)),
    }
    for bank, count in (("adjacent", 192), ("lag8", 185), ("fixed", 192)):
        for key, dtype, shape in (
            ("times", "<f8", (count,)), ("shift", "<f8", (count, 131, 2)),
            ("correlation", "<f8", (count, 131)), ("coarse", "<i8", (count, 131, 2)),
            ("phase", "<f8", (count, 131)), ("along", "<f8", (count, 131)),
            ("elevation", "<f8", (count, 131)),
        ):
            schema[f"{bank}_{key}"] = (dtype, shape)
    return schema


def pin_sources(king, replay, results):
    code = {}
    for name, pin in LOCKS.items():
        lines = king.read(name, pin).decode("ascii").splitlines()
        for line in lines:
            checksum, member = line.split()
            require(member not in code or code[member] == checksum, "inconsistent frozen locks")
            code[member] = checksum
    frozen = {}
    for name, pin in code.items():
        if name in king.verified:
            require(king.verified[name] == pin, "nested lock digest mismatch")
        else:
            frozen[name] = king.read(name, pin)
    public_pins = json_data(frozen["public_replay.json"])
    require(set(public_pins) == {"measure.py", "geography.py", "iceye.py", "slc_core.py", "protocol.json"},
            "public replay source set")
    for name, pin in public_pins.items():
        replay.read(name, pin)
    replay.read("score.py", PUBLIC["score.py"])
    archive = {name: json_data(results.read(name, pin)) for name, pin in RESULTS.items()}
    return code, frozen, archive


def ring(radii, count):
    angles = np.arange(count) * 2 * np.pi / count
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    return np.vstack([radius * directions for radius in radii])


STEPS = np.vstack(([0., 0.], ring((8, 16, 24, 32), 8)))
REFERENCES = ring((48,), 32)
CENTER = (29 + 58 / 60 + 45.05570 / 3600, 31 + 8 / 60 + 3.11209 / 3600)


def geographic(en, origin):
    lat, lon, altitude = origin
    a = np.deg2rad(lat)
    w = 1 - .0066943799901413165 * np.sin(a)**2
    north = np.pi / 180 * 6378137 * (1 - .0066943799901413165) / w**1.5
    east = np.pi / 180 * 6378137 * np.cos(a) / np.sqrt(w)
    return np.column_stack((lat + en[:, 1] / north, lon + en[:, 0] / east,
                            np.full(len(en), altitude)))


def public_scene(day, manifest, replay):
    ordered(manifest, ("npz_sha256", "slc_files"), "scene manifest fields")
    name = f"{day}.npz"
    require(manifest["npz_sha256"] == PUBLIC[name], "public NPZ pin differs from frozen scene")
    by_ext = {Path(row["relative_path"]).suffix: row for row in manifest["slc_files"]}
    require(len(manifest["slc_files"]) == 2 and set(by_ext) == {".json", ".tif"}, "scene asset set")
    file = f"{day}-source.json"
    receipt = json_data(replay.read(file, PUBLIC[file]))
    ordered(receipt, ("start", "end", "product", "input_sha256", "input_bytes", "metadata",
                      "metadata_sha256", "protocol_sha256", "output_sha256"), "public source receipt fields")
    for ext, name_key, sha_key in ((".json", "metadata", "metadata_sha256"),
                                   (".tif", "product", "input_sha256")):
        row = by_ext[ext]
        require(receipt[name_key] == Path(row["relative_path"]).name and
                receipt[sha_key] == row["sha256"] and day in receipt[name_key],
                "public scene or asset identity")
    require(receipt["protocol_sha256"] == replay.verified["protocol.json"] and
            receipt["output_sha256"] == PUBLIC[name] and type(receipt["input_bytes"]) is int and
            receipt["input_bytes"] > 0 and datetime.fromisoformat(receipt["end"]) >
            datetime.fromisoformat(receipt["start"]), "public source provenance")
    public = load_npz(replay.read(name, PUBLIC[name]), public_schema())
    require(np.all(public["spacing"] > 0) and np.all(public["power"] >= 0) and
            np.all(np.diff(public["look_times"]) > 0), "public spacing, power or chronology")
    close(public["adjacent_times"], (public["look_times"][:-1] + public["look_times"][1:]) / 2,
          "public adjacent times")
    labels = public["east_north"][:99].reshape(3, 33, 2)
    for group in labels:
        close(group - group[:1], STEPS, "public original peer order", atol=1e-12)
    close(public["east_north"][-32:], REFERENCES, "public reference order", atol=1e-12)
    return public


def king_guard(packet, public):
    shifts = (public["adjacent_shift"] * public["spacing"])[:, KING_COLUMNS]
    track = shifts[..., 0] + 1j * shifts[..., 1]
    delta = float(np.max(np.abs(packet["track"][:, KING_COLUMNS] - track)))
    require(math.isfinite(delta) and delta <= GUARD_M, "King public track guard")
    close(packet["time"], public["adjacent_times"], "King public timestamps")
    close(packet["k"][:, KING_COLUMNS], public["adjacent_along"][:, KING_COLUMNS] / .48,
          "King public steering")
    close(packet["power"][KING_COLUMNS], public["power"][KING_COLUMNS], "King public power")
    close(packet["rc"][KING_COLUMNS], public["native_row_col"][KING_COLUMNS], "King native projection")
    close(packet["points"][KING_COLUMNS], public["lat_lon_hae"][KING_COLUMNS], "King geographic order",
          atol=1e-9)
    close(packet["enu0"][KING_COLUMNS], public["east_north"][KING_COLUMNS], "King EN order", atol=1e-9)
    return delta


def layout(plan, public, site):
    origins = {row[0]: row[1:] for row in plan["other_origins_lat_lon_hae"]}
    names = {key: value for group in GROUPS for key, value in plan[group].items()
             if (site == "Khufu" and key not in origins) or key == site}
    if site == "Khufu":
        close(names["King"][:2], public["east_north"][0], "King center in plan", atol=1e-9)
        names["King"] = [*public["east_north"][0], names["King"][2]]
    origin = (*CENTER, public["lat_lon_hae"][0, 2]) if site == "Khufu" else origins[site]
    en = np.vstack([*(STEPS + value[:2] for value in names.values()), REFERENCES])
    return names, en, geographic(en, origin)


def verify_packet(day, site, entry, bundle, plan, public):
    names, en, points = layout(plan, public, site)
    keys = ("file", "sha256", "names", "margin_px", "native_origin", "native_shape", "quality")
    ordered(entry, keys + (("king_track_max_delta_m",) if site == "Khufu" else ()), "receipt fields")
    filename = f"{day}_{site}_original.npz"
    require(entry["file"] == filename and entry["names"] == list(names), "packet identity or target order")
    heights = np.array([value[2] for value in names.values()])
    packet = load_npz(bundle.read(filename, entry["sha256"]), packet_schema(len(names), heights.dtype))
    require(packet["names"].tolist() == list(names), "NPZ target order")
    close(packet["height"], heights, "planned labels")
    close(packet["enu0"], en, "planned offset and reference order", atol=1e-9)
    close(packet["points"], points, "geographic positions", atol=1e-9)
    close(packet["time"], public["adjacent_times"], "packet time grid")
    require(np.all(packet["power"] >= 0), "negative radar power")
    origin, shape = entry["native_origin"], entry["native_shape"]
    require(len(origin) == len(shape) == 2 and
            all(type(v) is int and v >= 0 for v in origin) and
            all(type(v) is int and 0 < v < 10000 and v == next_fast_len(v) for v in shape),
            "crop geometry type or size")
    centers = np.floor(packet["rc"]) + 1 - origin
    margin = int(np.min(np.minimum(centers, shape - centers)))
    require(type(entry["margin_px"]) is int and margin == entry["margin_px"] and margin >= 80,
            "crop guard or receipt margin")
    quality = entry["quality"]
    ordered(quality, ("median_registration_correlation", "max_absolute_coarse_px"), "registration fields")
    require(0 <= quality["median_registration_correlation"] <= 1 and
            type(quality["max_absolute_coarse_px"]) is int and quality["max_absolute_coarse_px"] >= 0,
            "registration summary bounds")
    delta = None
    if site == "Khufu":
        template = public["native_row_col"]
        pad = np.array([148, 660] if day == DAYS[2] else [660, 148])
        lo = np.floor(template.min(axis=0)).astype(int) - pad
        hi = np.ceil(template.max(axis=0)).astype(int) + pad
        close(origin, lo, "King original crop origin")
        close(shape, [next_fast_len(int(length)) for length in hi - lo], "King original crop shape")
        close(geographic(public["east_north"], (*CENTER, points[0, 2])), public["lat_lon_hae"],
              "public original template", atol=1e-9)
        delta = king_guard(packet, public)
        require(delta == entry["king_track_max_delta_m"], "King track receipt delta")
        stack = list(names).index("Stack") * 33
        stack_band = slice(stack, stack + 33)
        for key in ("rc", "points", "power"):
            close(packet[key][stack_band], packet[key][:33], "shared King and Stack image geometry")
        for key in ("track", "k"):
            close(packet[key][:, stack_band], packet[key][:, :33], "shared King and Stack measurement")
    return packet, margin, delta


def energy(x):
    return (np.abs(x)**2).sum(axis=0)


def centered(x):
    return x - x.mean(axis=0)


def observations(packet):
    track = packet["track"]
    refs = track[:, -32:]
    common = np.median(refs.real, axis=1) + 1j * np.median(refs.imag, axis=1)
    noise = centered(refs - common[:, None])
    covariance = np.einsum("tr,ur->tu", noise, noise.conj()) / 32
    diagonal = covariance.trace().real / len(covariance)
    require(math.isfinite(diagonal) and diagonal > 0, "invalid reference norm")
    covariance *= .75
    covariance.flat[::len(covariance) + 1] += .25 * diagonal
    return track[:, :-32] - common[:, None], cholesky(covariance, lower=True)


def focus(observed, k, heights, chol):
    atoms = centered(np.exp(1j * k[:, :, None] * heights))
    z = solve_triangular(chol, atoms.reshape(len(k), -1), lower=True).reshape(atoms.shape)
    y = solve_triangular(chol, centered(observed), lower=True)
    denominator = energy(y)[:, None] * energy(z)
    require(np.isfinite(denominator).all() and np.all(denominator > 0), "invalid focus norm")
    scores = np.abs((y.conj()[:, :, None] * z).sum(axis=0))**2 / denominator
    require(np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1 + 1e-12)), "invalid focus")
    return scores


def strict_wins(values):
    return int(np.count_nonzero(values[0] > values[1:]))


def check_row(row, stored, h, observed, k, power, en, refs, chol, rivals):
    exact = focus(observed, k, np.r_[h, rivals], chol)
    fixed = exact[:, 0]
    close(stored["fixed_offsets"], fixed, "fixed offset scores", atol=1e-13, rtol=2e-9)
    close(row["match_Gallery_King_Stack_Void"], exact[0, 1:], "exact rival scores",
          atol=1e-13, rtol=2e-9)
    close([row["focus"], row["best_peer"], row["median_peer"]],
          [fixed[0], fixed[1:].max(), np.median(fixed[1:])], "fixed score summary",
          atol=1e-13, rtol=2e-9)
    ranks = [strict_wins(values) for values in (fixed, power, energy(observed))]
    require(row["ranks"] == ranks and row["gate"] is (ranks[0] >= 31 and ranks[0] > max(ranks[1:])),
            "fixed ranks or comparator gate")
    scores, wins = np.asarray(stored["focus_profile"]), np.asarray(stored["rank_profile"])
    require(scores.shape == wins.shape == GRID.shape and np.all((0 <= scores) & (scores <= 1)) and
            wins.dtype.kind == "i" and np.all((0 <= wins) & (wins <= 32)), "archived profile bounds or shape")
    ix = int(np.argmax(scores))
    passing = GRID[(wins >= 31) & (wins > max(ranks[1:]))].tolist()
    require(row["height"] == h and row["peak"] == GRID[ix] and row["peak_score"] == scores[ix] and
            row["grid_pass"] == passing and row["n_grid_pass"] == len(passing) and
            row["n_better_labels"] == np.count_nonzero(scores > row["focus"] + 1e-12) and
            row["within_3m"] is bool(abs(GRID[ix] - h) <= 3), "archived profile summary")
    grid_index = np.flatnonzero(GRID == h)
    if len(grid_index):
        close(scores[grid_index], np.array([fixed[0]]), "fixed label in archived profile", atol=1e-13, rtol=2e-9)
        close(wins[grid_index], np.array([ranks[0]]), "fixed rank in archived profile")
    step = float(np.abs(np.diff(k[:, 0] * h)).max())
    close(row["phase_step_rad"], step, "phase step", atol=1e-12)
    require(row["injected_max"] in GRID and
            row["sampling_check"] is (abs(row["injected_max"] - h) <= .5 and step < np.pi),
            "archived injection decision")
    distance = np.linalg.norm(en[:, None, :] - refs[None, :, :], axis=2).min(axis=1)
    close(row["at"]["neighbor_minima"], distance[1:], "reference distance", atol=1e-10)
    close([row["at"]["center"], row["at"]["min_neighbors"]], [distance[0], distance[1:].min()],
          "reference distance summary", atol=1e-10)
    return ranks


def check_overlap(saved, day, packet, observed):
    names = packet["names"].tolist()
    pairs = (("King", "Stack"), ("Gallery", "Void")) if "King" in names else ()
    require(len(saved) == len(pairs), "overlap pair count")
    for row, pair in zip(saved, pairs):
        require(row["pair"] == list(pair), "overlap pair order")
        i, j = (names.index(name) * 33 for name in pair)
        pixels = np.abs(np.floor(packet["rc"][i]) - np.floor(packet["rc"][j]))
        if day == DAYS[2]:
            pixels = pixels[::-1]
        close(row["delta_az_rg_px"], pixels, "overlap pixel displacement")
        a, b = centered(observed[:, [i, j]]).T
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        require(norm > 0 and math.isfinite(norm), "overlap track norm")
        close([row["distance_m"], row["coarse_fraction"], row["fine_fraction"], row["track_corr_abs"]],
              [np.linalg.norm(packet["enu0"][i] - packet["enu0"][j]),
               np.prod(np.maximum(0, 1 - pixels / 128)),
               np.prod(np.maximum(0, 1 - pixels / np.array([24, 32]))),
               abs(np.vdot(a, b)) / norm], "overlap summary", atol=1e-12)


def check_transfer_summary(result, plan, names):
    a, b = (result["days"][day]["rows"] for day in DAYS[1:])
    ordered(result["both"], names, "two-date target coverage")
    both = {}
    for name in names:
        x, y = a[name], b[name]
        both[name] = {
            "location": x["gate"] and y["gate"],
            "height": x["within_3m"] and y["within_3m"],
            "sampling": x["sampling_check"] and y["sampling_check"],
            "signed_heights_passing_both": sorted(set(x["grid_pass"]) & set(y["grid_pass"])),
        }
    require(both == result["both"], "two-date result mismatch")
    locations = [name for name in plan["primary"] if both[name]["location"]]
    heights = [name for name in locations if both[name]["height"] and both[name]["sampling"]]
    controls = [name for name in plan["controls"] if both[name]["location"]]
    transfer = len(locations) >= 2 and not controls
    require(result["locations"] == locations and result["heights"] == heights and
            result["control_pass"] == controls and result["transfer"] is transfer and
            result["transfer_without_stack"] is (transfer and {"Gallery", "Void"}.issubset(locations)) and
            result["metric"] is (transfer and len(heights) >= 2), "transfer or metric verdict mismatch")
    passing = [name for name in names if both[name]["location"]]
    return {
        "transfer": transfer,
        "transfer_without_stack": result["transfer_without_stack"],
        "metric": result["metric"],
        "primary_location_pass_count": len(locations),
        "primary_metric_pass_count": len(heights),
        "control_pass_count": len(controls),
        "all_label_pass_count_by_date": {day: sum(row["gate"] for row in item["rows"].values())
                                         for day, item in result["days"].items()},
        "two_date_pass_count": len(passing),
        "two_date_pass_count_deduplicating_king_stack": len(passing) - int(
            "King" in passing and "Stack" in passing),
        "king_passing_labels_on_both_dates_m": both["King"]["signed_heights_passing_both"],
    }


def check_tally(row, setting, event):
    ordered(row, ("hits", "n_earlier_grid", "distinct_points", "at_actual_center",
                  "at43_points", "matches"), "height count fields")
    matches = {}
    positions = []
    for point, height, picked, winners in row["matches"]:
        require(type(point) is int and 0 <= point < 33 and height in GRID and
                type(picked) is int and 0 <= picked < len(RECIPES), "height match coordinate or setting")
        require(all(type(w) is int and 0 <= w < len(RECIPES) for w in winners) and
                winners == sorted(set(winners)), "all-date recipe IDs")
        position = (height, point)
        require(position not in matches, "duplicate height match")
        if event == "all_three":
            must_pass = picked if setting == "selected" else RECIPES.index(LOCKED)
            require((bool(winners) if setting == "any_one_recipe" else must_pass in winners),
                    "all-date match lacks its qualifying recipe")
        positions.append(position)
        matches[position] = (picked, winners)
    require(positions == sorted(positions) and row["hits"] == len(positions) and
            row["n_earlier_grid"] == sum(abs(height) <= 44 for height, _ in positions) and
            row["distinct_points"] == len({point for _, point in positions}) and
            row["at_actual_center"] == [height for height, point in positions if point == 0] and
            row["at43_points"] == [point for height, point in positions if height == 43],
            "height tally disagrees with match rows")
    return matches


def check_height_counts(data, code):
    require(data["plan"] == code["height_plan.json"] and data["code"] == code["heights.py"] and
            data["scorer"] == PUBLIC["score.py"], "height count provenance")
    require(data["order"] == ["/".join(map(str, recipe)) for recipe in RECIPES] and
            data["columns"] == ["point index", "signed height", "setting index picked on September",
                                "setting indices passing all dates"], "height recipe order or match columns")
    # Only King's layout is exposed in the report. Other public comparison layouts
    # are used solely to check archived coverage and counts.
    ordered(data["layouts"], ("King", "Queen", "Subterranean"), "height comparison layout coverage")
    summary = {}
    for layout_name, row in data["layouts"].items():
        require(row["n_center_label_pairs"] == len(GRID) * 33 and len(row["rank_ties"]) == len(DAYS) and
                all(type(v) is int and v >= 0 for v in row["rank_ties"]), "height comparison date or pair count")
        chosen = row["at43_chosen"]
        counts = row["selection_counts"]
        require(len(chosen) == 33 and all(type(i) is int and 0 <= i < len(RECIPES) for i in chosen) and
                all(key in {str(i) for i in range(len(RECIPES))} and type(v) is int and v > 0
                    for key, v in counts.items()) and sum(counts.values()) == len(GRID) * 33 and
                all(chosen.count(i) <= counts.get(str(i), 0) for i in set(chosen)),
                "height selection cardinality")
        events = {}
        for method in ("selected", "fixed", "any_one_recipe"):
            ordered(row[method], ("transfer", "all_three"), "height event coverage")
            events[method] = {event: check_tally(result, method, event) for event, result in row[method].items()}
            transfer = events[method]["transfer"]
            all_dates = events[method]["all_three"]
            require(all(transfer.get(k) == v for k, v in all_dates.items()), "all-date matches absent from transfer")
        for event, any_matches in events["any_one_recipe"].items():
            for method in ("selected", "fixed"):
                require(all(any_matches.get(k) == v for k, v in events[method][event].items()),
                        "recipe-specific matches absent from any-recipe count")
        any_transfer = events["any_one_recipe"]["transfer"]
        require({k: v for k, v in any_transfer.items() if v[1]} == events["any_one_recipe"]["all_three"] and
                all(picked == chosen[p] for (h, p), (picked, _) in any_transfer.items() if h == 43),
                "any-recipe all-date IDs or September picks disagree")
        if layout_name == "King":
            require(chosen[0] == RECIPES.index(LOCKED), "King September choice at 43 m")
            summary = {method: {event: len(matches) for event, matches in values.items()}
                       for method, values in events.items()}
            summary["transfer_matches_without_all_date_recipe"] = sum(not v[1] for v in any_transfer.values())
    return summary


def king_signed_contrast(profiles, banks):
    """Re-score a few King-only contrasts without running the signed grid."""
    heights = np.array([-43., -28., 43., 43.5])
    grid_indices = np.searchsorted(GRID, heights)
    report = {}
    for day, (observed, k, chol, ranks) in zip(DAYS, banks):
        scores = focus(observed, k, heights, chol)
        wins = np.count_nonzero(scores[:1] > scores[1:], axis=0)
        stored = profiles["days"][day]["King"]
        close(scores[0], np.asarray(stored["focus_profile"])[grid_indices],
              "King signed contrast score", atol=1e-13, rtol=2e-9)
        close(wins, np.asarray(stored["rank_profile"])[grid_indices], "King signed contrast wins")
        report[day] = [
            {"label_m": float(h), "score": float(score), "focus_wins": int(win),
             "gate": bool(win >= 31 and win > max(ranks[1:]))}
            for h, score, win in zip(heights, scores[0], wins)
        ]
    return report


def check_intervals(data, plan, bank_by_date):
    require(data["days"] == list(DAYS) and data["mode"] == list(LOCKED), "height interval date or recipe order")
    limits = np.array([plan[key] for key in ("wall_base_inches", "floor_inches", "soffit_inches")]) * plan["inch_m"]
    floor, soffit = limits[1:]
    wide = floor + np.array([-1, 1]) * plan["floor_allowance_in"] * plan["inch_m"]
    close(data["actual_ranges_wall_floor_soffit_m"], limits, "survey ranges", atol=1e-12)
    close(data["wider_floor_m"], wide, "survey allowance", atol=1e-12)
    anchors = np.unique(np.r_[limits.ravel(), wide, 43, floor.mean(), soffit.mean(), limits[1:].mean()])
    probes = data["check_points"]
    close([row["h"] for row in probes], anchors, "height interval probe coverage", atol=1e-12)

    def direct(heights):
        by_date = []
        for observed, k, chol, ranks in bank_by_date:
            scores = focus(observed, k, heights, chol)
            wins = np.count_nonzero(scores[:1] > scores[1:], axis=0)
            cut = max(31, max(ranks[1:]) + 1)
            require(cut <= 32, "impossible archived interval rank cutoff")
            margins = scores[0] - np.sort(scores[1:], axis=0)[cut - 1]
            by_date.append((wins, scores[0], margins))
        return np.asarray(by_date)

    probe_data = direct(anchors)
    for i, row in enumerate(probes):
        close(row["wins"], probe_data[:, 0, i], "height probe wins")
        close(row["scores"], probe_data[:, 1, i], "height probe scores", atol=1e-13, rtol=2e-9)
        close(row["margins"], probe_data[:, 2, i], "height probe margins", atol=1e-13, rtol=2e-9)
    for event, start in (("transfer", 1), ("all_three", 0)):
        row = data[event]
        intervals = np.asarray(row["open_intervals_m"])
        require(intervals.ndim == 2 and intervals.shape[1] == 2 and
                np.all(np.diff(intervals.ravel()) > 0) and
                np.all((intervals >= 41) & (intervals <= 49)), "height interval order or bounds")
        bounds = direct(intervals.ravel())[start:, 2, :].min(axis=0)
        close(bounds, np.zeros_like(bounds), "recorded interior interval endpoints", atol=1e-10)
        require(np.all(direct(intervals.mean(axis=1))[start:, 2, :].min(axis=0) > 0),
                "recorded interval interior fails")
        for name, (low, high) in (("pass_fraction_of_surveyed_floor", floor),
                                  ("fraction_with_allowance", wide), ("fraction_of_soffit", soffit)):
            overlap = np.maximum(0, np.minimum(high, intervals[:, 1]) - np.maximum(low, intervals[:, 0]))
            close(row[name], overlap.sum() / (high - low), "height interval fraction", atol=1e-12)
    return len(probes)


def verify(king_root, results_root, replay_root):
    king, results, replay = map(Bundle, (king_root, results_root, replay_root))
    code, frozen, archive = pin_sources(king, replay, results)
    plan = json_data(frozen["transfer_plan.json"])
    dates = json_data(frozen["king_inputs.json"])["dates"]
    result, profiles = (archive[name] for name in ("transfer_result.json", "transfer_profiles.json"))
    require(plan["training_date"] == DAYS[0] and plan["transfer_dates"] == list(DAYS[1:]), "plan date order")
    for values in (dates, result["days"], profiles["days"]):
        ordered(values, DAYS, "date coverage or order")
    require(result["plan_sha256"] == code["transfer_plan.json"] and
            result["code_sha256"] == code["transfer.py"], "transfer result provenance")
    close(profiles["grid"], GRID, "signed archived height grid")
    rivals = [plan[group][name][2] for group, name in
              (("primary", "Gallery"), ("sentinel", "King"), ("primary", "Stack"), ("primary", "Void"))]
    report, banks = {}, []
    for day, scene in dates.items():
        public = public_scene(day, scene, replay)
        receipts = archive[f"{day}_receipt.json"]
        ordered(receipts, (f"{site}_original" for site in SITES), "receipt scene order")
        names = tuple(name for site in SITES for name in layout(plan, public, site)[0])
        require(len(names) == len(set(names)) == 24, "target coverage or duplicates")
        rows, saved_profiles = result["days"][day]["rows"], profiles["days"][day]
        ordered(rows, names, "transfer target order")
        ordered(saved_profiles, names, "profile target order")
        apertures = []
        for site, receipt in zip(SITES, receipts.values()):
            packet, margin, delta = verify_packet(day, site, receipt, results, plan, public)
            apertures.append(margin)
            observed, chol = observations(packet)
            check_overlap(result["days"][day]["overlap"] if site == "Khufu" else [], day, packet, observed)
            for i, name in enumerate(packet["names"]):
                cols = slice(i * 33, (i + 1) * 33)
                data = (observed[:, cols], packet["k"][:, cols])
                ranks = check_row(rows[name], saved_profiles[name], packet["height"][i], *data,
                                  packet["power"][cols], packet["enu0"][cols], packet["enu0"][-32:],
                                  chol, rivals)
                if name == "King":
                    report[day] = {"king_wins_focus_power_rms": ranks, "king_track_max_delta_m": delta,
                                   "packets": len(SITES), "fixed_rows": len(names)}
                    banks.append((*data, chol, ranks))
        report[day]["minimum_crop_margin_px"] = min(apertures)
    guard = [row["king_wins_focus_power_rms"][0] for row in report.values()]
    require(guard == result["guard_king"] == KING_WINS, "King rank replay guard")
    summary = check_transfer_summary(result, plan, names)
    count_summary = check_height_counts(archive["height_comparisons.json"], code)
    probe_count = check_intervals(archive["height_intervals.json"],
                                  json_data(frozen["height_plan.json"]), banks)
    return {
        "title": "King's Chamber frozen transfer verification",
        "status": "verified",
        "dates": report,
        "king_track_guard_tolerance_m": GUARD_M,
        "king_and_stack_share_measurement": True,
        "transfer_summary": summary,
        "king_height_count_cross_checks": count_summary,
        "king_signed_contrasts_recomputed": king_signed_contrast(profiles, banks),
        "height_comparison_layouts_checked": 3,
        "center_label_pairs_per_layout": len(GRID) * 33,
        "king_exact_interval_probes_recomputed": probe_count,
        "verified_sha256": {"king_tools": king.verified, "public_replay": replay.verified,
                            "transfer_results": results.verified},
        "limits": [
            "Snapshot pins were embedded for this audit. They preserve these bytes and do not attest the original measurement.",
            "Only King and its reference ring have independent public track, steering, power and native pixel comparisons.",
            "Other native projections, registration quality and radar power are checked for consistency and bound by the receipt, without fresh imagery or sensor metadata.",
            "Saved grid decisions and count ledgers are reconciled. The full score grids, injection maxima, selection ties and interval completeness are not recomputed.",
            "The legacy exact interval output lacks its own scorer and input provenance. Here it has a snapshot pin, independent point probes and interval boundary checks.",
            "All-date recipe IDs cannot recover two-date qualifying recipe IDs. Spatial score ties do not measure recipe-selection ties.",
            "No original TIFF or original sensor JSON is opened or rehashed. No pinned experiment code executes.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--king-tools", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--results", type=Path, required=True, help="Frozen king_transfer bundle")
    parser.add_argument("--replay", type=Path, required=True, help="Independent public tools/replay bundle")
    args = parser.parse_args(argv)
    try:
        report = verify(args.king_tools, args.results, args.replay)
    except Invalid as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RuntimeError, BadZipFile,
            np.linalg.LinAlgError):
        print("Verification failed: unreadable input, malformed data or invalid linear algebra",
              file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
