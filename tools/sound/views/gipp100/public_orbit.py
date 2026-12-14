"""Derive Khufu zero-Doppler geometry from public Sentinel-1 orbit state vectors."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin
from xml.etree import ElementTree
from zipfile import ZipFile
import json
import math
import re

import requests


HERE = Path(__file__).resolve().parent
CATALOG = HERE.parent / "gipp99" / "cdse.json"
STEP = "https://step.esa.int/auxdata/orbits/Sentinel-1/"
SITE = (31.134358, 29.979175)
C = 299792458
LAMBDA = C / 5.405e9
MAX_NETWORK_BYTES = 20_000_000
TIMES = re.compile(r"_(20\d{6}T\d{6})_V(20\d{6}T\d{6})_(20\d{6}T\d{6})")


def iso(value):
    time = datetime.fromisoformat(value.removeprefix("UTC=").replace("Z", "+00:00"))
    return time.replace(tzinfo=timezone.utc) if time.tzinfo is None else time


def compact_date(value):
    return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def from_eof(buf):
    with ZipFile(BytesIO(buf)) as zipped:
        entry = next(x for x in zipped.infolist() if x.filename.endswith(".EOF"))
        if entry.file_size > 8_000_000:
            raise ValueError("Orbit member exceeds the small XML limit")
        orbit = ElementTree.fromstring(zipped.read(entry))
    state = orbit.findall(".//OSV")
    return [
        {
            "utc": iso(x.findtext("UTC")).isoformat(),
            "pos_m": [float(x.findtext(s)) for s in ("X", "Y", "Z")],
            "vel_m_per_s": [float(x.findtext(s)) for s in ("VX", "VY", "VZ")],
        }
        for x in state
    ]


def vector_difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def xyz(lon_deg, lat_deg, height):
    a = 6378137.0
    e2 = 6.6943799901413165e-3
    lon, lat = map(math.radians, (lon_deg, lat_deg))
    normal = a / math.sqrt(1 - e2 * math.sin(lat)**2)
    return ((normal + height) * math.cos(lat) * math.cos(lon),
            (normal + height) * math.cos(lat) * math.sin(lon),
            (normal * (1 - e2) + height) * math.sin(lat))


def hermite(before, after, when):
    t0, t1 = iso(before["utc"]), iso(after["utc"])
    duration = (t1 - t0).total_seconds()
    u = (when - t0).total_seconds() / duration
    p, v = [], []
    for a, b, m, n in zip(before["pos_m"], after["pos_m"], before["vel_m_per_s"], after["vel_m_per_s"]):
        p.append((2*u**3 - 3*u**2 + 1)*a + (-2*u**3 + 3*u**2)*b
                 + duration*((u**3 - 2*u**2 + u)*m + (u**3 - u**2)*n))
        v.append(((6*u**2 - 6*u)*a + (-6*u**2 + 6*u)*b)/duration
                 + (3*u**2 - 4*u + 1)*m + (3*u**2 - 2*u)*n)
    return p, v


def geometry(osv, lon, lat, height):
    target = xyz(lon, lat, height)
    def f(utc):
        for left, right in zip(osv, osv[1:]):
            if iso(left["utc"]) <= utc <= iso(right["utc"]):
                pos, vel = hermite(left, right, utc)
                r = vector_difference(pos, target)
                return dot(r, vel), r, vel
        raise ValueError("Time outside sampled orbit")

    lo, hi = iso(osv[0]["utc"]), iso(osv[-1]["utc"])
    if not f(lo)[0] < 0 < f(hi)[0]:
        raise ValueError("Zero-Doppler root not bracketed")
    for _ in range(32):
        t = lo + (hi - lo)/2
        if f(t)[0] < 0:
            lo = t
        else:
            hi = t
    t = lo + (hi - lo)/2
    _, r, v = f(t)
    rr = math.sqrt(dot(r, r))
    radial = [x / rr for x in r]
    lon, lat = map(math.radians, (lon, lat))
    east = (-math.sin(lon), math.cos(lon), 0)
    north = (-math.sin(lat)*math.cos(lon), -math.sin(lat)*math.sin(lon), math.cos(lat))
    up = (math.cos(lat)*math.cos(lon), math.cos(lat)*math.sin(lon), math.sin(lat))
    enu = [dot(radial, unit) for unit in (east, north, up)]
    step = timedelta(milliseconds=50)
    radial_rate_grad = (f(t + step)[0] - f(t - step)[0]) / (0.1 * rr)
    return {
        "zero_doppler_utc": t.isoformat(),
        "range_m": rr,
        "line_of_sight_target_to_satellite_enu": enu,
        "incidence_from_ellipsoid_normal_deg": math.degrees(math.acos(enu[2])),
        "azimuth_toward_satellite_deg_clockwise_from_north": math.degrees(math.atan2(enu[0], enu[1])) % 360,
        "orbit_heading_deg_clockwise_from_north": math.degrees(math.atan2(dot(v, east), dot(v, north))) % 360,
        "ecef_speed_m_per_s": math.sqrt(dot(v, v)),
        "two_way_range_time_s": 2 * rr / C,
        "stationary_doppler_rate_magnitude_hz_per_s": 2 * radial_rate_grad / LAMBDA,
    }


def collect():
    consumed = 0
    session = requests.Session()
    session.trust_env = False
    def fetch(url, limit):
        nonlocal consumed
        with session.get(url, timeout=(7, 20), stream=True) as response:
            response.raise_for_status()
            b = response.raw.read(limit + 1, decode_content=True)
        consumed += len(b)
        if len(b) > limit or consumed > MAX_NETWORK_BYTES:
            raise ValueError("Bounded public orbit download exceeded")
        return b

    indices = {}
    catalogs = json.loads(CATALOG.read_text())["result"]
    out = []
    for window in catalogs.values():
        for row in window["Bursts"]["rows"]:
            if row["PolarisationChannels"] != "VV":
                continue
            b = iso(row["ContentDate"]["Start"])
            mission = "S1" + row["PlatformSerialIdentifier"]
            candidates = []
            for kind in ("POEORB", "RESORB"):
                base = f"{STEP}{kind}/{mission}/{b.year}/{b.month:02}/"
                if base not in indices:
                    page = fetch(base, 2_000_000).decode("utf-8")
                    names = re.findall(r'href="([^"]+\.EOF\.zip)"', page)
                    indices[base] = [(name, tuple(map(compact_date, TIMES.search(name).groups()))) for name in names]
                candidates = [(n, dates) for n, dates in indices[base] if dates[1] <= b - timedelta(minutes=2)
                              and dates[2] >= b + timedelta(minutes=2)]
                if candidates:
                    break
            if not candidates:
                out.append({"parent": row["ParentProductName"], "access": "no suitable orbit in the two official directories"})
                continue
            name, validity = max(candidates, key=lambda entry: (min((b-entry[1][1]), (entry[1][2]-b)), entry[1][0]))
            url = urljoin(base, name)
            raw = fetch(url, 1_000_000)
            states = [a for a in from_eof(raw) if abs((iso(a["utc"])-b).total_seconds()) <= 31]
            out.append({"parent": row["ParentProductName"], "content_time_utc": row["ContentDate"],
                        "burst_azimuth_first_line_utc": row["AzimuthTime"], "orbit_url": url,
                        "orbit_type": kind, "orbit_sha256": sha256(raw).hexdigest(),
                        "validity_utc": [v.isoformat() for v in validity[1:]], "osv": states})
    return {"source_catalog": "../gipp99/cdse.json", "orbit_and_index_network_bytes": consumed,
            "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": out}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch bounded public ESA orbit files and save their local state-vector windows")
    args = parser.parse_args()
    file = HERE / "orbit-anchors.json"
    if args.fetch:
        file.write_text(json.dumps(collect(), indent=2) + "\n")
    source = json.loads(file.read_text())
    report = []
    for row in source["rows"]:
        base = {k: v for k, v in row.items() if k != "osv"}
        states = row.get("osv")
        if states:
            base.update(geometry_75m=geometry(states, *SITE, 75),
                        sensitivity_0m=geometry(states, *SITE, 0),
                        sensitivity_225m=geometry(states, *SITE, 225))
        report.append(base)
    (HERE / "orbit-geometry.json").write_text(json.dumps({"target_lon_lat": SITE, "rows": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
