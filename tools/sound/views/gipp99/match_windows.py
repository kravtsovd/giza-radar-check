"""Join independently catalogued Khufu footprints and estimate local solar elevation."""

import csv
from datetime import datetime
import json
from math import asin, cos, degrees, pi, radians, sin
from pathlib import Path

from scene_inventory import CAIRO, POINT, as_datetime


HERE = Path(__file__).resolve().parent


def elevation(time):
    """NOAA fractional-year solar approximation without refraction."""
    hour = time.hour + time.minute / 60 + time.second / 3600
    gamma = 2 * pi / 365 * (time.timetuple().tm_yday - 1 + (hour - 12) / 24)
    equation = 229.18 * (0.000075 + 0.001868 * cos(gamma) - 0.032077 * sin(gamma)
                          - 0.014615 * cos(2 * gamma) - 0.040849 * sin(2 * gamma))
    decl = (0.006918 - 0.399912 * cos(gamma) + 0.070257 * sin(gamma)
            - 0.006758 * cos(2 * gamma) + 0.000907 * sin(2 * gamma)
            - 0.002697 * cos(3 * gamma) + 0.001480 * sin(3 * gamma))
    ha = radians(((hour * 60 + equation + 4 * POINT[0]) % 1440) / 4 - 180)
    lat = radians(POINT[1])
    return round(degrees(asin(sin(lat) * sin(decl) + cos(lat) * cos(decl) * cos(ha))), 1)


def local(iso):
    return as_datetime(iso).astimezone(CAIRO).isoformat(timespec="milliseconds")


def source_window(utc):
    cairo = as_datetime(utc).astimezone(CAIRO)
    day = cairo.date().isoformat()
    if cairo.year == 2025:
        return "within TUM campaign dates" if "2025-11-09" <= day <= "2025-11-17" else "GFZ register window only"
    if "2026-11-17" <= day <= "2026-11-26":
        return "near 22 Nov ministry report; no shot log"
    return "November search window only"


def read_index(name):
    return json.loads((HERE / f"{name}.json").read_text())["result"]


def main():
    asf, cdse = read_index("asf"), read_index("cdse")
    rows = []
    for window, found in cdse.items():
        asf_window = asf[window]
        slcs = {v["sceneName"] for v in asf_window["SLC"]["rows"] if v["polygon_covers_point"]}
        assert slcs == {v["Name"].removesuffix(".SAFE") for v in found["Products"]["rows"]}
        burst_rows = asf_window["BURST"]["rows"]
        for b in found["Bursts"]["rows"]:
            if b["PolarisationChannels"] != "VV":
                continue
            match = next(a for a in burst_rows if a["burst"]["absoluteBurstID"] == b["AbsoluteBurstId"]
                         and a["polarization"] == "VV" and a["polygon_covers_point"])
            assert b["polygon_covers_point"]
            start, end = b["ContentDate"]["Start"], b["ContentDate"]["End"]
            out = {
                "window": window, "mission": "Sentinel-1" + b["PlatformSerialIdentifier"],
                "parent_id": b["ParentProductName"].removesuffix(".SAFE"), "complex_product": "IW SLC",
                "utc_start": start, "utc_end": end, "local_start": local(start), "local_end": local(end),
                "catalog_time_basis": "CDSE burst content time",
                "local_solar_elevation_deg": elevation(as_datetime(start)),
                "field_date_support": source_window(start), "timed_sweep_match": "unverified",
                "data_access": "open scientific data via account; metadata verified without credentials",
                "asf_burst_start_utc": match["startTime"], "asf_burst_stop_utc": match["stopTime"],
                "cdse_azimuth_time_utc": b["AzimuthTime"], "relative_path": b["RelativeOrbitNumber"],
                "burst_id": b["BurstId"], "orbit_direction": b["OrbitDirection"],
            }
            rows.append(out)
        for n in asf_window["NISAR"]["rows"]:
            if n["processingLevel"] != "RSLC" or not n["polygon_covers_point"]:
                continue
            start, end = n["startTime"], n["stopTime"]
            kinds = {m["processingLevel"] for m in asf_window["NISAR"]["rows"]
                     if m["startTime"] == start and m["polygon_covers_point"]}
            assert kinds == {"RSLC", "GSLC", "GCOV"}
            rows.append({
                "window": window, "mission": "NISAR", "parent_id": n["sceneName"], "complex_product": "L1 RSLC + L2 GSLC",
                "utc_start": start, "utc_end": end, "local_start": local(start), "local_end": local(end),
                "catalog_time_basis": "ASF scene interval; Khufu azimuth time unavailable",
                "local_solar_elevation_deg": elevation(as_datetime(start)),
                "field_date_support": source_window(start), "timed_sweep_match": "unverified",
                "data_access": "open scientific data via Earthdata account; metadata verified without credentials",
                "relative_path": n["pathNumber"], "orbit_direction": n["flightDirection"],
            })
    rows.sort(key=lambda r: as_datetime(r["utc_start"]))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE / "passes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
