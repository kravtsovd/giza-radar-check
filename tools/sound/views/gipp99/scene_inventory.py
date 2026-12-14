"""Read public SAR metadata only and test true footprint coverage of Khufu."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import re
from urllib.parse import quote, urljoin
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import requests


HERE = Path(__file__).resolve().parent
POINT = (31.134358, 29.979175)
WKT = f"POINT({POINT[0]} {POINT[1]})"
CAIRO = ZoneInfo("Africa/Cairo")
WINDOWS = {
    "pilot_2025": ("2025-10-26T21:00:00Z", "2025-11-18T22:00:00Z"),
    "campaign_month_2026": ("2026-10-31T22:00:00Z", "2026-11-30T22:00:00Z"),
}
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/"
UMBRA = "https://umbra-open-data-catalog.s3.amazonaws.com/"
ICEYE = "https://iceye-open-data-catalog.s3.amazonaws.com/"
CAPELLA = "https://capella-open-data.s3.us-west-2.amazonaws.com/"
RECORD_DATE = re.compile(r"20\d\d(?:-?\d\d){2}(?:T?\d{6}|-\d\d-\d\d-\d\d)")


def as_datetime(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def date_from_name(value):
    found = RECORD_DATE.search(value)
    if not found:
        return None
    digits = re.sub(r"\D", "", found.group())
    return datetime.strptime(digits, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def in_window(value):
    if value is None:
        return None
    return next((key for key, (a, b) in WINDOWS.items() if as_datetime(a) <= value < as_datetime(b)), None)


def ring_contains(ring, point):
    x, y = point
    inside = False
    for first, last in zip(ring, ring[1:] + ring[:1]):
        x1, y1 = first[:2]
        x2, y2 = last[:2]
        determinant = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(determinant) <= 1e-12 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            inside = not inside
    return inside


def covers(geometry, point=POINT):
    kind = geometry["type"]
    if kind == "GeometryCollection":
        return any(covers(part, point) for part in geometry["geometries"])
    coords = geometry["coordinates"]
    polygon_set = [coords] if kind == "Polygon" else coords
    if kind not in {"Polygon", "MultiPolygon"}:
        return False
    return any(ring_contains(p[0], point) and not any(ring_contains(hole, point) for hole in p[1:]) for p in polygon_set)


def get(url, **kw):
    # Read catalog objects only. Retry transient publisher errors once.
    for attempt in range(2):
        try:
            response = requests.get(url, timeout=(6, 20), **kw)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            if attempt or getattr(error.response, "status_code", 503) < 500 and error.response is not None:
                raise


def asf():
    output = {}
    for window, (start, stop) in WINDOWS.items():
        output[window] = {}
        for product in ("SLC", "BURST", "NISAR"):
            params = {"intersectsWith": WKT, "start": start, "end": stop, "output": "geojson", "maxResults": 500}
            if product == "NISAR":
                params.update(dataset="NISAR", processingLevel="RSLC,GSLC,GCOV")
            else:
                params.update(platform="Sentinel-1A,Sentinel-1B,Sentinel-1C,Sentinel-1D", processingLevel=product, beamMode="IW")
            rsp = get(ASF, params=params)
            features = rsp.json()["features"]
            rows = []
            names = ("sceneName", "startTime", "stopTime", "processingLevel", "flightDirection", "polarization",
                     "platform", "pathNumber", "frameNumber", "orbit", "beamModeType", "groupID", "burst",
                     "sensor", "conceptID", "collectionName", "rangeBandwidth", "mainBandPolarization",
                     "sideBandPolarization", "frameCoverage")
            for feature in features:
                props, geo = feature["properties"], feature["geometry"]
                row = {name: props[name] for name in names if name in props}
                row.update(geometry=geo, polygon_covers_point=covers(geo))
                if props.get("startTime"):
                    row["start_cairo"] = as_datetime(props["startTime"]).astimezone(CAIRO).isoformat()
                rows.append(row)
            output[window][product] = {"query": rsp.url, "rows": rows}
    return output


def cdse():
    output = {}
    for window, (start, stop) in WINDOWS.items():
        output[window] = {}
        for kind in ("Products", "Bursts"):
            common = (f"ContentDate/Start ge {start} and ContentDate/Start lt {stop} and "
                      f"OData.CSC.Intersects(area=geography'SRID=4326;{WKT}')")
            type_filter = ("Collection/Name eq 'SENTINEL-1' and contains(Name,'_IW_SLC__1S')"
                           if kind == "Products" else "ParentProductType eq 'IW_SLC__1S'")
            rsp = get(CDSE + kind, params={"$filter": f"{common} and {type_filter}",
                                          "$top": 100, "$orderby": "ContentDate/Start asc"})
            body = rsp.json()
            if body.get("@odata.nextLink"):
                raise ValueError("CDSE pagination omitted")
            rows = []
            for entry in body["value"]:
                names = ("Id", "Name", "ParentProductName", "ParentProductId", "ContentDate", "GeoFootprint", "Online",
                         "SwathIdentifier", "AzimuthTime", "BurstId", "AbsoluteBurstId", "PlatformSerialIdentifier",
                         "PolarisationChannels", "OrbitDirection", "RelativeOrbitNumber")
                row = {name: entry[name] for name in names if name in entry}
                row["polygon_covers_point"] = covers(entry["GeoFootprint"])
                row["start_cairo"] = as_datetime(entry["ContentDate"]["Start"]).astimezone(CAIRO).isoformat()
                rows.append(row)
            output[window][kind] = {"query": rsp.url, "rows": rows}
    return output


def list_s3(base, prefix):
    keys, queries = [], []
    params = {"list-type": 2, "prefix": prefix, "max-keys": 1000}
    while True:
        rsp = get(base, params=params)
        queries.append(base + f"?list-type=2&prefix={quote(prefix)}&max-keys=1000")
        xml = ElementTree.fromstring(rsp.content)
        keys.extend(key.text for key in xml.findall(".//{*}Contents/{*}Key"))
        token = xml.findtext("{*}NextContinuationToken")
        if not token:
            return keys, {"request_template": queries[0], "pages": len(queries), "keys": len(keys)}
        params["continuation-token"] = token


def commercial_item(url):
    try:
        doc = get(url).json()
        geo = doc.get("geometry")
        if not geo:
            return {"url": url, "result": "no footprint"}
        props = doc.get("properties", {})
        point_coverage = covers(geo)
        inferred_time = date_from_name(url)
        start = props.get("start_datetime") or props.get("datetime")
        end = props.get("end_datetime")
        timestamp = start and as_datetime(start) or inferred_time
        window = in_window(timestamp)
        result = {"url": url, "window": window, "result": "covers" if point_coverage else "outside"}
        if point_coverage:
            result.update(item_id=doc.get("id"), start_utc=start, end_utc=end, geometry=geo,
                          footprint_type=geo["type"], source_assets=sorted(doc.get("assets", {})),
                          metadata_property_names=sorted(props),
                          start_cairo=timestamp.astimezone(CAIRO).isoformat() if timestamp else None)
        return result
    except (ValueError, KeyError, requests.RequestException) as error:
        return {"url": url, "result": f"{type(error).__name__}: {error}"}


def probe_items(candidates):
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(commercial_item, sorted(candidates)))
    return {
        "candidates": len(results),
        "summary": dict(Counter((x.get("window") or "other") + " / " + x["result"] for x in results)),
        "matched_or_errors": [x for x in results if x["result"] != "outside"],
        "checked_items": [x["url"] for x in results],
    }


def iceye():
    base = ICEYE + "collections/iceye-sar.json"
    links = [entry["href"] for entry in get(base).json()["links"] if entry["rel"] == "item"]
    candidates = {u for u in links if in_window(date_from_name(u.rsplit("/", 1)[-1]))}
    counts = {}
    for month in ("2025/10", "2025/11", "2026/11"):
        keys, counts[month] = list_s3(ICEYE, "stac-items/" + month + "/")
        candidates.update(ICEYE + quote(k) for k in keys if k.endswith(".json") and in_window(date_from_name(k.rsplit("/", 1)[-1])))
    return {"official_collection": base, "official_collection_item_count": len(links), "listings": counts,
            **probe_items(candidates)}


def capella():
    base = CAPELLA + "stac/capella-open-data-by-datetime/"
    item_urls, day_urls, month_urls = set(), [], []
    for year, month in (("2025", "10"), ("2025", "11"), ("2026", "11")):
        monthly = f"{base}capella-open-data-{year}/capella-open-data-{year}-{month}/catalog.json"
        month_urls.append(monthly)
        for entry in get(monthly).json()["links"]:
            if entry["rel"] != "child":
                continue
            day = re.search(r"20\d\d-\d\d-\d\d", entry["href"]).group()
            if not any(in_window(as_datetime(day + "T" + clock + "Z")) for clock in ("00:00:00", "23:59:59")):
                continue
            day_url = urljoin(monthly, entry["href"])
            day_urls.append(day_url)
            for item in get(day_url).json()["links"]:
                if item["rel"] == "item":
                    url = urljoin(day_url, item["href"])
                    if in_window(date_from_name(url.rsplit("/", 1)[-1])):
                        item_urls.add(url)
    return {"month_catalogs": month_urls, "day_catalogs": day_urls, **probe_items(item_urls)}


def umbra():
    candidates, counts = set(), {}
    for prefix in ("sar-data/tasks/", "sar-data/task-data/", "open-data/"):
        keys, counts[prefix] = list_s3(UMBRA, prefix)
        candidates.update(UMBRA + quote(k) for k in keys if k.endswith(".stac.v2.json") and in_window(date_from_name(k.rsplit("/", 1)[-1])))
    return {"catalog": UMBRA + "stac/catalog.json", "listings": counts, **probe_items(candidates)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", choices=("asf", "cdse", "iceye", "capella", "umbra"))
    args = parser.parse_args()
    result = globals()[args.catalog]()
    saved = {"checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "target_lon_lat": POINT, "window_edges_utc": WINDOWS, "result": result}
    (HERE / f"{args.catalog}.json").write_text(json.dumps(saved, indent=2) + "\n")
