"""Capture numerical metadata from the public vendor objects. No image or echo data."""
import hashlib
import json
import re
import struct
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


def range_read(url, start, size):
    end = start + size - 1
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=15) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(
            f"bytes {start}-{end}/"
        ):
            raise ValueError(f"Server did not honor the metadata byte range for {url}")
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError(f"Incomplete metadata byte range for {url}")
    return data


def json_read(url):
    with urllib.request.urlopen(url, timeout=15) as response:
        data = response.read(500_001)
    if len(data) > 500_000:
        raise ValueError("Metadata exceeded the fixed read limit")
    return json.loads(data), hashlib.sha256(data).hexdigest()


def at(node, path):
    return node.findtext("/".join("{*}" + term for term in path.split("/")))


def numeric(node, path):
    text = at(node, path)
    return float(text) if text is not None else None


def vector(node, path, names="XYZ"):
    return [numeric(node, f"{path}/{name}") for name in names]


def read_cphd(spec):
    url = spec["url"]
    header = range_read(url, 0, 1024).split(b"\x0c")[0].decode("ascii")
    layout = dict(re.findall(r"(\w+)\s+:=\s+([^\n]+)", header))
    xml_start = int(layout["XML_BLOCK_BYTE_OFFSET"])
    xml_size = int(layout["XML_BLOCK_SIZE"])
    assert 0 < xml_size < 500_000
    xml_data = range_read(url, xml_start, xml_size)
    xml = ET.fromstring(xml_data)
    pvp_start = int(layout["PVP_BLOCK_BYTE_OFFSET"])
    stride = int(at(xml, "Data/NumBytesPVP"))
    channel = xml.find("{*}Data/{*}Channel")
    num = int(at(channel, "NumVectors"))
    assert pvp_start + num * stride <= int(layout["SIGNAL_BLOCK_BYTE_OFFSET"])
    fields = {
        "time": ("TxTime", ">d"), "tx": ("TxPos", ">ddd"), "rx": ("RcvPos", ">ddd"),
        "srp": ("SRPPos", ">ddd"), "fmin": ("FX1", ">d"), "fmax": ("FX2", ">d"),
        "signal": ("SIGNAL", ">q"),
    }
    if at(xml, "PVP/SIGNAL/Offset") is None:
        fields.pop("signal")
    offsets = {
        field: (8 * int(at(xml, f"PVP/{pvp_name}/Offset")), fmt)
        for field, (pvp_name, fmt) in fields.items()
    }
    start = spec["first_signal_index"]
    last = spec["last_signal_index"]
    assert 0 <= start < last < num
    samples = []
    for step in range(5):
        index = round(start + (last - start) * step / 4)
        pos = pvp_start + index * stride
        data = range_read(url, pos, stride)
        row = {"index": index, "metadata_byte_offset": pos}
        for field, (offset, fmt) in offsets.items():
            values = struct.unpack_from(fmt, data, offset)
            row[field] = values[0] if len(values) == 1 else values
        samples.append(row)
    return {
        "source_url": url,
        "metadata_xml_offset": xml_start,
        "metadata_xml_bytes": xml_size,
        "metadata_xml_sha256": hashlib.sha256(xml_data).hexdigest(),
        "pvp_vector_bytes": stride,
        "number_of_vectors_in_channel": num,
        "reference_slant_range_m": numeric(xml, "ReferenceGeometry/Monostatic/SlantRange"),
        "reference_srp_m": vector(xml, "ReferenceGeometry/SRP/ECF"),
        "xml_clock_origin_as_stated": at(xml, "Global/Timeline/CollectionStart"),
        "transmit_band_min_max_hz": [numeric(xml, f"Global/FxBand/{name}") for name in ("FxMin","FxMax")],
        "sampled_pvp": samples,
    }


def read_sicd(url):
    fixed = range_read(url, 0, 360)
    assert fixed.startswith(b"NITF02.10")
    header_size = int(fixed[354:360])
    assert 360 <= header_size <= 200_000
    header = range_read(url, 0, header_size)
    cursor = 360

    def read_int(size):
        nonlocal cursor
        value = int(header[cursor:cursor + size])
        cursor += size
        return value

    def segments(sub_width, content_width):
        return [(read_int(sub_width), read_int(content_width)) for _ in range(read_int(3))]

    images = segments(6, 10)
    graphics = segments(4, 6)
    assert read_int(3) == 0
    texts = segments(4, 5)
    data_extensions = segments(4, 9)
    location = header_size + sum(sum(entry) for entry in [*images, *graphics, *texts])
    for sub, size in data_extensions:
        assert 0 < sub <= 20_000
        des_header = range_read(url, location, sub)
        if b"XML_DATA_CONTENT" in des_header:
            assert 0 < size <= 350_000
            metadata_offset = location + sub
            data = range_read(url, metadata_offset, size)
            xml = ET.fromstring(data)
            if xml.tag.endswith("}SICD"):
                break
        location += sub + size
    else:
        raise ValueError(f"Could not locate a SICD XML extension at {url}")

    def axis(key):
        parent = f"Grid/{key}"
        return {
            "ecef_unit_vector": vector(xml, f"{parent}/UVectECF"),
            "sample_spacing_m": numeric(xml, f"{parent}/SS"),
            "impulse_response_width_m": numeric(xml, f"{parent}/ImpRespWid"),
            "support_bandwidth_cycles_per_m": numeric(xml, f"{parent}/ImpRespBW"),
            "window": at(xml, f"{parent}/WgtType/WindowName"),
        }

    return {
        "source_url": url,
        "xml_offset": metadata_offset,
        "xml_bytes": size,
        "xml_sha256": hashlib.sha256(data).hexdigest(),
        "start_timestamp": at(xml,"Timeline/CollectStart"),
        "duration_s": numeric(xml,"Timeline/CollectDuration"),
        "grid_stated_image_plane": at(xml,"Grid/ImagePlane"),
        "grid_type": at(xml,"Grid/Type"),
        "image_formation_algo": at(xml,"ImageFormation/ImageFormAlgo"),
        "reference_range_m": numeric(xml,"SCPCOA/SlantRange"),
        "incidence_degrees": numeric(xml,"SCPCOA/IncidenceAng"),
        "squint_proxy_doppler_cone_angle_degrees": numeric(xml,"SCPCOA/DopplerConeAng"),
        "tx_min_max_hz": [numeric(xml,f"ImageFormation/TxFrequencyProc/{name}") for name in ("MinProc","MaxProc")],
        "scp_ecef_m": vector(xml,"GeoData/SCP/ECF"),
        "scp_lat_lon_h": vector(xml,"GeoData/SCP/LLH",("Lat","Lon","HAE")),
        "grid_row": axis("Row"),
        "grid_col": axis("Col"),
    }


def read_capella_extended(url):
    raw, digest = json_read(url)
    collect = raw["collect"]
    image = collect["image"]
    keys = (
        "algorithm", "pixel_spacing_row", "pixel_spacing_column", "processed_azimuth_bandwidth",
        "processed_range_bandwidth", "azimuth_resolution", "range_resolution", "ground_range_resolution",
        "ground_azimuth_resolution", "azimuth_looks", "range_looks", "range_window", "azimuth_window",
    )
    return {
        "source_url": url,
        "source_sha256": digest,
        "processing_time": raw["processing_time"],
        "start_timestamp": collect["start_timestamp"],
        "stop_timestamp": collect["stop_timestamp"],
        "radar_center_frequency": collect["radar"]["center_frequency"],
        "center_incidence_degrees": image["center_pixel"]["incidence_angle"],
        "image": {key: image[key] for key in keys},
        "geometry": {
            key: image["image_geometry"][key]
            for key in ("row_sample_spacing","col_sample_spacing","row_direction","col_direction","ground_plane_normal")
        },
    }


def read_iceye_stac(url):
    raw, digest = json_read(url)
    properties = raw["properties"]
    selected = (
        "start_datetime", "end_datetime", "sar:center_frequency", "sar:resolution_range",
        "sar:resolution_azimuth", "sar:pixel_spacing_range", "sar:pixel_spacing_azimuth",
        "view:incidence_angle", "iceye:synthetic_aperture_angle", "iceye:pulse_bandwidth",
        "iceye:orbit_mean_altitude", "iceye:looks_azimuth_bandwidth",
    )
    return {"source_url": url, "source_sha256": digest, **{key: properties[key] for key in selected}}


def read_umbra_extended(url):
    raw, digest = json_read(url)
    collect = raw["collects"][0]
    keys = (
        "startAtUTC", "endAtUTC", "radarCenterFrequencyHz", "angleIncidenceDegrees",
        "angleSquintDegrees", "slantRangeMeters"
    )
    return {
        "source_url": url, "source_sha256": digest, "productSku": raw["productSku"],
        "baseIpr": raw["baseIpr"], "targetIpr": raw["targetIpr"],
        **{key: collect[key] for key in keys},
    }


if __name__ == "__main__":
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    result = {
        "cphd": {key: read_cphd(spec) for key, spec in manifest["cphd"].items()},
        "sicd": {key: read_sicd(url) for key, url in manifest["sicd"].items()},
        "capella_extended": {
            key: read_capella_extended(url) for key, url in manifest["capella_extended"].items()
        },
        "iceye_stac": read_iceye_stac(manifest["iceye_stac"]),
        "umbra_extended": read_umbra_extended(manifest["umbra_extended"]),
    }
    print(json.dumps(result, indent=2))
