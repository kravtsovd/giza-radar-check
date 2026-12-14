"""Extract one complete shot per open Schäftlarn shear-wave profile.
Source https://doi.org/10.25928/960y-8w55
Do not read coordinates during extraction, sizing, or trace selection.
"""
from pathlib import Path
import zipfile, re, struct, json, hashlib, argparse
from range_zip import RangeReader

URL = "https://download.bgr.de/bgr/geophysik/Schaeftlarn/segy/Schaeftlarn_segy.zip"
LINES = ["SL-2aS", "SL-1S", "SL-2bS", "SL-2S", "SL-3S"]


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def hdr(raw):
    text = raw[:3200].decode("cp500")
    assert struct.unpack_from(">h", raw, 3224)[0] == 1
    assert struct.unpack_from(">h", raw, 3504)[0] == 0
    rows = [text[i : i + 80].rstrip(". \x00") for i in range(0, len(text), 80)]
    # Record only signal channel layout and source timing, never receiver positions.
    return [
        r for r in rows if re.search("channels:|seismic source:|sweep|mass:|baseplate:", r, re.I)
    ]


def save(root, line, suffix):
    name = line + "_" + suffix
    f = root / (name + ".sgy")
    report = root / (name + "_header.json")
    if report.exists():
        r = json.loads(report.read_bytes())
        assert digest(f) == r["sha256"]
        return r
    remote = RangeReader(URL, limit=24_000_000)
    remote.read_block = 1_048_576
    with zipfile.ZipFile(remote) as a, a.open(f.name) as member:
        data = bytearray(member.read(3600))
        rows = hdr(data)
        count = 0
        while True:
            h = member.read(240)
            if not h:
                break
            record, channel = struct.unpack_from(">ii", h, 8)
            if not count:
                first = record
            if record != first:
                break
            data.extend(h)
            ns, dt = struct.unpack_from(">HH", h, 114)
            block = member.read(4 * ns)
            assert len(block) == 4 * ns
            data.extend(block)
            count += 1
            assert count <= 500 and len(data) < 29_000_000
    tmp = f.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(f)
    r = dict(
        url=URL,
        name=f.name,
        bytes=len(data),
        sha256=digest(f),
        header=rows,
        trace_count=count,
        record=first,
        received=remote.transferred,
        trace_samples=ns,
        dt=dt,
    )
    report.write_text(json.dumps(r, indent=2) + "\n")
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--only", choices=LINES, nargs="+", default=LINES)
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    for line in a.only:
        for suffix in ["raw", "corr"]:
            r = save(a.root, line, suffix)
            print(
                line,
                suffix,
                r["trace_count"],
                r["trace_samples"],
                r["dt"],
                r["received"],
                r["header"] if suffix == "raw" else "",
                flush=True,
            )
