"""Why seeking can shift the intercept in the short-time spectrum.
Source and timing plan from phase.py. Durations are decoded samples, not sensor time.
"""
import json
from pathlib import Path
import argparse, subprocess
from scipy.signal import correlate
import numpy as np
import phase


def samples(path, start, seconds, where):
    # check a compressed stream against the timeline decoded from its beginning.
    a = ["-ss", str(start)]
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-threads", "1"]
    if where == "input":
        cmd += a
    cmd += ["-i", str(path)]
    if where == "output":
        cmd += a
    cmd += [
        "-t",
        str(seconds + (start if where == "start" else 0)),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "f32le",
        "-",
    ]
    out = np.frombuffer(subprocess.check_output(cmd), dtype="<f4")
    return out[-round(seconds * 8000) :].astype(float)


def trial(source):
    assert phase.hashlib.sha256(source.read_bytes()).hexdigest() == phase.SHA
    ref = samples(source, 1243, 30, "start")
    read = phase.segment(source)
    np.testing.assert_allclose(
        ref.reshape(3, -1)[:, 8000:-8000], read[:, 8000:-8000], rtol=0.001, atol=2e-4
    )
    out = {}
    for where, ts in [("output", 1249.5), ("input", 1249.5), ("input", 1249.0), ("input", 1250.0)]:
        y = samples(source, ts, 15, where)
        f = round((ts - 1243) * 8000)
        v = ref[f : f + len(y)]
        lags = []
        for start in (1.0, 4.0, 7.0, 10.0, 12.0):
            i = round(8000 * start)
            x = y[i : i + 8000]
            z = v[i - 800 : i + 8800]
            c = correlate(z, x, mode="valid")
            e = np.cumsum(np.r_[0.0, z * z])
            denom = (np.sum(x * x) * (e[len(x) :] - e[: -len(x)])) ** 0.5
            cor = c / denom
            j = int(np.argmax(cor))
            lags.append([start, j - 800, float(cor[j])])
        out[f"{where}_{ts}"] = lags
    return dict(
        source=phase.SHA,
        ffmpeg=subprocess.check_output(["ffmpeg", "-version"]).decode().split()[2],
        rate=8000,
        fields=["seconds in excerpt", "alignment correction in samples", "normalized correlation"],
        data=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    v = trial(a.source)
    a.out.write_text(json.dumps(v, indent=2) + "\n")
    print(v["ffmpeg"])
    for name, h in v["data"].items():
        print(name, [i[1] for i in h], min(i[2] for i in h))
