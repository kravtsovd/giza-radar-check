"""Screen a separate preview for repeated events.
Plan https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688414582
Source https://stevenhalpernmusic.com/wp-content/uploads/2019/07/09-Kings-Coffer-Sample.mp3
Audio stays local. For the reference excerpts see strikes.py.
"""
from pathlib import Path
import json, argparse, subprocess, itertools
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, correlate
import strikes as S

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688414582"
SRC = "https://stevenhalpernmusic.com/wp-content/uploads/2019/07/09-Kings-Coffer-Sample.mp3"
FS = S.FS


def get(path):
    buf = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-ac",
            "2",
            "-ar",
            "48000",
            "-f",
            "f32le",
            "-",
        ]
    )
    a = resample_poly(np.frombuffer(buf, dtype="<f4").reshape(-1, 2).astype(float), 1, 12, axis=0)
    return np.column_stack((a, a.mean(1)))


def events(x):
    d = FS // 10
    p = np.r_[0.0, np.cumsum(np.r_[np.zeros(d), x * x])]
    jump = (p[2 * d :] - 2 * p[d:-d] + p[: -2 * d]) / d
    picks = []
    for t in range(0, len(x) // FS - 2, 5):
        v = jump[t * FS : min((t + 5) * FS, len(x) - int(2.1 * FS) + 1)]
        ix = int(v.argmax())
        peak = float(v[ix])
        picks.append(dict(t=t + ix / FS, rise=peak, level_db=float(S.db(peak))))
    return picks


def extract(x, times):
    z = {}
    for k, low, high in [("low", 20, 500), ("high", 500, 1600)]:
        y = sosfiltfilt(butter(5, [low, high], fs=FS, btype="bandpass", output="sos"), x)
        z[k] = [S.segment(y, t + 0.02) for t in times]
    return z


def pairs(a, b, i, j):
    # a shared lag matters. Optimize the smaller absolute agreement across bands, not each independently. Use only the overlapping part of the first two seconds.
    lags = np.arange(-FS // 10, FS // 10 + 1)

    def score(x, y):
        c = correlate(x, y, mode="full")[len(y) - 1 + lags]
        px = np.r_[0.0, np.cumsum(x * x)]
        py = np.r_[0.0, np.cumsum(y * y)]
        num = px[np.minimum(len(x), len(x) + lags)] - px[np.maximum(0, lags)]
        den = py[np.minimum(len(y), len(y) - lags)] - py[np.maximum(0, -lags)]
        return c / np.sqrt(np.maximum(num * den, 1.0e-40))

    r = np.stack([score(a[k][i], b[k][j]) for k in ["low", "high"]])
    q = abs(r).min(0)
    k = int(q.argmax())
    lag = int(lags[k])
    sample = {}
    for v, t in enumerate(["low", "high"]):
        x = a[t][i]
        y = b[t][j]
        x = x[max(0, lag) : min(len(x), len(x) + lag)]
        y = y[max(0, -lag) : min(len(y), len(y) - lag)]
        np.testing.assert_allclose(
            np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y)), r[v, k], atol=1.0e-6
        )
        sample[t] = dict(
            r=float(r[v, k]),
            best=float(abs(r[v]).max()),
            scale_db=float(S.db(np.sum(x * x) / np.sum(y * y))),
        )
    return dict(i=i, j=j, lag=lag / FS, minimum=float(q[k]), repeat=bool(q[k] > 0.95), bands=sample)


def run(path, reference, book):
    src = json.loads(book.read_bytes())
    assert S.digest(reference) == src["primary"]["local_excerpt_sha256"]
    prev = S.decode(reference)
    earlier = extract(prev[:, 2], [q["s"] for q in src["primary"]["picks"]])
    x = get(path)
    S.TARGETS = sorted(S.TARGETS + [87, 110.8])
    onsets = events(x[:, 2])
    t = [j["t"] for j in onsets]
    a = extract(x[:, 2], t)
    checks = [pairs(a, a, i, j) for i, j in itertools.combinations(range(len(t)), 2)]
    cross = [pairs(a, earlier, i, j) for i, j in itertools.product(range(len(t)), range(3))]
    for j in onsets:
        r = j["t"]
        j["early"] = {
            k: S.spectrum(x[:, c], r + 0.1) for c, k in enumerate(("left", "right", "mix"))
        }
        j["late"] = S.spectrum(x[:, 2], r + 2.1) if r + 4.1 <= len(x) / FS else None
        print(
            r,
            round(j["level_db"], 1),
            [(round(w[0], 2), round(w[1], 1)) for w in j["early"]["mix"]["peaks"][:4]],
        )
    for table in [checks, cross]:
        print(
            "likely repeats",
            sum(k["repeat"] for k in table),
            "of",
            len(table),
            max(table, key=lambda k: k["minimum"]),
        )
    return dict(
        plan=PLAN,
        source=SRC,
        sha256=S.digest(path),
        reference=S.digest(book),
        picks=onsets,
        pairs=checks,
        cross=cross,
        first_five=[
            sum(abs(j["early"]["mix"]["peaks"][0][0] - 110.8) <= r for j in onsets[:5])
            for r in (1, 2.216)
        ],
        scope="Same windows as strikes.py. Pulse search on half-open intervals of 5 s and up to the last possible 2.1 s record. A pick can be noise in a fade. Lag maximizes the smaller absolute cross-correlation across two bands without any rate adjustment.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["preview", "reference", "book", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(a.preview, a.reference, a.book)
    if a.verify:
        assert r == json.loads(a.out.read_bytes())
    else:
        a.out.write_text(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n")
