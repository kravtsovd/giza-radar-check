"""Measure released audio transients, not the rock or a calibrated impulse response.
Plan https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688332742
Input: permitted local excerpts from the beginning of the two transfers identified below. Do not redistribute audio.
"""
from pathlib import Path
import json, hashlib, argparse, subprocess
import numpy as np
from scipy.signal import find_peaks, correlate, butter, sosfiltfilt, resample_poly

RULE = "https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688332742"
A = "-inAO3pzUIc"
B = "X75Ro3s1bSE"
FS = 4000
TARGETS = [30, 33, 60.5, 109.5, 117, 121, 125, 219, 438]
LENGTH = 2
NFFT = 80000


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def decode(path):
    src = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-t",
            "48",
            "-af",
            "aresample=48000:async=1:first_pts=0",
            "-ac",
            "2",
            "-f",
            "f32le",
            "-",
        ]
    )
    x = np.frombuffer(src, "<f4").reshape(-1, 2)
    assert len(x) >= 48000 * 37 and np.isfinite(x).all()
    z = resample_poly(x.astype(float), 1, 12, axis=0)
    return np.column_stack([z, z.mean(1)])


def segment(x, t, d=2.0):
    a = int(round(t * FS))
    m = int(round(d * FS))
    assert a >= 0 and a + m <= len(x)
    return x[a : a + m]


def picks(x):
    length = FS // 10
    # take the largest rise in mean square across contiguous 100 ms windows, before examining frequencies.
    k = np.r_[np.zeros(1), np.cumsum(x * x)]
    delta = (k[2 * length :] - 2 * k[length:-length] + k[: -2 * length]) / length
    ts = (np.arange(len(delta)) + length) / FS
    result = []
    for t in [6, 12, 19]:
        j = np.flatnonzero(abs(ts - t) <= 3)
        i = int(j[np.argmax(delta[j])])
        result.append(dict(s=float(ts[i]), rise=float(delta[i])))
    return result


def db(x):
    return 10 * np.log10(np.maximum(x, 1.0e-30))


def spectrum(x, t):
    a = segment(x, t, LENGTH)
    win = np.hanning(len(a))
    z = np.fft.rfft((a - a.mean()) * win, n=NFFT) * 2 / win.sum()
    f = np.fft.rfftfreq(NFFT, 1.0 / FS)
    A = abs(z) ** 2
    p = find_peaks(A, distance=int(0.8 * NFFT / FS))[0]
    p = p[(f[p] >= 20) & (f[p] <= 500)]
    p = p[np.argsort(-A[p])]
    j = int(p[0])
    assert np.isclose(
        abs(
            np.sum((a - a.mean()) * win * np.exp(-2j * np.pi * np.arange(len(a)) * f[j] / FS))
            * 2
            / win.sum()
        )
        ** 2,
        A[j],
        rtol=1.0e-6,
        atol=1.0e-20,
    )

    def info(i):
        return [float(f[i]), float(db(A[i])), float(db(A[i] / A[j]))]

    targets = {}
    for target in TARGETS:
        u = np.flatnonzero(abs(f - target) <= 1.0 + 1e-9)
        i = u[np.argmax(A[u])]
        targets[str(target)] = dict(
            peak=info(i),
            is_local=bool(i in p),
            band_ratio_db=float(db(A[u].sum() / A[abs(f - f[j]) <= 1.0 + 1e-9].sum())),
        )
    return dict(start=t, peaks=[info(q) for q in p[:12]], targets=targets)


def align(x, starts, y, ends):
    results = []
    for tag, low, high in [("low", 20, 500), ("high", 500, 1600), ("all", 20, 1600)]:
        filt = butter(5, [low, high], fs=FS, btype="bandpass", output="sos")
        a = sosfiltfilt(filt, x)
        b = sosfiltfilt(filt, y)
        for i, j in zip(starts, ends):
            window = segment(a, i - 0.15, 2.65)
            search = segment(b, j - 0.65, 3.65)
            p = correlate(search, window, "valid")
            k = np.r_[0.0, np.cumsum(search**2)]
            ss = (k[len(window) :] - k[: -len(window)]) * float(window @ window)
            r = p / np.sqrt(np.maximum(ss, 1.0e-30))
            ix = int(abs(r).argmax())
            lag = ix / FS - 0.5
            c = search[ix : ix + len(window)]
            scale = float(c @ window) / float(window @ window)
            estimated = float(np.linalg.norm(c - scale * window) / np.linalg.norm(c))
            assert np.isclose(r[ix] ** 2 + estimated**2, 1.0, atol=1.0e-6)
            results.append(
                dict(t1=i, t2=j, band=tag, r=float(r[ix]), lag=lag, relative_rms=estimated)
            )
    return results


def measure(path, vid):
    x = decode(path)
    pick = picks(x[:, -1])
    times = [q["s"] for q in pick]
    print(vid, x.shape, times)
    pairs = align(
        x[:, -1], [times[0], times[0], times[1]], x[:, -1], [times[1], times[2], times[2]]
    )
    readings = {}
    for j, k in enumerate(["left", "right", "mix"]):
        ch = x[:, j]
        early = [spectrum(ch, t + 0.1) for t in times]
        late = [spectrum(ch, t + 2.1) for t in times]
        room = spectrum(ch, times[0] - 2.2)
        tone = [spectrum(ch, t) for t in [26.0, 28.0, 30.0, 32.0, 34.0]]
        readings[k] = dict(before=room, early=early, later=late, high=tone)
        print(
            k,
            [[a["peaks"][0][0], round(a["peaks"][0][1], 2)] for a in early],
            [a["peaks"][0][0] for a in late],
            [a["peaks"][0][0] for a in tone],
        )
    return (
        x,
        times,
        dict(
            source="https://www.youtube.com/watch?v=" + vid,
            local_excerpt_sha256=digest(path),
            picks=pick,
            inside=pairs,
            channels=readings,
        ),
    )


def analyze(first, second=None):
    x, t, a = measure(first, A)
    result = dict(
        rule=RULE,
        primary=a,
        meaning="Level in dB relative to digital full scale by sine amplitude. Peaks show Hz, level, and dB relative to the leading peak of each 2 s window. Bands compare power within 1 Hz with the band about the leading peak. is_local excludes a shoulder with no peak. Grid spacing 0.05 Hz, Fourier spacing 0.5 Hz before padding.",
        limits="Edited transfers. Onsets use the largest rise in mean square across adjacent 100 ms windows in [3,9], [9,15], [16,22] seconds. The second transfer uses the same rule and may differ in lead-in. Different transfers need not be independent events. Neither clocks nor microphones are calibrated.",
    )
    if second:
        y, u, b = measure(second, B)
        result.update(second=b, cross=align(x[:, -1], t, y[:, -1], u))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--second", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = analyze(a.first, a.second)
    if a.verify:
        assert r == json.loads(a.out.read_bytes())
    else:
        a.out.write_text(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
