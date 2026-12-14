"""Test the time and frequency scale of a 10 second excerpt on public radio.
Plan https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7687900107
Audio source https://cdn-storage.br.de/3b/90/3b90e96e-e071-4f05-9e66-4f8af02b371d/3b90e96e-e071-4f05-9e66-4f8af02b371d_3.mp4
No reader of seismic records is used. These numbers describe the broadcast.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess
import numpy as np
from scipy.fft import fft, fftfreq, rfft, rfftfreq

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7687900107"
SHA = "4d22c091c0fd375aac776858fdcce563b8d409109ecd05c6f3ce468f6d471825"
RATE = 8000
FIRST = 1253
LOW = 20
HIGH = 420
OVERSAMPLE = 16


def segment(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-nostdin",
        "-i",
        str(path),
        "-ss",
        str(FIRST - 10),
        "-t",
        "30",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "f32le",
        "-",
    ]
    x = np.frombuffer(subprocess.check_output(cmd), dtype="<f4").astype(float)
    assert x.shape == (30 * RATE,) and np.isfinite(x).all()
    return x.reshape(3, -1)


def quadratic_peak(y, k):
    a, b, c = np.log(np.maximum(y[[k - 1, k, k + 1]], 1e-20))
    return float(np.clip((a - c) / (2 * (a + c - 2 * b)), -0.5, 0.5)) if a + c < 2 * b else 0.0


def strongest(x, part):
    n = RATE // 4
    freqs = rfftfreq(n * OVERSAMPLE, 1 / RATE)
    ii = np.where((freqs >= LOW) & (freqs <= HIGH))[0]
    t = []
    peaks = []
    for k in range(part * 16 + 2, part * 16 + 18):
        y = abs(rfft(np.hanning(n) * x[k * n : (k + 1) * n], n * OVERSAMPLE))
        h = ii[y[ii].argmax()]
        peaks.append(float(freqs[h] + quadratic_peak(y, h) * freqs[1]))
        t.append((k + 0.5) / 4)
    expected = 30 + 21 * np.array(t)
    gap = np.abs(np.array(peaks)[None, :] - np.arange(1, 16)[:, None] * expected)
    slope, inter = np.polyfit(t, peaks, 1)
    return dict(
        rows=[
            (s, p, int(np.argmin(g)) + 1 if g.min() <= 3 else 0) for s, p, g in zip(t, peaks, gap.T)
        ],
        primary=int((gap[0] <= 3).sum()),
        higher=int((gap[1:] <= 3).any(0).sum()),
        n=len(t),
        slope_hz_s=float(slope),
        intercept_at_1253=float(inter),
    )


# preserve the global phase origin across both halves. Do not fit frequency, onset or delay to the second half.
def phase(x, order, reverse):
    time = 0.5 + np.arange(8 * RATE) / RATE
    y = x[RATE // 2 : RATE // 2 + 8 * RATE]
    rate = -21 if reverse else 21
    first = 240 if reverse else 30
    shifted = y * np.exp(-2j * np.pi * order * (first * time + 0.5 * rate * time**2))
    t0, t1 = np.split(time, 2)
    left, right = np.split(shifted, 2)
    N = len(left) * OVERSAMPLE
    spectrum = abs(fft(left, N))
    freq = fftfreq(N, 1 / RATE)
    sel = np.flatnonzero(abs(freq) <= 5)
    i = sel[np.argmax(spectrum[sel])]
    offset = float(
        np.clip(
            freq[i] + quadratic_peak(np.r_[spectrum[-1], spectrum, spectrum[0]], i + 1) * freq[1],
            -5,
            5,
        )
    )

    def coh(u, t):
        return (
            np.sqrt(2.0 / len(t))
            * np.sum(u * np.exp(-2j * np.pi * offset * t))
            / np.sqrt(np.sum(abs(u) ** 2))
        )

    first = coh(left, t0)
    second = coh(right, t1)
    return dict(
        order=order,
        reversed=bool(reverse),
        offset_hz=offset,
        offset_over_order=offset / order,
        train_power=float(abs(first) ** 2),
        hold_power=float(abs(second) ** 2),
        phase_difference_rad=float(np.angle(second * first.conjugate())),
        held_in_phase=float((second * first.conjugate()).real / abs(first)),
    )


def analyze(path):
    out = {}
    for k, x in zip(["before", "on_air", "after"], segment(path)):
        halves = [strongest(x, i) for i in range(2)]
        phase_table = [phase(x, n, b) for b in [False, True] for n in range(1, 7)]
        out[k] = dict(halves=halves, phase=phase_table)
        print(
            k,
            [(h["primary"], h["higher"], round(h["slope_hz_s"], 3)) for h in halves],
            [round(y["hold_power"], 6) for y in phase_table],
        )
    return dict(
        plan=PLAN,
        audio=SHA,
        sample_rate_hz=RATE,
        origin_s=FIRST,
        intervals=[[0.5, 4.5], [4.5, 8.5]],
        windows="Quarter second Hann for peak anywhere from 20 to 420 Hz. Rows give center time relative to clip, frequency in Hz and nearest harmonic if within 3 Hz. Unrestricted line fit to strongest peaks.",
        meaning="Search constant offsets in -5 to 5 Hz on first four seconds of each order. Keep the offset fixed for the next four. Mirrored phase starts at 240 Hz. Adjacent audio gets independent training. Held power is twice squared magnitude of a complex projection divided by sample count and energy. The in-phase amplitude also fixes phase to the first half. Neither calibration nor a measured seismic travel time.",
        sections=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    q = analyze(a.source)
    if a.verify:
        old = json.loads(a.out.read_bytes())
        for label, item in old["sections"].items():
            for i, v in enumerate(item["phase"]):
                for k in ["offset_hz", "train_power", "hold_power", "phase_difference_rad"]:
                    assert abs(v[k] - q["sections"][label]["phase"][i][k]) < 1e-5
            for i, h in enumerate(item["halves"]):
                np.testing.assert_allclose(
                    h["rows"], q["sections"][label]["halves"][i]["rows"], atol=2e-3
                )
        print("verified")
    else:
        a.out.write_text(json.dumps(q, allow_nan=False, indent=2) + "\n")
