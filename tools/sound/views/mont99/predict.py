"""A source clock control, not a measurement in Egypt.
https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688036156
Data https://doi.org/10.25928/960y-8w55
This step never unpacks coordinates, station numbers or elevations.
"""
from pathlib import Path
import argparse, json, struct, re
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from one_shot import digest, LINES, hdr

PLAN = "https://github.com/kravtsovd/giza-radar-check/issues/14#issuecomment-7688036156"
KNOWN = [1, 10, 25, 50]
LAG = [11, 53, 119]
OFFSETS = [1.0172020463899507, 10.04341575407772, 24.687132276694232]
SLOPE, BIAS = map(float, np.polyfit(LAG, OFFSETS, 1))
METHODS = ["pilot", "plate", "reverse", "phase_removed"]


def read(path, which):
    data = path.read_bytes()

    def identify(k):
        return int(
            next(
                re.search(k + r":\s*(\d+)", row, re.I)[1]
                for row in hdr(data[:3600])
                if row.lower().startswith(k + ":")
            )
        )

    mark = identify("sweep")
    assert identify("baseplate") == mark + 2
    p = 3600
    traces = {}
    while p < len(data):
        channel = struct.unpack_from(">i", data, p + 12)[0]
        n, dt = struct.unpack_from(">HH", data, p + 114)
        assert dt == 1000 and n == (14000 if which == "raw" else 2000)
        p += 240
        assert channel not in traces
        # SEG-Y code 1 is base-16, not IEEE. Unpack amplitude words only.
        words = np.frombuffer(data, dtype=">u4", count=n, offset=p)
        exponent = ((words >> 24) & 127).astype(np.int32) - 64
        mantissa = (words & 0xFFFFFF).astype(np.float64) / (2**24)
        traces[channel] = np.where(words >= 2**31, -1.0, 1.0) * mantissa * 16.0**exponent
        p += 4 * n
    assert p == len(data)
    return traces, mark


def predict(path, line):
    raw = path / (line + "_raw.sgy")
    corr = path / (line + "_corr.sgy")
    x, first = read(raw, "raw")
    y, key = read(corr, "corr")
    assert first == key
    if line == "SL-2aS":
        assert digest(raw) == "e1262de92c688dd0172e5ca57c2a86ce4055ac662bd8fa3974e7386c8702da10"
        assert digest(corr) == "30e00e3307ae8291d4687dbc4ee80ec2be67f1ffaa50a327e1f5179483eb0db0"
    pilot = x[first]
    n = len(pilot)
    assert n == 14000
    # centering the zero-phase pulse must not change the length-n magnitude spectrum.
    flat = np.roll(irfft(abs(rfft(pilot)), n), 6000)
    np.testing.assert_allclose(
        abs(rfft(flat)), abs(rfft(pilot)), atol=1.0e-10 * abs(rfft(pilot)).max(), rtol=1.0e-10
    )
    bank = np.stack([pilot, x[first + 2], pilot[::-1], flat])
    size = next_fast_len(2 * n - 1)
    ref = rfft(bank, size).conj()
    assert np.all(np.isfinite(bank))
    rows = []
    for k in range(1, first):
        rec = x[k]
        assert np.isfinite(rec).all()
        estimate = irfft(rfft(rec, size) * ref, size)[:, :2000]
        seen = y[k]
        assert np.isfinite(estimate).all() and np.isfinite(seen).all()
        lag = np.argmax(abs(estimate[:, :1001]), axis=1)
        # Keep ties and zero traces. argmax returns the earliest tied lag.
        archiv = int(np.argmax(abs(seen[:1001])))

        def corrcoef(a, b):
            if a.std() == 0 or b.std() == 0:
                return None
            return round(float(np.corrcoef(a, b)[0, 1]), 10)

        row = dict(
            channel=k,
            raw_zero=bool(np.all(rec == 0)),
            archive_zero=bool(np.all(seen == 0)),
            archive_peak=archiv,
            r_2s=corrcoef(estimate[0], seen),
            r_125ms=corrcoef(estimate[0, :126], seen[:126]),
            own_125ms_peak=int(np.argmax(abs(estimate[0, :126]))),
            lag_ms=dict(zip(METHODS, lag.tolist())),
            m={k: round(float(v * SLOPE + BIAS), 8) for k, v in zip(METHODS, lag)},
        )
        rows.append(row)
    return dict(source=raw.name, raw=digest(raw), processed=digest(corr), n=len(rows), rows=rows)


def run(path):
    return dict(
        plan=PLAN,
        data="https://doi.org/10.25928/960y-8w55",
        calibration=dict(
            offset_m=OFFSETS,
            lag_ms=LAG,
            slope_m_ms=SLOPE,
            intercept_m=BIAS,
            known=KNOWN,
            constant=OFFSETS[1],
        ),
        gate="Unweighted largest absolute correlation from zero through 1000 ms inclusive. All channels. No coordinate reads. Compare all 2000 stored samples separately.",
        lines={k: predict(path, k) for k in LINES},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("picks", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    r = run(a.root)
    if a.verify:
        ref = json.loads(a.picks.read_bytes())
        for k, w in r["lines"].items():
            prior = ref["lines"][k]
            assert (
                prior["raw"] == w["raw"]
                and prior["processed"] == w["processed"]
                and prior["n"] == w["n"]
            )
            assert all(
                (x["lag_ms"], x["channel"], x["archive_peak"])
                == (y["lag_ms"], y["channel"], y["archive_peak"])
                for x, y in zip(w["rows"], prior["rows"], strict=True)
            )
    else:
        with a.picks.open("x") as f:
            f.write(json.dumps(r, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n")
    print(digest(a.picks), {k: t["n"] for k, t in r["lines"].items()})
