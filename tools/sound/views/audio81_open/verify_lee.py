"""Read four bounded byte ranges of the official AMORC audio and report audio content.

Needs ffmpeg, NumPy and SciPy. Does not save the source audio.
The observed digital spectral lines are not room transfer-function estimates.
"""
import hashlib
import json
import subprocess
import urllib.request

import numpy as np
from scipy.signal import find_peaks, welch

URL = ("https://1b42c19cdededc568f7a-da3de02c40b8b01b9925237888827896.ssl.cf5.rackcdn.com/"
       "2008_04_01_vowel_sounds.mp3")
OFFSETS = (0, 2_400_000, 7_400_000, 12_800_000)
RANGE_SIZE = 360_000
RESAMPLE_HZ = 4_000


def slice_source(offset):
    request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-{offset+RANGE_SIZE-1}"})
    with urllib.request.urlopen(request, timeout=10) as response:
        expected_content_range = f"bytes {offset}-{offset+RANGE_SIZE-1}/16224384"
        if response.status != 206 or response.headers.get("Content-Range") != expected_content_range:
            raise ValueError("The endpoint did not return the expected public bytes")
        data = response.read(RANGE_SIZE + 1)
    if len(data) != RANGE_SIZE:
        raise ValueError("Unexpected response length")
    return data


def describe(data, offset):
    process = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "1", "-f", "mp3", "-i", "pipe:0", "-ac", "1",
         "-ar", str(RESAMPLE_HZ), "-f", "f32le", "pipe:1"],
        input=data, capture_output=True, check=True
    )
    signal = np.frombuffer(process.stdout, dtype="<f4")
    # Leave a second at cut edges so frames intersected by the byte range do not set peaks.
    signal = signal[RESAMPLE_HZ if offset else 0:-RESAMPLE_HZ]
    f, s = welch(signal, fs=RESAMPLE_HZ, window="hann", nperseg=8000, noverlap=4000, average="median")
    idx = find_peaks(s)[0]
    idx = idx[(f[idx] >= 25) & (f[idx] <= 300)]
    idx = idx[np.argsort(s[idx])[-8:][::-1]]
    relative = 10 * np.log10(s / s[idx[0]])
    strongest_126_130 = (f >= 126) & (f <= 130)
    return {
        "beginning_byte": offset,
        "length_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "approximate_time_s": offset / 16_000,
        "seconds_analyzed": len(signal) / RESAMPLE_HZ,
        "top_median_periodogram_local_maxima": [
            {"frequency_hz": float(f[i]), "relative_db_to_strongest_25_to_300_hz": round(float(relative[i]), 2)}
            for i in idx
        ],
        "strongest_fft_bin_126_to_130_relative_db": round(float(relative[strongest_126_130].max()), 2),
    }


if __name__ == "__main__":
    print(json.dumps([describe(slice_source(offset), offset) for offset in OFFSETS], indent=2))
