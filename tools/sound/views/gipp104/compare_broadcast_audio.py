"""Compare public BR source sound across the long and short edits."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import butter, correlate, sosfiltfilt

RATE = 4000
BAND = (32, 780)
SHORT_URL = ('https://cdn-storage.br.de/81/c3/81c399e9-987b-4a30-9777-ed82ce7e9d8f/'
             '81c399e9-987b-4a30-9777-ed82ce7e9d8f_2.mp4')
LONG_URL = ('https://cdn-storage.br.de/3b/90/3b90e96e-e071-4f05-9e66-4f8af02b371d/'
            '3b90e96e-e071-4f05-9e66-4f8af02b371d_1.mp4')


def mono(path, start=None, duration=None):
    flags = ['-ss', str(start), '-t', str(duration)] if start is not None else []
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', *flags,
                                    '-i', str(path), '-vn', '-ac', '1', '-ar', str(RATE),
                                    '-f', 's16le', '-'])
    signal = np.frombuffer(data, dtype='<i2').astype(float)
    return sosfiltfilt(butter(3, BAND, btype='bandpass', fs=RATE, output='sos'), signal)


def locate_peaks(short, long, long_start):
    energy = np.r_[0, np.cumsum(short * short)]
    rows = []
    for sec in range(1257, 1261):
        left = (sec - long_start) * RATE
        template = long[left:left + RATE]
        variance = energy[RATE:] - energy[:-RATE]
        coefficients = correlate(short, template, mode='valid')
        coefficients /= np.sqrt(np.sum(template * template) * np.maximum(variance, 1))
        index = int(np.argmax(np.abs(coefficients)))
        rows.append({'long_segment_start_sec': sec, 'short_peak_start_sec': index / RATE,
                     'long_minus_short_offset_sec': sec - index / RATE,
                     'normalized_cross_correlation': float(coefficients[index])})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('short', type=Path)
    p.add_argument('long', type=Path)
    args = p.parse_args()
    start = 1248
    evidence = {'short_source': SHORT_URL, 'long_source': LONG_URL, 'rate_hz': RATE,
                'bandpass_hz': BAND, 'template_duration_sec': 1,
                'search_scope': 'Entire short edit, absolute correlation peak',
                'short_sha256': hashlib.sha256(args.short.read_bytes()).hexdigest(),
                'matches': locate_peaks(mono(args.short), mono(args.long, start, 18), start)}
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
