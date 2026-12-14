#!/usr/bin/env python3
"""Reproduce two Bologna frames and the BitChute caption-gap audio.

Run with Python 3.10+ and FFmpeg on PATH. Supply a local copy of the official
Italian YouTube recording (wH792ihvbhk), at 1280x720 as used in the audit:

    python3 extract_sources.py --italian-mp4 path/to/italian.mp4

All public BitChute media requests are bounded byte ranges. The HTTP 206
response is checked before reading its body. The offsets below are specific
to the published BitChute MP4. The original JPEGs used FFmpeg 9.0.2.
"""

import argparse
import bisect
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import urllib.request
import wave


BITCHUTE = "https://seed132.bitchute.com/FOKjzODQGbyN/zZ18jdXxOJqX.mp4"
ITALIAN = "https://www.youtube.com/watch?v=wH792ihvbhk"
MP4_LENGTH = 554_223_968
INDEX_END = 10_010_143
ENGLISH_FRAME_SHA256 = "934c95d1ea2f3860d2127798357306a7403273a13bbc5fa8445e36f7ccb196fd"
ITALIAN_FRAME_SHA256 = "ccfbd0d8f394d2f0b05a06d207c1c57cafce4d3e2bab8c8bd76e596b43f942a8"


def get_range(first, last):
    size = last - first + 1
    if not 0 < size <= INDEX_END + 1:
        raise ValueError(f"Unexpected HTTP range length {size}")
    request = urllib.request.Request(BITCHUTE, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=20) as reply:
        if reply.status != 206 or reply.headers.get("Content-Range") != f"bytes {first}-{last}/{MP4_LENGTH}":
            raise ValueError("The public source file or its byte-range response changed")
        content = reply.read(size + 1)
    if len(content) != size:
        raise ValueError(f"Expected {size} bytes, received {len(content)}")
    return content


def ffmpeg(arguments, content=None):
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", *arguments],
                   input=content, check=True)


def verify_sha256(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name} SHA-256 was {digest}, expected {expected}")
    print(f"{digest}  {path.name}")


def extract_english_frame(index, integers, destination):
    # Video stss, ctts, stsc, stsz and stco tables from the public MP4.
    assert index[682:686] == b"stss" and index[11426:11430] == b"ctts"
    assert index[2357706:2357710] == b"stsz" and index[3555794:3555798] == b"stco"
    assert integers(2357674, 7) == (2, 1, 2, 1, 2, 1, 1)
    keys = integers(694, integers(690, 1)[0])
    timescale, decode_step, edit_offset = (integers(p, 1)[0] for p in (312, 674, 276))
    target_ticks = 10440 * timescale
    composition = iter(struct.iter_unpack(">II", index[11438:2357662]))
    frame_number = 1
    key_index = 0
    best = (math.inf, None, None)
    for count, adjustment in composition:
        while key_index < len(keys) and keys[key_index] < frame_number + count:
            sample = keys[key_index]
            corrected_ticks = (sample - 1) * decode_step + adjustment - edit_offset
            delta = abs(target_ticks - corrected_ticks)
            if delta < best[0]:
                best = delta, sample, corrected_ticks
            key_index += 1
        if key_index == len(keys):
            break
        frame_number += count
    _, sample, corrected_ticks = best
    assert corrected_ticks / timescale == 10437.76 and sample > 2
    # Video chunk 1 holds two samples. Each later chunk holds one sample.
    size = integers(2357722 + (sample - 1) * 4, 1)[0]
    start = integers(3555806 + (sample - 2) * 4, 1)[0]
    h264_sample = get_range(start, start + size - 1)

    # Convert the AVC MP4 packet to Annex B and prepend the public SPS and PPS.
    config = index.index(b"avcC") + 4
    assert index[config + 4] & 3 == 3 and index[config + 5] & 31 == 1
    sps_length = int.from_bytes(index[config + 6:config + 8], "big")
    pps_offset = config + 8 + sps_length
    assert index[pps_offset] == 1
    pps_length = int.from_bytes(index[pps_offset + 1:pps_offset + 3], "big")
    marker = b"\x00\x00\x00\x01"
    frame = bytearray(marker + index[config + 8:pps_offset])
    frame.extend(marker + index[pps_offset + 3:pps_offset + 3 + pps_length])
    offset = 0
    while offset < len(h264_sample):
        nal_length = int.from_bytes(h264_sample[offset:offset + 4], "big")
        nal_start = offset + 4
        offset = nal_start + nal_length
        assert nal_length > 0 and offset <= len(h264_sample)
        frame.extend(marker + h264_sample[nal_start:offset])
    ffmpeg(["-f", "h264", "-i", "pipe:0", "-threads", "1", "-frames:v", "1", "-q:v", "3", "-y", str(destination)], frame)
    verify_sha256(destination, ENGLISH_FRAME_SHA256)


def extract_caption_gap(index, integers, destination):
    # Audio stsc maps chunks to samples. stsz and stco locate their AAC bytes.
    assert index[4754313:4754317] == b"stsc" and index[6747997:6748001] == b"stsz"
    assert index[8811889:8811893] == b"stco"
    decoder_config = index.index(b"esds") + 39
    assert index[decoder_config:decoder_config + 2] == b"\x12\x10"
    rate, sample_duration, media_start = (integers(p, 1)[0] for p in (4754034, 4754305, 4753998))
    assert (rate, sample_duration, media_start) == (44100, 1024, 1024)
    entries = integers(4754321, 1)[0]
    chunk_count = integers(8811897, 1)[0]
    chunk_offsets = integers(8811901, chunk_count)
    sizes = integers(6748013, integers(6748009, 1)[0])
    changes = list(struct.iter_unpack(">III", index[4754325:4754325 + 12 * entries]))

    # Read one contiguous range. Keep one AAC packet of decode preroll.
    start_time, end_time = 9778, 9903
    first = (start_time * rate + media_start) // sample_duration - 1
    last = math.ceil((end_time * rate + media_start) / sample_duration) - 1
    starts = []
    sample = 0
    for i, (first_chunk, count, _) in enumerate(changes):
        next_chunk = changes[i + 1][0] if i + 1 < entries else chunk_count + 1
        for _ in range(first_chunk, next_chunk):
            starts.append(sample)
            sample += count
    assert sample == len(sizes)

    def packet_offset(n):
        chunk = bisect.bisect_right(starts, n) - 1
        return chunk_offsets[chunk] + sum(sizes[starts[chunk]:n])

    byte_start = packet_offset(first)
    byte_end = packet_offset(last) + sizes[last] - 1
    clip = get_range(byte_start, byte_end)
    framed = bytearray()
    for sample in range(first, last + 1):
        size = sizes[sample]
        length = size + 7
        # ADTS for AAC-LC, 44.1 kHz stereo, as declared in esds.
        framed.extend(bytes((0xff, 0xf1, 0x50, 0x80 | (length >> 11),
                             (length >> 3) & 255, ((length & 7) << 5) | 0x1f, 0xfc)))
        start = packet_offset(sample) - byte_start
        framed.extend(clip[start:start + size])

    trim = start_time - (first * sample_duration - media_start) / rate
    ffmpeg(["-f", "aac", "-i", "pipe:0", "-ss", f"{trim:.9f}", "-t", str(end_time - start_time),
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-y", str(destination)], framed)
    with wave.open(str(destination), "rb") as output:
        assert (output.getframerate(), output.getnchannels(), output.getsampwidth()) == (16000, 1, 2)
        assert output.getnframes() == (end_time - start_time) * 16000
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    print(f"{digest}  {destination.name} ({start_time}–{end_time} s, HTTP bytes {byte_start}–{byte_end})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--italian-mp4", required=True, type=Path, help=f"Local 1280x720 copy of {ITALIAN}")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    italian_frame = args.output_dir / ".it10544.jpg"
    ffmpeg(["-ss", "10544", "-i", str(args.italian_mp4), "-frames:v", "1",
            "-threads", "1", "-q:v", "2", "-y", str(italian_frame)])
    verify_sha256(italian_frame, ITALIAN_FRAME_SHA256)

    index = get_range(0, INDEX_END)

    def integers(offset, count):
        return struct.unpack_from(f">{count}I", index, offset)

    extract_english_frame(index, integers, args.output_dir / ".bit_10440.jpg")
    extract_caption_gap(index, integers, args.output_dir / "gap.wav")


if __name__ == "__main__":
    main()
