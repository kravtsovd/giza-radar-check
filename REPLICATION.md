# Repeat the Giza checks

This release separates a match to a published image from a prediction of surveyed depth.
The [research index](https://dkravt.ai/giza-radar-check/#tests) links each question to files and sources.
The [survey record](https://github.com/kravtsovd/giza-radar-check/issues/2) records when the forecast and its checks were fixed.
The [Osiris record](https://github.com/kravtsovd/giza-radar-check/issues/6) follows the map and window tests.
Read [the scene list](data/datasets.json) for access and use terms. No native satellite products are bundled here.

## Check the supplied numbers

Work from a complete clone. Use Python 3.12 and keep assertion checks on.
The path to the clone must avoid folder names containing blind, validation or sealed.
The King's Chamber verifier refuses paths like those to protect unrelated tests.

```sh
python3 -m venv ../giza-python
. ../giza-python/bin/activate
python -m pip install -r requirements.txt
python tools/check_public.py
python tools/check_replay.py
python tools/stone/field_scale.py --check
python tools/plates/room_map.py --check
```

The first check uses only the Python standard library. It checks the science files and 26 prior replay files.
The second repeats the 36 choices, the transfer check and the ranks on six scenes.
It repeats 156 groups of reference checks, 285 groups of direction checks and the Gran Sasso plan calculation.
It uses temporary copies for scripts that write their results. The Gran Sasso input is a set of traced coordinates.
These checks start with saved measurements. They do not establish which physical process produced them.

[Public digests](data/checksums.json) identify the distributed bytes. The [edition map](data/public-edition.json) connects them to the original records.
Contributor stamps were removed from source comments. An import line makes the X50 runner prefer its local measurement module.
The checker reverses changed digest references in the data and compares the original hashes.
Original source comments cannot be recovered. Compare with the dated discussion before trusting a supplied digest.
The [second survey plan](data/validation-code.json) records 33 portable file identities before scoring.

## Recount the first survey

The family adjustment counts tied alternatives together. The two C++ runs split the five blocks in different orders.
Use a C++17 compiler. The first command below chooses a fresh folder for each run.

```sh
OUT=$(mktemp -d)
cp data/evidence/blind/forecast.json "$OUT/"
python tools/blind/joint_counts.py --work "$OUT" --key data/evidence/blind/key.json
cmp "$OUT/counts_input.txt" data/evidence/blind/counts_input.txt
c++ -std=c++17 -O3 -ffp-contract=off tools/blind/exact_union.cpp -o "$OUT/count"
"$OUT/count" < "$OUT/counts_input.txt" > "$OUT/union1.json"
"$OUT/count" swap < "$OUT/counts_input.txt" > "$OUT/union2.json"
cmp "$OUT/union1.json" data/evidence/blind/union1.json
cmp "$OUT/union2.json" data/evidence/blind/union2.json
```

Expect 899,659,953,920 assignments in the union out of 16,855,282,483,200.
That fraction concerns the tested family on this sample. It is not a probability that a structure exists.

## Build the X50 maps from the complex scene

Set ICE to the folder holding both original X50 files listed in [the scene record](tools/osiris/design.json).
Set MAPS to the local path of the [reference archive](https://www.accadradinuovo.com/Lab/giza_sar/pozzo_12dic/pozzo_12dic.zip).
Keep the archive closed. The code verifies its digest and reads named arrays and tables.
Each measurement pass can take hours. Use a fresh output folder and enough space for intermediate arrays.

```sh
OUT=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python tools/osiris/sweep.py --iceye "$ICE" --work "$OUT/coarse" --gaps 2 88.57
python tools/osiris/remeasure.py --iceye "$ICE" --work "$OUT/fine" --gaps 2 88.57
python tools/osiris/precision_map.py --iceye "$ICE" --archive "$MAPS" --coarse "$OUT/coarse" --fine "$OUT/fine" --out "$OUT/both.json"
python tools/osiris/common_window.py --iceye "$ICE" --archive "$MAPS" --coarse "$OUT/coarse" --fine "$OUT/fine" --reference "$OUT/both.json" --out "$OUT/common.json"
python tools/osiris/paired_windows.py --iceye "$ICE" --coarse "$OUT/coarse" --fine "$OUT/fine" --reference "$OUT/common.json" --out "$OUT/paired.json"
```

Compare the six support masks with [the map scores](data/evidence/osiris/both_real.json).
Compare run counts with [common windows](data/evidence/osiris/common_real.json) and [paired windows](data/evidence/osiris/paired_real.json).
The labels use the reconstruction scale. No survey datum is fixed by those masks.
The fine 88.57 Hz run is an extension. Only the other three banks have comparison maps in that archive.

## Limits and other tools

- [The six-scene guide](tools/replay/README.md) gives the native product route. It uses the saved September track for a comparison.
  Use the main replay command above. A standalone Umbra score requires a separate training record in the working copy.
- The public package does not include raw video, downloaded papers or the full intermediate radar arrays.
  [Screening records](data/media/screening.json) give the coverage. A sample covers only part of a talk.
  [Reviewed passages](data/media/listening.json) link to the original speech.
  [Separate track checks](data/media/track-audit.json) document three sparse tracks.
  Their local word totals are excluded from the counts in the library.
  [Public dates](data/media/dates.json) distinguish an event, an upload and a journal notice.
- Image, survey and geometry scripts may use Pillow, PyMuPDF, opencv-python-headless, PyAV, matplotlib, requests, pyproj and rasterio.
  Some use ffmpeg, Poppler, curl and a C++17 compiler. A SICD or CPHD path also needs its indicated reader.
  Clock kernels use the compiler's default floating-point contraction. Check tolerances before expecting identical bytes.
- Run builders only on a separate copy. Several rewrite the registers. The library and dataset builders accept --check.
  The older audit script reads live pages. Its answer can change as those pages change.
- The code list grants no new rights to third-party sources. The [credits](assets/CREDITS.md) cover the supplied public media.



