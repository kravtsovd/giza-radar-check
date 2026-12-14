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

## Check the second survey

Read the [fixed rule](tools/validation/protocol.json), the [two public commitments](data/signed/validation/seals.json)
and the [source review](data/survey_field.json). The text of the two forecast files is preserved.
The release also includes six sets of calculated profiles, one for each date and registration setting.
The following checks read those arrays. They require no satellite product or network connection.

```sh
python tools/check_survey.py
python tools/check_geography.py
python tools/check_survey_bounds.py
python tools/check_calibration.py
python tools/check_field.py
python tools/check_retakes.py
```

The first check reconstructs 6,240 entries before it reads the answers. It verifies the two sets of 80 predictions.
Expect 23 and 22 hits within 3 m. The comparison median scores 45.
The location study uses other surveyed buildings on purpose. It measures geographic structure.
The next two checks let the outcome guide the best possible repair.
They examine either a new scale or a new pairing. A different choice of peaks lies outside these bounds.
The last check repeats nine subsets after opening the labels. The first exclusions leave 20 hits in 76.
The printed depths agree with the 80 entries. Several locations and reference heights remain disputed.
None of these checks independently measures the state of a mouth or the geolocation of a radar pixel.
For code identities and times see the [survey log](https://github.com/kravtsovd/giza-radar-check/issues/2).
The labels are now public. Repeating the calculation on these data cannot constitute a new blind trial.

The [map repeat](https://github.com/kravtsovd/giza-radar-check/issues/2#issuecomment-7664693532) changes three coordinates after the answers were known.
Each grid loses one hit. Those results stay separate from the blind scores.

## Check the displayed scales

```sh
python tools/shaker/sampling_clock.py --check
python tools/plates/anchor_transfer.py --check
python tools/plates/turin_sound.py --check
```

The [instrument timing](tools/shaker/sampling_clock.json) lists the guide, the publications and the video timestamps.
The [reference transfer](tools/plates/anchor_transfer.json) allows two different speeds.
The [air and wall models](tools/plates/turin_sound.json) test the displayed arithmetic under explicit assumptions.
These runs do not measure a new vibration or a depth.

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

## A known shift and a known drive

These [plans and results](https://github.com/kravtsovd/giza-radar-check/issues/6) all use the same X50 image.
An addition is a controlled change to that complex image. It is not a surveyed cavity.
The 402 windows overlap. Each score compares one measurement with its own baseline.
Run the following checks from the clone root. These need no satellite download.

```sh
python tools/check_injection.py
python tools/check_open.py
python tools/check_wide.py
python tools/osiris/rf_support.py --record data/evidence/osiris/wide/support.json
python tools/check_rf.py
python tools/check_rf_sensitivity.py
```

The first three checks cover the old tracker, the three-pixel search and the sixteen-pixel search.
The wider fit found the moving bright point every time. It also found the matching stationary copies.
The next three cover the bandwidth, 1,056 range fits and 67,914 combinations of place and frequency.
Both measured drives beat 32 controls. Four stationary additions passed for motion at 30 dB.
That fails the limit of one. Position 145 wins a relative comparison but misses on one edge against zero.

To repeat the image measurements, keep ICE, MAPS and OUT from the section above.
The drive download uses selected byte ranges from two public Umbra scenes under [CC BY 4.0](https://registry.opendata.aws/umbra-open-data/).
The source and edition hashes in a fresh run can differ. Compare the numerical checks too.

```sh
python tools/osiris/remeasure.py --iceye "$ICE" --work "$OUT/fine" --cases c1 c2 noise --gaps 2 88.57
python tools/osiris/injection.py --iceye "$ICE" --fine "$OUT/fine" --out "$OUT/injection"
python tools/osiris/gain_test.py --iceye "$ICE" --fine "$OUT/fine" --inject "$OUT/injection" --out "$OUT/gain"
python tools/osiris/open_shift.py --iceye "$ICE" --fine "$OUT/fine" --out "$OUT/open"
python tools/osiris/open_span.py --iceye "$ICE" --fine "$OUT/fine" --out "$OUT/wide"
python tools/osiris/rf_support.py --iceye "$ICE" --record "$OUT/wide/support.json"
python tools/shaker/fetch.py --folder "$OUT/drives" --tests 2 3
python tools/osiris/rf_run.py --iceye "$ICE" --shaker "$OUT/drives" --out "$OUT/rf"
python tools/osiris/rf_sensitivity.py --iceye "$ICE" --shaker "$OUT/drives" --source "$OUT/rf" --out "$OUT/more"
cp "$OUT/common.json" "$OUT/fine/common_real.json"
cp "$OUT/paired.json" "$OUT/fine/paired_real.json"
python tools/osiris/rf_shared.py --iceye "$ICE" --coarse "$OUT/coarse" --fine "$OUT/fine" --out "$OUT/more/shared.json"
```

The fit uses a constant amplitude across the retained frequencies. The added signal has a tapered band.
The trial measures the whole classifier with that mismatch. Each held band shares a scene with its training data.
See the [physical test](tools/osiris/rf_plan.json) for alternatives, units and thresholds.

## Check the added controls before interpreting a peak

Run these from the root of this edition. They never fetch radar or video files.

```sh
python tools/check_transfer.py
python tools/check_active.py
python tools/plates/pitch_grid.py --arithmetic
```

The [map comparison](https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7668067548)
checks 56 published maps on the same acquisition. Each row in the [recount](tools/check_transfer.py)
uses the supplied numbers, so it cannot replace a new acquisition.
To repeat the [offset control](https://github.com/kravtsovd/giza-radar-check/issues/6#issuecomment-7668945114),
run the coarse sweeps and fine registrations on the same strip.
The fine folder needs 2 and 88.57 Hz for raw, c1, c2 and noise. Preserve each checksum beside its array.
Use the same realization of phase randomization for the short and long differences.

```sh
python tools/osiris/closure.py --coarse "$SWEEPS" --new-build --exact --out "$WORK/even.json"
python tools/osiris/closure_controls.py --fine "$FINE" --coarse "$SWEEPS" --out "$WORK/addition.json"
```

In the [pulse tests](https://github.com/kravtsovd/giza-radar-check/issues/22),
the image projection and the three geographic paths use the same measured pulses.
The signal added to a projected series tests the estimator after projection.
It cannot identify the unknown instrument response to a moving target.
[The sensitivity sweep](data/evidence/clock/brightness.json) keeps the phase of each observed mean.
Its call strings index the codes in that file. A zero code denotes a positive signed call.
The no-call code is three. Check the number of trials at each strength before comparing rates.

For the [Glasgow check](https://github.com/kravtsovd/giza-radar-check/issues/18),
save the [thesis PDF](https://iris.unitn.it/handle/11572/491650) as `lotti-thesis.pdf` and the
[conference PDF](https://strathprints.strath.ac.uk/92689/1/Lotti-etal-EVACES-2025-Vibration-based-Structural-Health-Monitoring.pdf#page=8) as `evaces-bridge.pdf`.
Keep them in the folder named by SOURCES and supply an empty output folder as WORK.
The programs check the PDF digests before reading the curves.

```sh
python tools/shaker/bridge_plots.py --folder "$WORK" --sources "$SOURCES"
python tools/shaker/bridge_conference.py --folder "$WORK" --sources "$SOURCES"
python tools/shaker/active_return.py --out "$WORK/first.json"
python tools/shaker/active_limits.py --out "$WORK/seven.json"
```

The twelve curve comparisons and the separate test of the satellite file answer different questions.
The plots disclose how the scores were calculated. The public image identifies the same bridge marks.
Our extraction failed to recover the published velocity traces.
The [paired views](https://github.com/kravtsovd/giza-radar-check/issues/20) use other times.
They lack a matching ground sensor trace. Their added points test sensitivity under mixing.

The [thermal bounds](https://github.com/kravtsovd/giza-radar-check/issues/21) use one elastic return.
The heating profile, speed and reflection must be shared by both depths.
The receiver sees a phase change and receives an ideal coherent state.
A different coupling or a passive vibration is outside these bounds.

For the [pitch check](https://github.com/kravtsovd/giza-radar-check/issues/23) use the original frame
named by the Khafre channel entry in [the crop record](tools/plates/display_pair_plan.json).
The PNG digest fixes the decode. NumPy 2.0.2 and SciPy 1.13.1 were used.
Nearest-color ties can slightly change power ratios.
A first-match tie rule gave the same three primary ranks.
The [screen test](tools/plates/pitch_grid.json) compares integer cycles on a related slide.
It cannot substitute for the input profiles behind either table in the preprint.

```sh
python tools/plates/pitch_grid.py "$FRAME" --out "$WORK/pitch.json"
```

Recompute the three main ranks from [951 row means](tools/plates/pitch_rows.json) with the standard library.
The second command accepts a different 1920 by 1080 decode and flags it as a separate input.

```sh
python tools/plates/pitch_rows.py
python tools/plates/pitch_rows.py --frame "$FRAME"
```

For readers with access to the video, the capture used yt-dlp 2026.10.26 and FFmpeg 9.0.2.
Run in a scratch folder. The same segment matched byte for byte on a repeat download.
Video platforms can change their encodings.

```sh
yt-dlp --ignore-config --download-sections '*8848-8851' -f 137 -o segment.mp4 'https://www.youtube.com/watch?v=wH792ihvbhk'
ffmpeg -v error -nostdin -threads 1 -ss 0.8 -i segment.mp4 -frames:v 1 -threads 1 full-8848.png
```

The second encoding used format 399. It gives the same three winning bins.
The oblique target changes rank from 10 to 9. The other two ranks stay fixed.
[Extraction note](https://github.com/kravtsovd/giza-radar-check/issues/23#issuecomment-7669228640).

## Check the new observations

Start with the supplied measurements. This command needs only the standard library.

```sh
python tools/check_extensions.py
```

It recounts the [sound](https://github.com/kravtsovd/giza-radar-check/issues/28),
[Khufu model](https://github.com/kravtsovd/giza-radar-check/issues/29),
[Osiris locations](https://github.com/kravtsovd/giza-radar-check/issues/26) and
[Hawara images](https://github.com/kravtsovd/giza-radar-check/issues/27).
Each section below starts from the repository root. Set WORK to a new absolute folder for each section.

### The audio clock

Download the [WAV](https://www.harmonicsar.com/HarmonicSAR/Sound_1.wav). Set AUDIO to its absolute path.
The script checks the digest before reading the samples. The reconstructed block stays in memory.

```sh
C="$PWD/tools/clock"
mkdir -p "$WORK"
(
  cd "$WORK"
  python "$C/sound.py" "$AUDIO"
  python "$C/sound_grid.py" "$AUDIO"
  python "$C/sound_resize.py" "$AUDIO"
)
```

Compare [one period](data/evidence/clock/sound_audit.json), [grid peaks](data/evidence/clock/sound_grid.json)
and [the rounding checks](data/evidence/clock/resize.json).
This tests one sufficient interpolation model. It cannot tell us when the original values were measured.
The [source history](data/evidence/clock/sound_provenance.json) includes a 2025 archive check.

The radar comparisons are separate. Use the two public complex Capella products, the pulse index
and the completed pull.py runs. Set TRACE to their work tree and UMBRA to the two February CPHD files' folder.
The three variables ROOTDATA, RAW and TRACE match the root, raw and work arguments to pull.py.
Use this edition throughout. The intermediate records include code hashes.

```sh
export PYTHONPATH="$PWD/tools/replay"
python "$C/sound_radar.py" "$TRACE" "$WORK/sound_radar.json"
python "$C/sound_local.py" "$TRACE" "$WORK/sound_radar.json" "$WORK/sound_local.json"
python "$C/sound_curve.py" "$TRACE" "$WORK/sound_local.json" "$WORK/sound_curve.json"
python "$C/sound_footprint.py" --work "$TRACE" --root "$ROOTDATA" --raw "$RAW"
python "$C/sound_spread.py" "$TRACE" "$WORK/sound_spread.json"
python "$C/sound_spread_check.py" "$TRACE" "$WORK/sound_curve.json" "$WORK/sound_spread.json" "$WORK/sound_checked.json"
python "$C/sound_umbra.py" "$TRACE" "$UMBRA" "$WORK/sound_umbra.json"
python "$C/sound_umbra_check.py" "$TRACE" "$UMBRA" "$WORK/sound_umbra.json" "$WORK/sound_umbra_check.json"
```

The [finite-pulse comparison](data/evidence/clock/finite_score.json) uses the two published radar waveforms
as models. The [fixed-delay control](data/evidence/clock/fixed_delays.json) permits changing complex gains.
Retaining [the full band](data/evidence/clock/full_band.json) leaves a small numerical difference in the model.
This last calculation has no measured noise. It gives no practical noise threshold.

### Two forms of the same drawing

Set MOVIE to the absolute path of the [authors' clip](https://www.harmonicsar.com/HarmonicSAR/Pyramid/2022-07-09%2016.05.12%281%29.mov).
Set FIGURES to the folder holding the three native images named in [the still-image procedure](tools/plates/khufu_stills.py).
Use the [original figure files](https://arxiv.org/src/2208.00811v1).
We used FFmpeg 9.0.2, OpenCV 4.12.0 and Pillow 11.3.0 alongside NumPy and SciPy.
Changed image encodings can affect the last digits. Keep those results separate.

```sh
P="$PWD/tools/plates"
mkdir -p "$WORK"
(
  cd "$WORK"
  python "$P/khufu_frames.py" "$MOVIE"
  python "$P/khufu_views.py"
  python "$P/khufu_camera.py" init
  python "$P/khufu_camera.py" fit
  python "$P/khufu_side.py"
  for m in free center aspect
  do
    for s in parts stairs check axis
    do
      python "$P/khufu_$s.py" "$m"
    done
  done
  python "$P/khufu_metric.py"
  python "$P/khufu_stills.py" "$FIGURES"
  python "$P/khufu_read.py"
)
```

The last script scores the **committed** [movie measurements](tools/plates/khufu_metric.json).
Compare the fresh file from your scratch folder to that input first. Shapes and dimensions in the
[mapping](tools/plates/khufu_read.json) have shared edges. They are dependent observations.
An assumed 230.4 m side sets the scale for both views. Agreement would check the drawing only.

### Hawara inputs and spatial controls

Use a new folder. The [fixed lists](data/evidence/plates/catalogue) contain public catalogue entries,
their query limits and stable asset paths. Terrain-corrected Sentinel-1 frames and optical Sentinel-2
come from the [Planetary Computer](https://planetarycomputer.microsoft.com/). Original ground-range scenes
come from [the open Sentinel-1 archive](https://registry.opendata.aws/sentinel-1/).
The source imagery remains with the providers. These tests read only small windows.
Our versions were rasterio 1.5.2, pyproj 3.8.0, shapely 2.2.0, PyMuPDF 1.28.0 and OpenCV 4.12.0.
The network reads also use requests.

```sh
P="$PWD/tools/plates"
mkdir -p "$WORK"
cp data/evidence/plates/catalogue/*.json "$WORK/"
(
  cd "$WORK"
  for part in transfer historic optical
  do
    python "$P/hawara_chips.py" "$part"
    python "$P/hawara_chips.py" "$part" --offline
  done
  for b in vv vh
  do
    python "$P/hawara_transfer.py" "$b" --sensitivity
    python "$P/hawara_earlier.py" "$b"
  done
  python "$P/hawara_geos.py" transfer_vv.json transfer_vh.json
  python "$P/hawara_geos.py" historic_vv.json historic_vh.json
  python "$P/hawara_conditional.py"
)
```

For a short read, use `--limit 1` on each chip command before the full run.
The lists select 204 recent radar chips, 543 older ones and 12 optical chips.
Each file is checked using its stored pixel digest. The two optical variants share their visible bands.
[Coverage](data/evidence/plates/transfer_vv.json) is part of the result. An incomplete area cannot cast a vote.

For the printed panels use the [2025 paper](https://journalofscientificexploration.org/index.php/jse/article/download/3579/2493).
Set PAPER to the local PDF and continue in the same work folder.

```sh
(
  cd "$WORK"
  python - "$PAPER" <<'PY'
import fitz, sys
from pathlib import Path
with fitz.open(sys.argv[1]) as pdf:
    for ref,key in [(34,'figure7-34'),(53,'figure8-53'),(58,'figure9-58'),(86,'fig86'),(107,'figure14-107')]:
        Path(key+'.jpeg').write_bytes(pdf.extract_image(ref)['image'])
PY
  python "$P/hawara_swaths.py" vv
  python "$P/hawara_swaths.py" vh
  python "$P/hawara_matches.py" fit
  python "$P/hawara_inputs.py"
  python "$P/hawara_verify_input.py"
)
```

File names use the PDF's internal sequence. Image 107 contains the input labeled Figure 15.
The detector scores [excluded squares](data/evidence/plates/hawara_matches.json). Its second check
[uses native grid points](data/evidence/plates/hawara_qc.json) and a different high-pass filter.
The image audit and the shape comparisons answer different questions. None identifies buried depth.

### Tracking a planted location

For [Test P](tools/osiris/levels_plan.json), put the two named Umbra SICD images in SCENES.
Place the three named JSON inputs from [the pinned runs](https://github.com/Hassanforeman/subsurface-sar-tomo/tree/cecb36cf6840435aa7deb3067bbc16aeccfc4bb7/runs)
in REFERENCE. Use sarpy with the dependencies in the main replay guide.

```sh
mkdir -p "$WORK"
python tools/osiris/levels_trace.py --work "$WORK" --scenes "$SCENES"
python tools/osiris/levels_fit.py --work "$WORK"
python tools/osiris/levels_grid.py --work "$WORK" --reference "$REFERENCE"
python tools/osiris/levels_influence.py --work "$WORK" --reference "$REFERENCE"
```

The [second check](data/evidence/osiris/levels_influence.json) swaps the percentile threshold between two images.
For the 27 distant positions on 8 March the change in threshold explains every new hit.
This is a statement about that test and its specific addition. The nearby windows overlap.

## Recheck the later experiments

Use the same environment for the numerical tables.

```sh
python tools/check_extensions.py
python tools/check_deep.py
```

The [excavation comparison](https://github.com/kravtsovd/giza-radar-check/issues/25)
uses the median from other buildings in the group being evaluated.
The [south field pointer and wall tests](https://github.com/kravtsovd/giza-radar-check/issues/35)
reuse the same 23 surveyed shafts. The extension and parent groups also overlap.
Do not add up the rows or treat settings as independent tries.
The [first answer files](data/evidence/holdout/A/key.json), [central group](data/evidence/holdout/B/key.json)
and [south group](data/evidence/holdout/J/sealed/key.json) contain excavation depths.
The hashes labeled key refer to those numeric answers.
Two original hashes include local roster references.
The [edition check](tools/check_public.py) separately checks the answer arrays and both hashes.
The source-work prefix denotes archived input names. Some third-party sources are not distributed.

The [turbine check](https://github.com/kravtsovd/giza-radar-check/issues/30)
recounts 48 image points and the early and later sampling checks on nine files.
Read the [first results](data/evidence/shaker/rotor_result.json)
only alongside the [corrected results](data/evidence/shaker/adjusted/rotor_result.json).
The [clock test](data/evidence/shaker/rotor_epoch.json) compares the orbit to transmit and receive positions.
The [ten time pairs](tools/shaker/pair_times.json) give catalogue intervals.
To read those twenty public records again, run `python tools/shaker/pair_times.py`.
The check includes the full normalized metadata digest. An upstream catalogue edit may change that digest.

The [muon comparison](https://github.com/kravtsovd/giza-radar-check/issues/37)
starts with [transcribed counts](data/evidence/khafre/muons/directions.csv).
It checks the second angular region and the example using denser stone.
The added density pattern was chosen after examining the counts.
A fit that uses it does not establish either that pattern or a cavity.
The [image checks](https://github.com/kravtsovd/giza-radar-check/issues/8)
use the saved fields and exact color tie rules.
The [Khufu measurements](https://github.com/kravtsovd/giza-radar-check/issues/29)
trace repeated figures and the heights inside the same model.

### Repeat the independent timing controls

The [source and order of readings](https://github.com/kravtsovd/giza-radar-check/issues/40)
separate first tests from follow-ups. These are seismic measurements, independent of the Giza observations.
Download the intact [GFZ record](https://doi.org/10.5880/GFZ.4.2.2020.010)
by Krauss, Giese, Buske and Simon (2020). Set ARCHIVE to the path of its ZOVSP data ZIP.
Each program expects the preceding files in the same working directory.

```sh
WORK=$(mktemp -d)
P="$PWD/tools/plates"
python "$P/cosc1.py" "$ARCHIVE" "$WORK"
python "$P/cosc1.py" "$ARCHIVE" "$WORK" --check
python "$P/cosc1_target.py" "$ARCHIVE" "$WORK"
python "$P/cosc1_slopes.py" "$ARCHIVE" "$WORK"
for x in first check target slopes
do
    cmp "$P/cosc1_$x.json" "$WORK/cosc1_$x.json"
done
```

The reference platform used Python 3.12 with one numerical worker.
The follow-up drivers pin the input files to their registered digests.
Small floating-point differences on other platforms can stop an exact comparison.
Compare the full time curves before interpreting a difference in an isolated sample.

The [ZU network](https://doi.org/10.15778/RESIF.ZU2015) supplies the passive records.
The reader needs pymseed 1.1.0. This optional route retrieves several GB from the public archive.
All times are UTC. Use one request at a time. Do not fill a gap with zeros.

```sh
python -m pip install pymseed==1.1.0
WORK=$(mktemp -d)
P="$PWD/tools/plates"
mkdir -p "$WORK/cache"
python "$P/fp_download.py" "$WORK/data" 0 60 FP01
for station in FP01 FP02 FP03 FP04
do
    python "$P/fp_download.py" "$WORK/$station" 60 90 "$station"
done
python "$P/fp01.py" --data "$WORK/data" --cache "$WORK/cache" --out "$WORK/fp01.json"
for x in fp_transfer fp_lengths
do
    python "$P/$x.py" --data "$WORK" --cache "$WORK/cache" --out "$WORK/$x.json"
done
```

Compare file hashes, available hours and integer counts first.
Check floating-point scores to an absolute tolerance of 1e-12 for the same inputs.
The 4 to 8 Hz follow-up was selected after seeing the first FP01 interval.
Other stations and longer stacks test the limits of that choice.
See the [reference survey](tools/plates/views/refebro196/source_ledger.md) for uncertain depth conversions.


## Limits and other tools

- [The six-scene guide](tools/replay/README.md) gives the native product route. It uses the saved September track for a comparison.
  Use the main replay command above. A standalone Umbra score requires a separate training record in the working copy.
- The public package does not include raw video, downloaded papers or the full intermediate radar arrays.
  [Screening records](data/media/screening.json) give the coverage. A sample covers only part of a talk.
  [Reviewed passages](data/media/listening.json) link to the original speech.
  [Separate track checks](data/media/track-audit.json) document four sparse tracks.
  Their local word totals are excluded from the counts in the library.
  [Public dates](data/media/dates.json) distinguish an event, an upload and a journal notice.
- Image, survey and geometry scripts may use Pillow, PyMuPDF, opencv-python-headless, PyAV, matplotlib, requests, pyproj and rasterio.
  Some use ffmpeg, Poppler, curl and a C++17 compiler. A SICD or CPHD path also needs its indicated reader.
  Clock kernels use the compiler's default floating-point contraction. Check tolerances before expecting identical bytes.
- Run builders only on a separate copy. Several rewrite the registers. The library and dataset builders accept --check.
  The older audit script reads live pages. Its answer can change as those pages change.
- The code list grants no new rights to third-party sources. The [credits](assets/CREDITS.md) cover the supplied public media.
