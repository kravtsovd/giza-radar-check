# Khufu King's Chamber +43 m | numerical audit

The plan-location ranks reproduce on all three SLCs: 31, 32 and 31 of 32.
At the corrected +43 m center, the ranks fall to 20, 20 and 6. Phase
prediction on disjoint raw bands succeeds only on June at pavement.
The original transfer demonstrates a location score under one recipe.
The tests do not establish a direct +43 m return at King's Chamber center.

## 1. Locked replay and reference dependence

The original King plan-location result reproduces on the three archived
track sets. The two transfer dates pass King's component of the original
gate. The primary rule also covered two other rooms, which this audit did
not rescore. The table uses the original 48 m reference ring and the locked
adjacent-pair, along-track, 0.48 m, whitened recipe.

| Scene | Focus / RMS / SLC power ranks (of 32) | Focus at King | Highest neighbor | King gate |
| --- | ---: | ---: | ---: | --- |
| Capella 2024-09-16 (training) | 31 / 21 / 29 | 0.016806 | 0.026347 | Pass |
| Capella 2024-10-04 (primary transfer) | 32 / 24 / 15 | 0.020453 | 0.020209 | Pass |
| ICEYE 2025-06-02 (secondary transfer) | 31 / 18 / 5 | 0.018288 | 0.020795 | Pass |

The October score leads its strongest neighbor by 1.21%. The table below
reports focus ranks for every fixed covariance and reference variant on
these same tracks. These rows are sensitivity diagnostics.

| Variant | Sep | Oct | Jun |
| --- | ---: | ---: | ---: |
| Original 25% shrinkage | 31 | 32 | 31 |
| Equal weighting (100% shrinkage) | 21 | 19 | 31 |
| 50% shrinkage | 31 | 30 | 31 |
| 75% shrinkage | 31 | 29 | 31 |
| 16 evenly spaced 48 m references, even indices | 31 | 27 | 30 |
| 16 evenly spaced 48 m references, odd indices | 21 | 25 | 29 |
| Omit the median, keep the original covariance | 31 | 30 | 32 |

The raw covariance has at most 32 dimensions in a 192-dimensional space.
Its effective rank, squared trace divided by trace of its square, is 4.95,
6.30 and 10.70. The nearest reference is 36.71 m from King's center. The
closest translated point is 5.58 m from a reference. These differences
support checking ring dependence. They do not show which mechanism gives the
October rank. [Track summary](king_npz.json)

## 2. Phase prediction on original tracks

The added complex rotating term must improve held-out prediction in both
directions and agree in fitted phase within 45°. The nuisance model is a
complex affine trend. Both fits use only training target observations. The
reference median uses contemporaneous reference observations in both folds.

The 96/96 split shares half the full dwell in its nominal support. That is
two-thirds of each fold's support. Its mean cross-fold midpoint Hamming
cosine is 0.313. The gapped first/last 48 split still shares 0.25 of the
dwell, or 40% of each fold's support. The midpoint cosine drops to 0.042.
The signed pair-difference RMS cosines are 0.264 and 0.193.

| Fold | Scene | Geometry gain early→late / late→early | Phase error | Neighbors meeting diagnostic |
| --- | --- | ---: | ---: | ---: |
| 96/96 | Sep | +0.35% / +7.68% | +30.6° | 0/32 |
| 96/96 | Oct | +1.11% / -0.12% | +70.4° | 5/32 |
| 96/96 | Jun | +6.39% / +2.76% | +3.7° | 1/32 |
| Gapped 48/48 | Sep | -56.70% / -1.37% | +41.0° | 3/32 |
| Gapped 48/48 | Oct | +3.17% / -4.06% | -72.8° | 0/32 |
| Gapped 48/48 | Jun | -26.92% / +17.41% | +50.4° | 0/32 |

The tighter split leaves no King pass. An exact injected affine-plus-tone
track recovered the input 0.141421 mm tone amplitude and phase in both
folds on each date. That checks the numerical fit after tracking. It does
not calibrate antenna response, propagation, or sensitivity to such motion
in the TIFFs. [All fits, errors and model injection](king_npz.json)

## 3. Native SLC remeasurement and direct projection

The exact FFT crop reproduces the original measured King and reference
displacements with zero maximum difference on every scene. Every focus,
RMS and power value across each set of 33 sites also matches the original
result (relative tolerance 1e-10, absolute tolerance 1e-13). An expanded
crop lets the same code evaluate both projection heights, three mirrors
and two reference rings. The pavement result still passes with the 48 m
ring in this wider crop.

| Scene | RPC +43 shift (row, col px) | Pavement-equivalent shift (E, N m) | Shift length | Incidence | Orbit range change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sep | +1.78, -101.62 | -30.11, +30.93 | 43.17 m | 44.89° | -30.46 m |
| Oct | +0.13, -134.48 | -42.20, -33.43 | 53.83 m | 38.62° | -33.60 m |
| Jun | -358.70, -0.67 | +59.38, -10.70 | 60.34 m | 35.47° | -35.02 m |

Range is column on Capella and row on ICEYE. The sign is toward nearer
range on each product. The native range shifts agree with independent
orbit range differences within 0.002 m. The exact pavement-equivalent
RPC shifts agree with the local +43 cot(incidence) estimate toward the
sensor within 0.17 m. The inverse RPC closed within 2e-9 pixel. These
numbers check internal geometry, rather than absolute survey accuracy.
[ICEYE range and geolocation model](https://sar.iceye.com/6.0.5/foundations/validation/geospatialValidation/#method)

| Projection and references | Sep focus / RMS / power | Oct focus / RMS / power | Jun focus / RMS / power |
| --- | ---: | ---: | ---: |
| Pavement, 48 m | **31** / 19 / 29 | **32** / 23 / 15 | **31** / 15 / 5 |
| Pavement, 64 m | 20 / 17 / 29 | **31** / 22 / 15 | 28 / 15 / 5 |
| +43 m, 48 m on same plane | 20 / 23 / 3 | 20 / 22 / 24 | 6 / 31 / 30 |
| +43 m, 64 m on same plane | 13 / 28 / 3 | 20 / 22 / 24 | 0 / 22 / 30 |
| +43 m, 48 m on pavement | 19 / 17 / 3 | 6 / 20 / 24 | 17 / 24 / 30 |

Bold indicates the original per-site gate passes. All ranks are out of 32.
The first two rows show the plan-location result's reference dependence.
The three corrected-projection rows show that neither transfer localizes
a direct +43 m return using this method. The fixed pavement reference row
also fails, so moving the reference plane does not explain the loss alone.

### Mirror comparisons

These mirror positions preserve distance from the center and the roof
height of an ideal symmetric pyramid. Their fine patches and neighboring
patches are measured from the native complex products.

| Projection, matching ring | Site (E, N about pyramid center) | Sep | Oct | Jun |
| --- | --- | ---: | ---: | ---: |
| Pavement, 48 m | East reflected (-2.51, -11.02) | 2 | 6 | **31** |
| Pavement, 48 m | North reflected (+2.51, +11.02) | 2 | 23 | 18 |
| Pavement, 48 m | Both reflected (-2.51, +11.02) | 2 | 18 | 12 |
| Pavement, 64 m | East reflected | 4 | 2 | **32** |
| Pavement, 64 m | North reflected | 28 | 27 | 3 |
| Pavement, 64 m | Both reflected | 7 | 20 | 0 |
| +43 m, matching 48 m | East reflected | 19 | **32** | **32** |
| +43 m, matching 48 m | North reflected | 8 | 30 | 1 |
| +43 m, matching 48 m | Both reflected | 4 | 25 | 4 |
| +43 m, matching 64 m | East reflected | 0 | **31** | 25 |
| +43 m, matching 64 m | North reflected | 4 | 24 | 12 |
| +43 m, matching 64 m | Both reflected | 4 | 23 | 17 |
| +43 m, pavement 48 m | East reflected | 12 | **32** | 28 |
| +43 m, pavement 48 m | North reflected | 2 | **31** | 19 |
| +43 m, pavement 48 m | Both reflected | 10 | 13 | 24 |

The east reflection is a within-chamber position by the original nominal
survey rectangle. Its E coordinate lies just 0.229 m inside the projected
west wall. This is smaller than the datum and imaging uncertainties. Its
two transfer passes therefore show sensitivity to which part of the room
is sampled and cannot count as false detections at an empty location.
Its +43 m focus scores are 0.03998 and 0.02499 on the transfers with the
matching 48 m ring, versus 0.00713 and 0.00137 at the room center.
The two north-side mirrors are outside the nominal King rectangle.
Neither passes on both transfers. The north reflection does pass on
October with the pavement 48 m ring at +43 m.

King and the east mirror are 5.01 m apart. On ICEYE, their center fine
patches overlap by 2.9% at pavement and 3.9% at +43 m. The Capella center
patches do not overlap. The translated banks share 2-41 of 1,089 possible
pairs of fine footprints, depending on mirror and scene. Image texture,
illumination and unresolved structures can differ. These comparisons
provide a control on localization, without exchangeability or verified
empty sites. Full center and neighbor scores, baseline ranks, geometric
details and overlaps are in the three SLC receipts.
[Sep](king_slc_20240916.json) · [Oct](king_slc_20241004.json) · [Jun](king_slc_20250602.json)

## 4. Phase prediction on disjoint SLC bands and frequency transfer

Quarter-dwell looks use [1/16, 7/16] and [9/16, 15/16] of the original
dwell. There are 48 adjacent pairs in each band. These parts share zero
nominal Fourier bins in the replay's time mapping, with a gap of 1/8 of
the dwell. The same SLC, scene structure and processing still feed both.
Shorter looks change the response to a true movement. ICEYE's Doppler
to time mapping is the replay's linear approximation.

The three geometry atoms average 2.249, 2.756 and 3.316 cycles per
second across the original pair centers. These are modeled phase rates
from the fixed height-to-wavelength ratio (43/0.48), rather than observed
vibration frequencies. The physical-time comparison fixes 2.249 Hz for
every scene, taken from the September geometry. It allows a new complex
amplitude for each acquisition and fold. A physical oscillator need not
keep one phase over months or through a polarization change.

| Location | Scene | Geometry gain early→late / late→early | Geometry phase | Constant-Hz gains | Constant-Hz phase |
| --- | --- | ---: | ---: | ---: | ---: |
| Pavement | Sep | -42.55% / +2.18% | -98.0° | -43.75% / +1.86% | -97.6° |
| Pavement | Oct | -14.72% / -2.37% | -127.4° | +0.75% / +7.49% | +152.4° |
| Pavement | Jun | **+14.84% / +5.41%** | **+10.4°** | -1.45% / -0.92% | +102.5° |
| +43 m | Sep | +10.29% / -15.58% | -46.1° | +11.28% / -15.93% | -59.0° |
| +43 m | Oct | -4.69% / -5.97% | -127.6° | -3.17% / +9.86% | -76.2° |
| +43 m | Jun | +0.41% / -101.74% | +112.4° | -2.80% / -19.36% | +156.4° |

The June pavement geometry fit clears the phase diagnostic. Two of its
32 neighboring patches also do. The September north mirror on pavement
clears it with +57.79% and +19.37% gains, at +44.5°. The east mirror at
+43 m fails the phase diagnostic on both transfers despite its high
ranks. No King result on these separated bands supports one shared
physical frequency, and the geometry-model success appears on one date
at pavement only. On the original gapped tracks, the constant-Hz model
has an October-only pass (+2.38%, +1.65%, +27.7°), with no such pass
after separating the raw bands. This comparison tests one fixed frequency
hypothesis, not every possible resonance or excitation.

## 5. Interpretation and limits

The locked King plan-position rank transfers on these two reused dates.
Its behavior depends on the noise reference and on which pixels the
rule samples. The elevated center fails the original gate even when
the references are held on the pavement. A point near the nominal
chamber's west wall can rank first at the corrected height on both
transfers. Phase prediction on separated raw bands does not replicate
across acquisition dates. The combined evidence does not establish a
stable direct +43 m return at the room center or a common physical tone.

The room label and wavelength were supplied. The test cannot identify
physical height separately from the assumed wave scale. A surface signal
could lie outside the chamber's direct projection. This audit cannot
distinguish surface motion from changing surface scatterers. It also
cannot rule out a response below the sensitivity of shortened looks.
The synthetic phase control checks the fit algebra. There is no injection
of a physically calibrated rock response into the radar measurement.
There are no probabilities from the spatial ranks, folds, or dates.

## 6. Provenance and rerun

- Original specification: `statement-replay/protocol.json` fields
  `tracking`, `focusing`, `selection`, `decision`. Original result:
  `statement-replay/README.md`, first table and sections “How the 36
  candidates were measured and selected” and “What the controls explain”.
- Measurement interpretation: `statements/statements.json` records S02,
  S05, S06 and S09-S12. See the [retracted paper, section 4,
  equations 20-24](https://www.mdpi.com/2072-4292/14/20/5231) and the
  [patent application, paragraphs 0004 and 0025 onward](https://patents.google.com/patent/WO2024008365A1/en).
  [Retraction notice](https://www.mdpi.com/2072-4292/18/16/2679)
- Parent comparison: `method-retest/README.md`, “What changed from the
  earlier tests”. Source catalog: `02_Data catalog/catalog.json`, two
  Capella C13 SLC records, ICEYE X50 SLC record and “Candidate algorithms
  from interviews”.
- Plan and height datum: `geo-retest/protocol.json` fields
  `horizontal_anchor`, `vertical_anchor`, and `chambers`.
  `geo-retest/run_geo.py` at `SITES` contains the metric box endpoints.
  [Petrie's survey](https://gizamedia.rc.fas.harvard.edu/images/MFA-images/Giza/GizaImage/full/library/petrie_gizeh.pdf)
- New design was frozen before reading numerical arrays or processing SLCs.
  The SHA-256 of the protocol is
  `030b23f41f883a3e84e379c0212faddce8628da4bc1d4224726e35`.
  [Frozen design](king_protocol.md) · [Input hashes and download URLs](king_inputs.json) · [CLI](README.md).
