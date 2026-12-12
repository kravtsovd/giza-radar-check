# King +43 m diagnostic protocol

Frozen before reading numerical tracks or processing pixels for this audit. The
published ranks 31/32, 32/32, 31/32 and the review's stated concerns were known.
This is a post-result diagnostic of those acquisitions.

## 1. Fixed recipe and input identity

Use only the September and October 2024 Capella C13 and June 2025 ICEYE X50
tracks and native SLCs. King's Chamber plan coordinates are the original
survey anchor (E 2.50698, N -11.01852 m). Use +43 m relative to the same
pavement datum, adjacent pairs, along-track steering, assumed wavelength
0.48 m, 25% isotropic shrinkage and strict beat counts. The original per-site
gate remains >=31 of 32 and strictly above both RMS and intact-image power
ranks. October is the original primary transfer and June the secondary
transfer. The original overall gate also requires two other chambers. This
audit evaluates King's component only.

SHA-256 identities for the original protocol, recipe and reader source,
three NPZs, three SLCs and their metadata are in king_inputs.json. Validate
the files before analysis. Preserve primary scores and diagnostics separately.

## 2. Phase prediction and smooth control

Use the complex tracked displacement, never the RF phase. Compare a complex
affine function of normalized time to the same function plus the fixed
rotating atom. Fit on each training interval with a covariance estimated from
the designated reference tracks on that interval only. Include intercept
and slope, and do not center or rescale test observations with target data.
Score both directions in unweighted held-out displacement SSE. Report the
relative reduction over the affine model (positive favors adding the atom),
the wrapped phase difference of the separately estimated complex coefficients
and amplitude ratio, plus the same outputs for the 32 translations. Expected
coherent effect is positive gain in both directions and |phase error| <=45
degrees. This is a diagnostic criterion, not the original gate. An exact
affine-plus-atom injection checks the numerical phase and prediction recovery.

NPZ: contiguous 96/96 split, plus the first and last 48 pairs with a 96-pair
gap. Compute overlapped support and Hamming-window cosine (mean over cross
fold midpoints), and RMS cosine of signed adjacent weight differences, under
uniform nominal aperture-time support. Neither split is independent.

Raw SLC: keep the original 193-look calculation for ranking. Separately
use quarter-dwell Hamming looks, centered on 49 uniformly spaced times in
[3/16,5/16] and 49 in [11/16,13/16] of dwell. Use adjacent pairs inside each
block, with the original pair step and no cross-block pair. Their nominal
Fourier-bin supports are disjoint with a dwell gap of 1/8. Apply the same
phase diagnostic to King at both projection heights with corresponding
references, and to the translations. This changes the measurement response.
There can still be common static scene structure and spectral leakage.

## 3. Reference dependence

Original NPZ: compare full 48 m ring, ordinary scores, the two interleaved
16-point 48 m half-rings, and 100% diagonal isotropic weighting (ordinary).
Keep median and whitening references identical for the two half-rings unless
explicitly isolating the components. Isolate median subtraction by replacing
it with zero while keeping the original fixed covariance. Also score
white-shrinkage 0.50 and 0.75 with the original median and ring (0.25 remains
the gate setting). Report strict ranks, target, best neighbor, per-radius
medians and distance from target/control to closest ring point, descriptive
only. Raw SLC: compare full 48 and 64 m 32-point rings with exact same angular
sampling about the pyramid center, with both median and covariance changed.
Match the reference sampling height to the tested plane. At +43 also show
the fixed pavement ring as a sensitivity diagnostic. Use every reported
variant. A robust location should survive the explicit alternative rings.

## 4. Projection and mirror control

Measure the original King plus 32 translations on the pavement plane, and
at the same plan positions on the +43 m plane. Use native RPCs, same even
patch rounding, same preprocessing and +43 m steering in both branches
(steering geometry evaluated at the measurement coordinates). Report
native pixel displacement, its local pavement-equivalent EN shift via
inversion of the RPC, and signed near-range displacement predicted from
the mid-dwell orbit (+43 cot incidence toward the horizontal LOS). Check
RPC inversion closure, and give slant-range change from the orbit as an
independent sign and approximate magnitude check, in native axes.

At both heights use all three sign reflections of E/N about the pyramid
center, with their own identical 32-neighbor arrangement and the same
rings. Apply the original gate individually to each, and report scores,
power and fit margins. These positions match nominal roof height and
pyramid radius in a symmetric ideal pyramid. Look-side, masonry, layover
and shared pixels can differ, so show plan and native-pixel control overlap
and describe the controls as comparative, not exchangeable or verified empty.
Expect a direct fixed-height source to meet the gate at +43 m on both
transfer scenes, with no mirror passing both. A surface-mediated response
need not follow the chamber's direct-return projection.

## 5. Transfer meaning

Compare the frozen geometry-scaled atom with a physical constant-Hz
alternative. Use the modeled King's September unwrapped phase span divided
by 2pi times the elapsed pair-center time (no frequency fitting or search).
For all dates, within-date split comparisons may fit a separate complex
amplitude plus the same affine nuisance, with no phase matching across
dates. Report all geometric equivalent Hz and constant-Hz held-out losses,
both on preserved arrays and disjoint SLC bands. Use identical split rules;
the narrower-filter comparison is a sensitivity check. Interpret geometric
consistency as consistency with h/L, not evidence of measured vibration or
an identified height. No probabilities from ranks, repeats or surrogates.

## 6. Priority and decision boundaries

1. Re-run locked King scoring and reference sensitivity on hashed NPZs.
2. Test phase extrapolation against affine nuisance, including a positive
   numerical control, shared-support diagnostics and disjoint SLC bands.
3. Remeasure projected and pavement locations with mirrors and rings in
   each of the three native images. Assess direct projection and physical
   transfer jointly without selecting a ring, location, band or frequency.

Directional diagnostics can weaken an interpretation without changing the
original ranks. These three reused scenes cannot settle other rooms,
other methods, or all possible mechanisms for surface motion.
