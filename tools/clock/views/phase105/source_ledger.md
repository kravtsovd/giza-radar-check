# Khafre radar phase audit

The published rules separate the specified strong injections at all four sites.
A fixed-position model with complex reflectivity can pass both rules.
The unmodified scene passed the full-band gate in zero of the 16 site-block combinations. [Power plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687311912) and [phase plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688317884).

| Addition | Full gate | Gated temporal | Gated fixed | Full-band negative phase |
|---|---:|---:|---:|---:|
| None | 0/16 | 0/16 | 0/16 | 4/16 |
| 10 mm path motion, 100-power | 16/16 | 16/16 | 0/16 | 16/16 |
| Real amplitude change, 100-power | 16/16 | 16/16 | 0/16 | 0/16 |
| Four fixed points, 100-power | 16/16 | 0/16 | 16/16 | 4/16 |
| Complex amplitude surrogate, same scale | 16/16 | 16/16 | 0/16 | 16/16 |

Power means nominal power relative to the stationary reference point. The gate combines the full-band spatial win with the prescribed depth-label tolerance. Quarter spatial wins are reported separately. The four blocks come from two acquisitions. The phase result dropped from four joint sites to two when the focus correction was omitted. See [recomputed results](result.json).

<details>
<summary>Why a stationary echo can pass</summary>

Use a fixed position with complex voltage gain proportional to

```
g(theta) = 1 + 0.5 i cos(theta) + 0.5 cos(2 theta).
```

The two first-order coefficients are both `i/4`. The two second-order coefficients are both `1/4`. Their products have opposite signs. The relative phase score is therefore -1 before imaging. If the modulation clock is independent of carrier frequency, the row spacing scales as the inverse of carrier. This holds for a complex reflection change or a local time-varying gain. Aspect-dependent and frequency-dependent reflectivity is a standard SAR model class. The construction supplies a tuned modulation rate at each site and block. Evidence of such a rate in the observed scene was outside this test. [Borcea et al., Synthetic Aperture Imaging of Direction and Frequency Dependent Reflectivities](https://arxiv.org/abs/1508.04833).

The numerical check used the archived real-amplitude images and the image of the fixed center point. It subtracted the fixed component and rotated the first-order azimuth neighborhoods by 90 degrees. Their edges were halfway to adjacent nominal orders. It then restored the fixed component and added the result to the recorded scene. The estimator searched the same 25 candidate centers independently in each band. This approximates the complex reflection change after imaging. The approximation uses the known injected spacing to build the control. It makes no pulse-level claim about harmonic spill beyond those neighborhoods.

In the full band the surrogate had 0.9921 to 1.0027 times the real-amplitude addition's cutout energy. Its corrected score ran from -0.999992 to -0.552475. The full gate, temporal classification and negative sign held in all 16 tests. This preserves the actual aperture geometry, background and spatial competitors. See [verification code](check_phase.py) and [results](result.json).

An exact ambiguity also exists. A stationary target with gain `exp(-i 2*pi*f*delta_L(t)/c)` produces the same echo as motion with two-way path change `delta_L(t)`. This identity holds across bands. The two hypotheses predict identical measurements if that gain is allowed. The data here impose tones from 8.62 to 50.58 Hz. A single scene-wide clock tone cannot match all of them. A physical nuisance model would need additional structure.

</details>

<details>
<summary>Geometry, thresholds and independent checks</summary>

The score uses the product of the two first-order echoes and the conjugated product of the second-order echoes. Taking the real part makes reversing the conjugation immaterial. A common phase and any phase linear in row cancel. If the residual phase is quadratic with second derivative `k` radians per row squared, the relative phase changes by `3*k*d^2` up to sign. The original central-pulse correction comes from the positive focusing phasor in the backprojection kernel. It is important at the measured spacings. The four-point control's correction term spans 0.342 to 10.855 radians before wrapping. None of those 16 fixed cases gave a negative raw score. Four gave a negative corrected score because the fixed points occupy separate positions. The band comparison identified all 16 as fixed. [Phase plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688317884) and [bistatic paired-echo derivation, Clemente and Soraghan, pp. 3-4, Eqs. 21-22](https://cdn.ima.org.uk/wp/wp-content/uploads/2011/10/On-the-Effect-of-Vibrating-Targets-in-Bistatic-SAR-Images.pdf#page=3).

The outer-quarter center frequencies were 9.4625 and 9.8375 GHz in September. They were 9.375 and 9.825 GHz in October. The full-band centers were about 9.65 and 9.60 GHz. For both shorter-spacing sites, shifting a fixed pattern by one row in opposite directions in the two quarters would switch its band classification to temporal. One row spans about 0.25 to 0.26 m along track. The estimated spacing of the actual four-point control is constant across all bands. For the two longer-spacing sites, the smallest switch needs 2 to 6 rows in at least one quarter. These are decision margins computed from the recorded geometry. They do not measure a pointing or calibration error. [Power plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687311912).

The audit independently read the 35-column cutouts and recomputed 528 power searches and complex four-pixel phase scores. It used three public CPHD position records per block. No public radar signal bytes were requested. The largest difference was 3.4e-16 relative for archived pair scores, 1.8e-15 absolute for the four complex samples and 1.1e-7 rad for a single path phase. All spacing and gate calls agreed. Split-band residual sums and conditional depth labels agreed exactly. At 100-power the controls are intentionally strong. No inference about motion radius or depth in the actual scene follows from this injection. [Peak selection plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899).

A useful follow-up is a pulse-level fixed-position complex-reflectivity injection with the same known clock and power. Test the frequency dependence of the complex response before collapse to a band image. The 10 mm injection's two-way path change is about 12.5 to 14.2 mm at its extrema. Its maximum phase difference across the quarter centers is only 0.111 to 0.118 rad. That test needs calibrated reference echoes and signal-to-noise adequate for this small phase difference. An exact frequency-dependent gain remains observationally equivalent.

</details>

## Reproduction and sources

Run with Python 3 and NumPy. Set BLAS threads to one. The script accepts the directory containing the previous image products. The measured run used 149 MB peak resident memory and took about four seconds.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 check_phase.py --work ../independent_work > result.json
```

- Plans were posted on 14 December 2026 at 04:12:01 and 05:10:36 UTC. The audit checked the public comment bodies and their update timestamps. [Power plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687311912) and [phase plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688317884).
- Prior outputs were `independent_peaks.json`, `independent_split.json` and `independent_phase.json`. The check validates the chain of SHA-256 references between them. It reads 35 columns at each frozen site from the matching NPZ arrays. Those image products are inputs. The released backprojection code was inspected for the focus sign, with no computation imported from it.
- The two Capella recordings provide only their XML and the first, middle and last pulse position records in each block. The exact byte offsets and SHA-256 values are in the results. [16 September 2024 CPHD](https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/9/16/CAPELLA_C13_SP_CPHD_HH_20240916215711_20240916215743/CAPELLA_C13_SP_CPHD_HH_20240916215711_20240916215743.cphd) and [4 October 2024 CPHD](https://capella-open-data.s3.us-west-2.amazonaws.com/data/2024/10/4/CAPELLA_C13_SP_CPHD_HH_20241004001939_20241004002012/CAPELLA_C13_SP_CPHD_HH_20241004001939_20241004002012.cphd).
