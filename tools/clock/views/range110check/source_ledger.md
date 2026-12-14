# Khafre pulse projection audit

The corrected amplitude conversion and the registered classifications reproduce.
The score separates movement from the best complex copy at a single known position.
Two unresolved fixed positions can reproduce both tested projections. [Pulse plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735), [gain correction](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688883066) and [two-point construction](two_fixed_points.md).

| Imposed motion | Fraction of energy in the wideband residual | First tested power, three sites | First tested power, all blocks |
|---|---:|---:|---:|
| 1 mm | 0.0009114% to 0.0010357% | 10,000 | 10,000 |
| 10 mm | 0.0910945% to 0.1035018% | 30 | 300 |

The three-site criterion requires the same sites in all four pulse blocks. Those blocks come from two acquisitions. The result holds at every relative phase at the listed grid powers. The stored gains give sufficient continuous power bounds of 4,523.84 and 5,540.82 for 1 mm. They give 22.9853 and 125.8199 for 10 mm. These are power multiples of the local stationary reference. A value strictly above the bound suffices under the fixed backgrounds and templates. [Pulse plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735).

<details>
<summary>Amplitude and path units</summary>

Let `q` be the complex integer file sample, and `a` the CPHD AmpSF for that pulse. The physical sample convention used here is `Y = a q`. The inherited image port uses an additional `a` as a pulse weight. If `B` includes the other focusing steps, the image before normalization is `B[a Y]`. The unit synthetic image is `B[a E]`, where `E` has unit voltage. Multiplying the normalized image mixture by its block maximum `M` gives `B[a(Y + M g E)]`. Thus the pulse gain is `M g`, with no additional AmpSF. In stored integer units the same ideal addition would be `M g E / a` before decoding and quantization. [NGA SarPy CPHD amplitude scaling](https://github.com/ngageoint/sarpy/blob/master/sarpy/io/phase_history/cphd.py#L36) and [published conversion](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688883066).

At all 16 site-block combinations, the independently read 24 by 32 patches reproduce the converted gain to relative error below 9e-16. The four maxima lie between 36,355.14 and 99,209.59 in the inherited image units. Omitting the maximum reduced the injected amplitude by that factor. The saved discarded file matches the published digest and uses those smaller gains. Its thresholds cannot be carried into the corrected result. [Discarded calculation receipt](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688883066).

The synthetic echo uses negative propagation phase. The match uses positive phase with the transmitter-plus-receiver path in metres and the frequency in hertz. The exact frequency mean is half a sample below the nominal center on the even grid. I read 12 public Capella pulses in byte ranges and checked the released kernel against direct complex sums. The largest relative normalized difference was 5.0e-14. The two AmpSF injection expressions agreed to 6.1e-16. The check stores only aggregate errors. It does not recompute the complete background gains from the raw signal histories. The result records public source URLs and metadata digests.

</details>

<details>
<summary>All-phase and fixed-target checks</summary>

With background gains `a,b` in unit-injection coordinates and a rotating injection of magnitude `r`, the moving gains are `a+z,b+z`, where `|z|=r`. The amplitude window holds for every phase when `r >= 2|a|`. The ratio condition also requires `r >= |a|+2|b-a|`. The stationary copy passes its ratio condition when `a+z` lies in a disk centered at `4b/3` with radius `2|b|/3`. Its amplitude gate is the same as the movement gate. When movement passes every phase, the copy passes some phase exactly when the circle meets that disk. The independent implementation also checks general templates by finding each phase inequality's exact boundary angles.

The power grid, all phase masks and every-phase decisions agree with the stored result. Independent reconstructions use all 65,536 public pulse position records across the four blocks. The largest difference in a wideband energy fraction is 1.1e-16. The largest difference in the complex gains for the four-point control is 5.0e-11. The unmodified backgrounds alone pass the ratio test in zero of 16 blocks for either radius.

The four fixed points produce 48 calibrated false calls in 384 phase trials at 100 million power for 1 mm. All 24 phases pass in two blocks at the horizontal site. Their asymptotic first-gain magnitudes are 1.2127 and 0.7860. Their distances from the target ratio of +1 are 0.2461 and 0.4926. The latter sits close to the accepted limit of 0.5.

For 10 mm the four fixed points pass four calibrated phases at 10 power. They pass none from 30 power upward on the tested grid. The ratio by itself gives 23 calls at 30 power and 72 at 100 million. The injected gain is known only in the calibration. A ratio-only call on an unknown scene has no corresponding amplitude veto. [Pulse plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735).

</details>

## Reproduce

Run with Python 3 and NumPy using one BLAS thread. The optional kernel argument adds a C++ spot-check against byte ranges from the public Capella recordings. No raw signal data are written. The check uses the saved image and point products from the pulse experiment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 verify_range.py --work independent_work \
  --kernel independent_range.cpp > results.json
```

[Verification code](verify_range.py) and [numerical results](results.json).
