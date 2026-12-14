# Independent Capella motion-spacing audit

**The two-order search recovered the inserted 10 mm echo in all 16 high-power mixtures.** Each of the four supplied sites passed in both blocks of both acquisitions. The unchanged scenes and high-power stationary single-point controls had zero joint hits. A separate test with four stationary image-plane responses produced the same pattern, showing that the power statistic alone cannot identify motion as its physical cause. [Frozen public plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899)

| Input, 16 cases per row | Spatial wins, two orders | Within 2 m, two orders | Joint hits, two orders | Joint hits, single pair |
| --- | ---: | ---: | ---: | ---: |
| Unchanged scene | 0 | 0 | 0 | 0 |
| Stationary, 1x reference power | 2 | 0 | 0 | 0 |
| Stationary, 100x reference power | 13 | 0 | 0 | 0 |
| 1 mm, 1x reference power | 3 | 2 | 0 | 1 |
| 1 mm, 100x reference power | 14 | 3 | 3 | 8 |
| 10 mm, 1x reference power | 14 | 15 | 14 | 8 |
| 10 mm, 100x reference power | 16 | 16 | 16 | 12 |

The high-power 10 mm results have median and maximum absolute errors of **0.231 and 0.464 rows**, **0.060 and 0.118 m** along the image, and **0.035 and 0.072 Hz**. Their conditional depth errors are **0.104 and 0.196 m**. The central power statistic was 12.46 to 936.16 times the strongest neighboring statistic. The motion model assigned 8.62 to 50.58 Hz. Four September cases at high power had a single-pair maximum at roughly twice the two-order spacing. [Test plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899), [injected-echo construction](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7683719602)

## Separation of inputs and physical interpretation

- The search received a 35-column complex image band and the supplied center. The calling code mixed the arrays using the supplied static-reference normalization. The estimator pooled each 5-by-3 patch, evaluated the weaker member of each symmetric pair, and maximized the geometric mean of orders one and two. All 25 positions used the same integer spacings from 24 rows through the safe common limit. Ascending-order `argmax` retained the smaller spacing at ties. The 24 neighbors are local comparisons. Both blocks on one date come from the same acquisition. [Frozen public plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899)
- The search output was saved before reading the reference implementation or calibration. The separate conversion then multiplied the spacing by the azimuth metres per row and orbit-derived spatial-frequency slope. It inverted the two-wavelength clock with the stated 2.4 m interface. Calibration divided the nominal modeled frequency by the path index of the same modeled depth to obtain the geometry coefficient. That division recovers the proportionality in the modeled law. The numerical depth error is conditional on the use of the same law for injection and readback.
- The isolated-point results were saved separately. With the two-order score, 10 mm gave 16/16 joint hits, while isolated 0 and 1 mm each gave 0/16. An isolated static point won the spatial comparison 16/16. In a high-power static mixture the two-order score chose the minimum spacing of 24 rows in 14 of 16 cases. The absolute conditional depth error was at least 16.2 m. The static point's near wings explain why the spatial score by itself is insufficient here.

## Reference implementation audit

The reference code computes the peaks from the complex band before consulting the clock. Its coordinate and normalization assertions agree with the stored point metadata. The independent code agrees on **all 320** center offsets, winning neighbor coordinates, strict spatial wins and joint decisions, across the two scores and both mixed and isolated trials. The maximum frequency difference is **7.11e-15 Hz**. Mixed central powers agree within **1.32e-7 relative**. Our calculation uses double-precision mixtures. The reference forms its mixtures at the input precision before pooling. The reference also clips to the recorded native row count. Using the whole stored array extended two camera limits from 371 to 385 and from 368 to 384 rows in October. Neither changed a peak or a decision. Full comparison results are in `crosscheck.json`.

## Alternative explanations and scope

- **Four stationary echoes can pass.** After locking the result, I shifted the static point response by `-2d`, `-d`, `+d` and `+2d` in each frame and added those four fixed responses to the unchanged scene. Each copy had 25x the stationary reference patch power. I assigned `d` as the rounded target spacing for this separate counterexample. The same estimator received only the resulting image and center. It recovered the assigned spacing with a spatial win in **16/16** cases. This is a point-spread-function approximation in the image plane. It uses a separate arrangement for each block and supplies no common world-coordinate explanation across both acquisitions.
- A stationary point with reflectivity modulated at the fundamental and second harmonic can also generate this pattern. The estimator keeps image power and discards phase and sideband orientation. The calculation gives neither displacement radius nor a way to distinguish these mechanisms from a moving point when both make the same power pattern. The underlying radar response would need a separate phase or time-domain test for that distinction. [Definition of the power estimator](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7687141899)
- The test measures sensitivity to a known centered echo in a favorable focus plane. Its two observations are the September 16 and October 4, 2024 Capella-13 acquisitions. It gives no location search over an unknown center and no independently calibrated conversion from natural vibrations to physical depth. [Experiment scope and scene dates](https://github.com/kravtsovd/giza-radar-check/issues/33)

## Reproduction files

- `power_only.py` produced 112 mixed/background trials and 48 isolated trials. The frozen mixed power SHA-256 was `bc83c5f5a9e0c3674924ebe18d64bd5b6a55439157c14efa205703f58756089c`.
- `convert_locked.py` produced `conversion.json` with each central and strongest neighboring power and all spacing, frequency and label errors. The frozen conversion SHA-256 was `fcc3ea0c800eb35aacdbf6f161571c02e86e0d3cea9c0eddbe5c42f93ea409ee`.
- `crosscheck.py` produced `crosscheck.json` after the freeze, using the local reference JSON and its saved point images. All three scripts use one process. The estimator computes only narrow image bands. No raw CPHD samples were read during the audit.
