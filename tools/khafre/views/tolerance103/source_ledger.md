# What the Khafre directional tolerance measures

The two finite-detector models need about **7.7-8.8%** of additional per-direction adjustment to tie the published background score. This range applies to the stated scale and north-gradient model. The entrance registration can tie at less than 8%. Neither value measures the uncertainty of the historical telescope. [Tolerance protocol](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688252397), [Historical count panels](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=5), [Independent results](results.json)

| Model, fixed finite detector and L3 at 2.2 g/cm³ | Pearson counts | Poisson counts | Pearson with favorable ±1 | Poisson with favorable ±1 |
|---|---:|---:|---:|---:|
| Casing/base registration | 8.7505% | 8.7226% | 8.3208% | 8.2944% |
| Lower-mouth/entrance registration | 7.7772% | 7.6611% | 7.3086% | 7.1860% |

Both named cases fit a normalization and an additional north gradient capped at 0.15. The relative tolerance acts on the calibrated candidate prediction in every one of the 432 directions. The comparison uses the loss of the published background as a fixed benchmark. The background could achieve a lower loss with the same nuisance freedom. The ±1 stress gives a lower bound because it separately makes the benchmark worse and the candidate better. These are deterministic scores on the printed panels. They supply neither a measured instrument error nor a confidence interval. [Published definitions and counts](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=5), [Saved tolerance results](../../../../data/evidence/khafre/muons/tolerance5.json)

## A calibration counterexample

| Extra allowed calibration above the simple north gradient | Casing/base, Poisson | Lower-mouth/entrance, Poisson |
|---|---:|---:|
| None | 8.723% | 7.661% |
| Increase north coefficient cap from 0.15 to 0.30 | 8.683% | 7.522% |
| Add a signed east term with coefficient capped at 0.15 | 7.996% | 6.943% |
| Add a symmetric term proportional to one minus the squared up component | 6.477% | 7.598% |
| Use known trigger dimensions and let the reference gap exceed the actual gap by 0.10 m | 6.893% | 7.839% |

The additional smooth terms keep all acceptance multipliers positive. The symmetric term allows at most a 9.9% change from vertical to the edge of the 35° cone before applying the scale and north terms. The geometric example shifts the reference bottom-to-upper gap by 10 cm in an ideal three-plane overlap model. That gives a 1.001-1.097 ratio of actual to reference aperture across the tested directions. The change keeps the four-foot iron stack of the nominal geometry. The extra gap belongs to the hypothetical reference. The model uses the public widths and approximate plane spacing. It has no independent evidence that the historical reference gap was wrong by 10 cm. Lateral offset examples in the same calculation mostly increase the tolerance. [Instrument layout, Science p. 834](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=3), [Lynch 1973 Fig. 4](https://www.osti.gov/servlets/purl/4426923#page=4), [Calibration sensitivity results](results.json)

The historical 0.15 gradient was fitted to the tracks and entered the published prediction. Within the cone it permits an approximately ±8.5% response variation around vertical, with opposite signs in the north and south. Its value varied between the two detector halves. The team rejected time periods with bad gas, cut events near counter edges, and stated that it lacked a correction for slow sensitivity changes with detector position. The separate 1967 bench tests give about 80% overall efficiency. None of these facts supplies a residual angular error bound. The extra 0.15 in the current calculation is an assumption above the fitted historical prediction. [Science pp. 836 and 838](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=5), [UCRL-17544 p. 9](https://escholarship.org/content/qt8mg911pk/qt8mg911pk.pdf#page=17)

## Mask and bounded exterior-fit checks

- The geometry mask includes directions whose modeled excess exceeds 1%, plus one neighboring bin. It leaves 71 training directions for the finite base case and 289 for the entrance case. Independently rebuilding that mask and fitting a scale plus north term reproduces hidden-region gains of -17,796 and -5,088. Negative gain favors the published empty model. The 40 m example and other artificial additions test survival through the new fit. They cannot test what the original data selection and background fit absorbed.
- With additive errors only inside the mask, the same statistic requires at least 11.86% and 11.88% to reverse those gains. If arbitrary additive errors affect the training bins too, the numbers are 2.80% and 4.36%. Those percentages are relative to the published baseline. They describe a statistic that extrapolates from the training region. They are separate from the whole-cone multiplicative tolerance.
- The unconstrained quadratic can reverse the base result. Its training matrix has condition number 179, and the signal fit extrapolates to a 62% downward correction. A 15% cap on this added correction makes the base gain -8,969. A 25% cap gives -3,354. At 50% it is +10,588. The independent constrained solution reproduces those scores. This tests an additive adjustment. A multiplicative efficiency would also change the expected size of the void signal, which is a separate modeling choice. [Exterior-fit protocol](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688080641), [Capped-fit protocol](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7688218676), [Numerical checks](results.json)

These facts support a conditional mismatch. To make it an instrument-based exclusion, an independent field calibration must bound the additional angular response or constrain the shape of that response. The original paper does not report that calibration. Archive targets include the separate detector-half counts, calibration and edge-cut maps, or direction-tagged runs at different detector orientations. [Science p. 838](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=7), [Historical record locators](../archives99/source_ledger.md)

<details markdown="1">
<summary>Independent solver and assumptions</summary>

The forward fraction is read from the saved finite-geometry run. No source code from the release is imported. The check does not recompute the muon transport. The input hashes and grid index are checked. For each tolerance, the score projects the observed value onto the candidate's allowed interval. The closest endpoint minimizes either count loss. The coefficients use linear coordinates for the normalization and gradient. The objective is convex in these coordinates. An independently optimized feasible point gives an upper bound. A supporting plane over the coefficient domain gives a lower bound. A sum-rate argument excludes scales outside that domain. The other tests use independent least squares on the selected exterior, and a constrained solver on the predicted fractional corrections.

```shell
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python tools/khafre/views/tolerance103/check.py data/evidence/khafre/muons
```

[Independent calculator](check.py) · [Saved forward fractions](../../../../data/evidence/khafre/muons/transport5.json) · [Results](results.json)

</details>
