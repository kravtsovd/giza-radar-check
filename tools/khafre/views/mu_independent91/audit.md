# Independent check of Khafre's middle-stack projection

The two fixed registration cases retain a large mismatch. An independent implementation reproduces the released calculation and survives the checks below. The result applies to the 20 m middle box, 70% air, five equal layers, and the 270° orientation. [Public test specification](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831), [20 m variants](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686413780), [Reference direction and entrance registration](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686493038)

## Independent reproduction

| Alignment, 432 bins | Extra tracks expected, 5×5 sub-bins | Fitted amplitude | Fit gain at full amplitude | Size relative to printed control |
|---|---:|---:|---:|---:|
| Base centers coincide | 78,736.91 | −0.00645 | −4,773.94 | 5.718 |
| Match the proposed entrance tip | 21,485.04 | +0.01600 | −3,467.94 | 4.985 |

Fit gain compares squared errors after allowing the same normalization and north gradient. Positive gain favors adding the modeled void. An amplitude of one is the stated 70% air model. The two calculations differ by less than 0.00002 expected tracks at the same sub-bin resolution. The independent test reads the same source transcription and triangulation estimates. It checks the propagation of those inputs. [Independent calculator](check.py), [Full numerical results and input hashes](results.json)

At 17×17 sub-bins the totals change to 78,745.03 and 21,438.58. The fitted amplitudes change to −0.00649 and +0.01594. At this resolution the base alignment predicts 76,280 extra tracks in the 268 bins where its excess exceeds 5%. Those bins record 351 fewer tracks than the published prediction. The tip alignment predicts 20,593 extra tracks in its 89 corresponding bins. Those bins record 68 extra tracks. These sums describe the chosen masks. [Published grids, Science pp. 836-837](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=5), [Numerical results](results.json)

## Checks for a numerical or instrument artifact

| Change, first number base and second tip | Fitted amplitude | Size relative to printed control |
|---|---:|---:|
| Only the 392 whole bins inside 35°, with source rays clipped to the cone | +0.0021 / +0.0182 | 5.530 / 4.862 |
| Approximate direction-dependent trigger overlap | −0.0065 / +0.0161 | 5.715 / 4.978 |
| Average nine positions across the nominal 6 ft tracking plane | −0.0065 / +0.0180 | 5.586 / 4.843 |
| Detector at z = −2.18 m | −0.0012 / +0.0127 | 5.821 / 4.738 |
| Use exponent 2.0 | −0.0070 / +0.0169 | 5.401 / 4.710 |
| Exact 215 m square and 137 m apex for rock paths | −0.0060 / +0.0153 | 6.025 / 5.186 |

The nine-position average samples the tracking plane uniformly. The trigger-overlap test uses centered planes and the minimum nominal gaps. Each is an approximation. Neither supplies the surveyed acceptance map. Changing the historical transport exponent is a separate test. Science p. 835 uses 2 in its introductory estimate. Page 838 gives 2.1 in the 40-70 GeV range. [Lynch 1973 Fig. 4](https://www.osti.gov/servlets/purl/4426923#page=4), [Science p. 835](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=4), [Science p. 838](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=7)

The result also survives a count likelihood with positive rates. The two null and void fits each refit a multiplicative normalization and north gradient. At 17×17 sub-bins the full-amplitude model worsens the Poisson deviance by 3,475 and 2,666. This checks sensitivity to the form of the loss function. The historical covariance and any prior selection of models remain unknown. [Numerical results](results.json)

## Geometry and response cross-checks

- **Orientation and box.** Use local +x south and +y east at 270°. The middle box is 8.867 m east-west by 10.699 m north-south. Its nominal world center is E 16.67 m, N 0.57 m with elevations 4.95-24.95 m. The entrance tie translates it by (−5.19, −4.36, +3.22) m. Each 4 m story contains a centered 2.8 m air layer. The independent calculation intersects each air layer separately in world coordinates. It intersects actual pyramid sides in slant distance. The released model's vertical-distance ratio gives the same transmission factor. [Public geometry and registration](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686493038), [Independent calculation](check.py)
- **Visible volume.** Integrating the intersection of the cone and rectangular footprint at each height gives 87.045% and 73.985% of the two boxes. The exact independent minima for air inside the cone are 1,082.40 and 834.59 m³ if the box has 70% air somewhere. Both lie inside the released geometric bounds. In the chosen five layers, the actual in-cone air volumes are 1,156.89 and 983.92 m³. A geometric minimum alone supplies no angular pattern for the counts. [Independent volume integration](check.py), [Numerical results](results.json)
- **Historical direction grid.** The north pole of the paper's coordinates fixes the row direction and solid angle factor. A skyward east/north/up decomposition independently gives 432 centers and 392 whole cells inside 35°. Matching either distance convention or the angular cut leaves the fixed case intact. The 35° contour concerns Phase I. [Science Figs. 5b and 8, pp. 834 and 836](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=3), [Conclusions, p. 839](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=8)
- **Scattering.** The 1969 note gives 60.7% and 78.9% signal retention at 30 m with a hardening threshold for 3° and 6° bins. Independent integration reproduces the current analytic estimate of 61.04% and 78.80% when energy is drawn independently per transverse axis. With common energy, it gives 63.08% and 79.39%. The 100 m hardened 6° case still differs from the note by about 8 percentage points. The 2° Gaussian sensitivity case is wider near the source. It retains 25.7% and 53.9% for a uniformly filled 3° and 6° square. These kernels are transport approximations. [Lynch Note 685, pp. 1-2 and 6](https://alvarezphysicsmemos.lbl.gov/physics_pdfs/APM681-690.pdf#page=49), [Independent integration](check.py)

## Caveats that matter for the readout

1. **Near-zero templates give unstable amplitudes.** The full-turn release uses a tiny absolute norm cutoff. Gaussian tails can make otherwise negligible directions eligible for an amplitude. The compact 20 m case includes fitted amplitudes above one million. Its comparison at signal sizes at least as large as the printed control is informative. There the released 2° run finds zero improvements in 122 of 360 sampled orientations. Inspection of that run also finds zero improvements in 147 orientations above 0.30 of the control norm. The independent recurrence checks the fixed 270° cases. [Public comparison rule](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831)
2. **Use the printed control as a scale.** The control vector takes the difference between two rounded residual panels in the fixed 3×5 patch. One unit of rounding uncertainty per cell allows a norm change bounded by √15 in that patch. Starting from 12.01 after projection, even the upper bound of 15.88 leaves the fine-grid middle-stack shapes above 4.32 and 3.76 times the comparator. The exact control room parameters and response outside the patch remain unavailable. [Science Fig. 11](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=6), [Public comparison rule](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831)
3. **The remaining uncertainty is physical.** The two ties are conditional readings of the rendering. The instrument reference point and calibrated angular acceptance remain unpublished. Unknown void placement or compensating opacity can change or suppress the angular pattern. The result addresses the expected pattern of the stated five-layer test. [Independent detector source ledger](../detector90/source-ledger.md), [Public scope](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686373831)

Run from the project root with `python tools/khafre/views/mu_independent91/check.py`.
