# Which published raster matches the later slides?

Three slide panels match across two recordings. None of the published figures or the two website images yields a comparable match to those slides.

| Slide panel | Same texture in Spoleto | Highest paper score | Highest website score |
|---|---:|---:|---:|
| January 2:02:37, upper | 0.805 | 0.182 (fig. 18) | -0.004 |
| January 2:02:37, lower | 0.844 | 0.231 (fig. 9) | 0.060 |
| January 2:03:13 | 0.923 | 0.133 (fig. 17) | -0.009 |
| January 2:03:28 | | 0.245 (fig. 9) | -0.002 |

The transformed website control recovered the crop and flip with a score of 0.978. Two known mismatches between the different slide panels score 0.013 and 0.015 under direct alignment. Against the full website image, the first slide's broad tones give 0.717. Its fine features give -0.015.

## Sources

- The published reference is the university's final copy of Biondi et al. (2020), *IEEE JSTARS* 13, 6337-6351. The search used the embedded rasters in figures 6 and 9-27. Figure 21 on printed page 6348 has Range and Azimuth as its horizontal and vertical axes, both in pixels. Figure 27 on printed page 6349 plots longitudinal distance against energy. [University record](https://strathprints.strath.ac.uk/74281/) · [Published PDF](https://pure.strath.ac.uk/ws/portalfiles/portal/113031316/Biondi_etal_IEEE_JSTAEORS_Monitoring_of_critical_infrastructures_by_micro_motion_estimation.pdf) · [DOI](https://doi.org/10.1109/JSTARS.2020.3030977)
- The HarmonicSAR page links two colored PNGs. Neither PNG labels the plot axes. The two show the same underlying texture with annotations added in the second. [Source page](https://www.harmonicsar.com/Mosul.html) · [Mosul_2.png](https://www.harmonicsar.com/HarmonicSAR/Mosul/Mosul_2.png) · [Mosul_3.png](https://www.harmonicsar.com/HarmonicSAR/Mosul/Mosul_3.png)
- Two video sources show the same panel set. We inspected the original cached 1920 × 1080 video frames. The tested crops come from the top and bottom plots in the first pair, and one plot in the next pair. The fourth January plot has no paired Spoleto frame in this test. [Spoleto 47:54](https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=2874s) · [Spoleto 49:01](https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=2941s) · [January 2:02:37](https://www.youtube.com/watch?v=bhaz6vd4nSI&t=7357s) · [January 2:03:13](https://www.youtube.com/watch?v=bhaz6vd4nSI&t=7393s) · [January 2:03:28](https://www.youtube.com/watch?v=bhaz6vd4nSI&t=7408s)

## How to reproduce

Put the published PDF, `site-2.png` and `site-3.png` beside `compare.py`. Save the video frames as `detail/<YouTube ID>/<six-digit second>.jpg` beside the audit folder. Check each file against the hashes in `evidence.json`. Run `OPENBLAS_NUM_THREADS=1 python tools/plates/views/plate168/compare.py` from the repository root. The script writes the scores to `scores.json`.

The fit searched translated crops, independent width and height scales, eight orientations and local offsets. It uses one checkerboard set of pixels to align the rasters and scores the alternate set after alignment. The main score is Pearson's r for high-pass tone, which tests whether fine features land in the same places. Direct controls use visually identified full-panel crops as a starting point. The cropped, flipped and stretched website control goes through the same search as the slide crops.

Neighbors are correlated, and the reported maxima are descriptive similarity scores. No probability of a chance match was estimated.

The search covers this set of public displays and conventional crop and stretch reuse. The result leaves open smaller excerpts, other source files, general rotations, nonlinear recoloring, geometric warps and separate processing of related data. Repeated texture across two recordings establishes display reuse. The slide crops show no readable numeric axes, so the comparison yields no physical coordinates or depth.
