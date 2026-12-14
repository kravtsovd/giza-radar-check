# COSC-1 reference times and depths

Public source check, 2026-12-14. This Swedish active-source borehole is a calibration example. The sources are papers, published figures and archive documentation.

## The primary control is at 2.2-2.3 km

Krauss (2018), pp. 18-19, Fig. 3.3 VZ, explicitly identifies one clear PP reflection within the drilled range in the preprocessed vertical gather, at about 2,200 m. Two further events come from below the borehole. Section 4.1.3, p. 65, places the shear-zone reflector package (SZR) at 2,200-2,300 m by intersecting the upgoing picked branches with the direct P arrival, Fig. 3.16. Figs. 3.17 and B.2 place the pronounced corridor-stack package roughly within 0.75-0.80 s TWT at the borehole datum, a visual range only. The source uses this package as its own conversion tie, so a reproduction that tunes on it cannot count it again as a held-out validation.

Elger et al. (2021), sections 3.2 and 4.2-4.3, Figs. 3d and 4, report three strong synthetic events at 2,170-2,280 m, Group VII, supported by core and log anomalies associated with mafic rock. They associate these qualitatively with a strong 3D package around 0.85 s TWT. The individual events, three-event package, and tectonic base of the shear zone are distinct targets. Gradual mylonitization around 2,250-2,500 m yielded no identifiable reflection attributed to that texture in their analysis. The borehole may not reach the shear-zone base.

## Travel time and reference levels

| Depth (m) | Vertical P first arrival, one way (ms) |
|---:|---:|
| about 195 | 32 (reported pick) |
| 500 | about 90 |
| 1,250 | about 220 |
| 2,000 | about 350 |
| 2,480 | about 425 |

The 32 ms pick comes from Krauss section 5.4.1 (pp. 95, 98). The others are coarse figure reads, about +/-15 ms, from the first coherent direct P onset in Fig. 3.3 VZ (printed p. 19, PDF p. 33). Use top depth ticks at 500/1,250/2,000 m, the documented 2,480 m deep edge and the 0/0.5 s ticks. These are visual checks of order and units. There is no numerical COSC-1 pick table in the archive's public description. Elger section 2.3 describes a checkshot generated from the same ZOVSP first arrivals and a later synthetic tie adjusted against the measured seismogram (Fig. S1). The publisher's [Figure S1](https://agupubs.onlinelibrary.wiley.com/action/downloadSupplement?doi=10.1029%2F2020GC009376&file=2020GC009376-sup-0002-Figure+SI-S01.docx) returned HTTP 403 on direct retrieval. An independent hard-rock example with a numerical depth/time table is [IODP Hole 1256D, Table T5](https://iodp.tamu.edu/publications/exp309_312/EXP_REPT/CHAPTERS/0912_101.PDF#page=124). That table reports TWT including the water path, at depths below seafloor, for a separate site.

- Krauss Table 2.1, p. 7, gives the borehole collar as 522.8 m above sea level, approximate ground elevation 523 m. The thesis uses 522 m for the processing comparison. The 3D time volume is statically referenced to 750 m above sea level, replacement velocity 5,700 m/s. The thesis adds 40 ms to the borehole corridor stack for its 3D datum comparison (pp. 60-61), a reported workflow value. A simple geometric calculation for 228 m at 5,700 m/s gives about 40 ms one way or 80 ms two way. Keep the published 40 ms applied shift distinct from that calculation and check the time coordinates for each product.
- Elger section 3.2 separately reports shifting the 3D trace 65 ms earlier to tie the synthetic in a window of 580-900 ms, with correlation 0.449. That fitted shift is distinct from the thesis's datum shift. ZOVSP versus synthetic correlation is about 0.7 after the well-tie procedure. Neither number is a first-arrival error or a validation of exact reflector depths.
- Krauss sections 3.1.2 and 4.1.3 report worst-case first-break timing error about 5 ms, total absolute depth error about 40 m at total depth, and expected relative depth error below 10 m. These are author estimates, with roughly 5 m each for tool depth and measured-to-vertical depth differences at the bottom. The surface comparison's +/-40 ms TWT or ~125 m at 2.5 km is a 5% rule of thumb, not the uncertainty of an individual horizon.
- The ZOVSP source offset is 28.8 m. A distinct far-offset shot was 1,931 m away (Krauss Table 2.3). Receiver coupling is poor in the upper ~100 m, and measured interval velocity is unreliable above 126 m. Krauss's published depth conversion uses 5,840 m/s there, tuned against the deep SZR tie. The source's sample rate is 1 ms and receiver spacing is 2 m, so adjacent first breaks differ by only about 0.33 ms. Krauss estimates velocity over 20 m. The 3C preprocessed archive is the arrival-time product. The final 1C archive is the separated upgoing product with the direct P first-arrival time already added per trace, so its horizontal-event times are already on the TWT convention.
- If p(z) is the direct one-way P arrival and r(z) the primary PP arrival in the preprocessed time coordinates, then TWT is approximately r(z) + p(z), and the lag relative to the first arrival is approximately r(z) - p(z) = TWT - 2p(z). A primary nearly horizontal reflector approaches zero lag at its borehole intersection; tilted reflectors can curve and keep residual slope after the TWT shift. Krauss pp. 17, 34-35, Figs. 3.2 and 3.15-3.16.
- Krauss's published active-source interferometry comparison (pp. 95, 98-100, Fig. 5.21) puts time zero at its 195 m virtual source. The author shifted the reference 29 ms to align direct arrivals, 3 ms less than the 32 ms pick, and found roughly 3 ms depth-dependent residual. At this virtual datum, 0.12 s and 0.46 s TWT match, 0.09 s and 0.52 s do not, and the SZR package matches at 0.68-0.73 s TWT. These are virtual-datum comparison times. Restoring two near-surface legs gives roughly 0.74-0.79 s for the SZR, consistent with the surface-datum figures above. The comparison uses the site's active walkaway shots with borehole receivers.

## 3D horizons and geometry

| Item | Source reference | Use |
|---|---|---|
| H400 | Elger Fig. 5b, upper package dips west. Its map spans roughly 0.45-0.60 s TWT. | Map range, not a well-time pick. The name does not fix the lag at 400 ms. |
| H600 | Elger Fig. 5c and section 3.2, about 0.60 s TWT near the borehole in the 3D time volume. It dips east and truncates the upper package. | Possible tie to Group V (1,470-1,610 m in the synthetic) after shifting 3D. About 0.535 s is the arithmetic result of applying the 65 ms tie to 0.60 s, not a measured ZOVSP peak. The packages meet near 1,500 m in the authors' interpretation. |
| About 0.70 s 3D | Elger section 4.3 tentatively ties it to the weaker Group VI (1,830-2,160 m). | Difficult to trace through the 3D volume. |
| U3 and U4 | Elger Fig. 5a,d. U3 is about 1.1 s TWT and below the borehole. U4 is a deeper member of a west-dipping package. | Neither offers a borehole intersection within the sampled depth range. |

Elger Fig. 4 compares the borehole products with 2D trace 185 and 3D inline 1043 / crossline 1079. The closest 3D lines are 17 m south and 5 m east of the collar (Krauss p. 60). The 2D line's midpoint bins do not intersect the borehole. Elger Fig. 5 uses inline 1044 and its horizon maps. The dip directions above follow Fig. 5 and section 3.2. A sentence in section 4.3 reverses the order of the dips when describing the 0.6 s discordance. Opposing dips, hard-rock anisotropy, sparse 3D coverage, rough terrain, variable near-surface conditions and imperfect static corrections complicate a one-to-one tie. Krauss Figs. 4.10-4.13 show a better fit on crossline 1079 than inline 1043 and offsets of about 150 m in the original depth conversion at SZR before recalculating with VSP velocities.

## Source links

- [Krauss (2018), original thesis](https://tubaf.qucosa.de/api/qucosa%3A23371/attachment/ATT-0/). Printed page numbers above are 14 lower than the PDF viewer index. Fig. 3.3 VZ is PDF p. 33, Fig. 3.16 p. 49, Fig. 3.17 p. 50, and Fig. B.2 p. 174.
- [Elger et al. (2021), article and figure captions](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2020GC009376), especially sections 2.2-2.3, 3.2, 4.2-4.3 and Figs. 4-5.
- [Krauss et al., GFZ ZOVSP data description](https://datapub.gfz-potsdam.de/download/10.5880.GFZ.4.2.2020.010nuig/2020-010_Krauss-et-al_COSC-1_ZOVSP_data-description.pdf), pp. 2-3, and [archive DOI](https://doi.org/10.5880/GFZ.4.2.2020.010).
- [Hedin et al. (2016), original limited 3D reconstruction](https://doi.org/10.1016/j.tecto.2015.12.013), sections 3.1-3.2 and Fig. 9. Maximum borehole deviation is about 100 m eastward. The depth image is referenced to the local surface.
- [Simon et al. (2017), anisotropic velocity and timing](https://academic.oup.com/gji/article/210/3/1332/3837696), Figs. 10-12 and Table 3. A vertical ZOVSP velocity profile produces a >20 ms first-arrival mismatch for some off-axis observations with paths about 2 km long. The combined anisotropic model's 11.5 ms RMS is for surface and walkaway first arrivals across three lines.
