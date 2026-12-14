# Can we replay the 0.5 Hz reflector test?

**The ICEYE trial used different satellite data from the Umbra tests.** The authors found the cleanest 0.5 Hz line in the second pair of side echoes. They report that the central echo lacked that line. [IEEE paper, IV-B, Figs. 15-17](https://xplorestaging.ieee.org/document/11690844/)

I could verify the published settings and the authors' account of the figures. I could not recover those plot images, the complex satellite samples, exact site, acquisition date, author code or a synchronized motion record. The evidence does not establish a MEMS sensor.

**One new numerical check is possible.** An [open ESA poster, Fig. 7](https://lps25.esa.int/lps25-presentations/poster/MIcro-Doppler%20InfrAstructure%20Stability%20Assessment%20using%20SAR%20%28MIDAS%29%20-.pdf#page=1) shows an earlier water tower observation. I recovered both plotted curves. The spectrum calculated from the time trace correlates at 0.972 with the printed spectrum. This checks the two charts against each other. The controlled reflector test came later.

Checked 14 December 2026. [Evidence, calibrated curves and source checks](evidence.json)

<details>
<summary>Which readings belong to the controlled test?</summary>

[IEEE TAES 62, pp. 17647-17665](https://doi.org/10.1109/TAES.2026.3733933). I used the [indexed IEEE text and captions](https://xplorestaging.ieee.org/document/11690844/). Section and figure numbers provide the precise locations. The publisher lists an [open PDF](https://ieeexplore.ieee.org/ielx8/7/11316225/11690844.pdf?arnumber=11690844). The direct request returned HTTP 418. The [OpenAlex copy](https://content.openalex.org/works/W7214171581.pdf) required authentication.

| Where | What the authors report |
|---|---|
| Fig. 6, III-C | Model sweep over 0.5-10 Hz and 0.5-20 mm. The cross marks 0.5 Hz and 5.4 mm. |
| Fig. 6a,c,e | Fundamental amplitude at the centre, then first and second echo pairs. |
| Fig. 6b,d,f | Fundamental amplitude divided by the strongest component at each location. |
| Figs. 12-13, IV-B | A 25 cm square reflector moved along a tilted SSW-NNE rail near a tower. |
| Fig. 14 | The authors tracked the strongest frequency within 5 m either side of the centre. |
| Fig. 15 | The central echo lacks the expected 0.5 Hz component. |
| Fig. 16 | The first pair shows the fundamental and a second harmonic. |
| Fig. 17 | The second pair gives the cleanest line. Panels a,c show simulations and b,d show measurements. |
| Figs. 18-19 | An 8.3 by 11.2 m neighbourhood shows features near 0.5, 1 and 2 Hz. |

The red reference line in Fig. 17 marks the known frequency. Its tick labels and numerical heights remain unverified. The 0.5 Hz endpoint of Fig. 6 sets the lower limit of that sweep. The authors report no corresponding universal detection floor there.

Fig. 14 compares a second reading of the same radar data with an ideal track. Both use the stated vibration parameters. Section V warns that regularly spaced stationary objects can also produce periodic signals. Surrounding pixels share echoes from the same reflector.

</details>

<details>
<summary>Why the side echoes matter and how long the record lasts</summary>

The rail stroke was 15 mm from end to end. Its peak amplitude was 7.5 mm. The authors estimated 5.4 mm along the radar line of sight. The implied projection factor is 0.72.

Using [ICEYE Table 1-1](https://sar.iceye.com/latest/productspecification/introduction/) at 9.65 GHz gives a wavelength of 31.067 mm. [Eqs. 6 and 24](https://xplorestaging.ieee.org/document/11690844/) give a phase modulation index of 2.184. For an ideal sinusoid the central coefficient is 0.119. The first two side coefficients are 0.558 and 0.392. The central coefficient first reaches zero at 5.945 mm. This helps explain why the chosen amplitude matters. The coefficients describe an ideal phase signal. They do not measure the heights of the published spectrum.

[Eqs. 17-21, Fig. 6 and IV-B](https://xplorestaging.ieee.org/document/11690844/) give 100 looks, 95% overlap and roughly 4.88 s of observation. The implied time between look centres is 41.01 ms. The resulting rate of 24.385 Hz agrees with the reported 24.37 Hz within rounding. The upper sampling limit is about 12.19 Hz.

The authors give an edge rejection example that loses two looks. With 98 contiguous looks, the centres span 3.978 s, or 1.989 cycles. The native Fourier spacing is 0.24883 Hz. The second positive bin falls at 0.49766 Hz. Its proximity to 0.5 Hz follows from the grid. It cannot establish an error of only 0.00234 Hz. The precise retained times and plotting settings remain unverified.

</details>

<details>
<summary>Which comparisons are independent?</summary>

- [Vattulainen et al., Figs. 7-8 and Tables 1-2, PDF pp. 8-10](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=10). All nine acquisitions used Umbra. A displacement transducer measured vertical motion in Glasgow and Trento. Tests 2-9 use 1-4 Hz carriers, tones or a sweep. Some include 0.2 Hz amplitude modulation. The separate ICEYE trial used oblique motion.
- [AIT 2025, printed p. 75, PDF p. 81](https://aitmilan2025.irea.cnr.it/wp-content/uploads/2025/11/abstract_book_XII_AIT.pdf#page=81). This abstract mentions an adjustable reflector with horizontal and vertical motion. It also reports a 0.04 Hz difference during simultaneous satellite and ground radar observations. The abstract names two bridges. It does not identify the paired frequencies, site or acquisition behind that number. Assigning this error to the 0.5 Hz test would require more evidence.
- [RADAR 2025](https://doi.org/10.1109/RADAR52380.2025.11031947), [indexed pp. 4-5, Tables I-III and Figs. 4-7](https://www.scribd.com/document/1067567930/Vibration-Induced-Micro-Doppler-Estimation-in-Spaceborne-SAR-Images-Using-Doppler-Centroid-Tracking-Across-Azimuth-Sub-Apertures). Ground and satellite observations of the tower occurred on the same day, 28 March 2024. Table III includes 2.1 Hz for both. The bridge observations were asynchronous. The authors describe a controlled target as future work.
- [ESA MIDAS poster, Fig. 7](https://lps25.esa.int/lps25-presentations/poster/MIcro-Doppler%20InfrAstructure%20Stability%20Assessment%20using%20SAR%20%28MIDAS%29%20-.pdf#page=1). The poster labels the earlier tower pass as ascending on 28 March 2024. It cites [IGARSS 2024](https://doi.org/10.1109/IGARSS53475.2024.10641129) for ground radar. Its 128 looks and 95% overlap differ from the conference text's 90% overlap.

</details>

<details>
<summary>Which public scenes and locations were checked?</summary>

The [ICEYE open catalogue](https://iceye-open-data-catalog.s3.amazonaws.com/stac-items/summary/footprint-summary-points.geojson) was last modified on 30 November 2026. I checked all 728 dated scenes and 18 Tenerife pair records. Neither 25 nor 28 March 2024 has a dated scene worldwide. Only [one descending stripmap scene](https://iceye-open-data-catalog.s3.amazonaws.com/stac-items/2026/08/ICEYE_SR4R1X_20260818T102226Z_10335520_X49_SM.json) overlaps the search box from 14.8 to 17.3 E and 39.6 to 42 N. The controlled trial used ascending Spotlight. This box tests a regional hypothesis. ICEYE's [public collection](https://registry.opendata.aws/iceye-opendata/) is a selection of its archive.

The [indexed Table I](https://www.scribd.com/document/1067567930/Vibration-Induced-Micro-Doppler-Estimation-in-Spaceborne-SAR-Images-Using-Doppler-Centroid-Tracking-Across-Azimuth-Sub-Apertures) gives 41.4754 N, 15.601 E for tower P3. [OpenStreetMap contributors](https://nominatim.openstreetmap.org/reverse?lat=41.4754&lon=15.601&format=jsonv2&zoom=15) place that point in Foggia, Puglia. [Esri World Imagery](https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/19/195648/284864) shows farmland there. The paper describes Basilicata. I could not verify the printed digits visually. The location of the controlled trial remains open.

[Crossref](https://api.crossref.org/works/10.1109%2FTAES.2026.3733933), [OpenAlex](https://api.openalex.org/works/https://doi.org/10.1109/TAES.2026.3733933), [Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/TAES.2026.3733933?fields=title,openAccessPdf,url) and [OpenAIRE](https://api.openaire.eu/search/publications?doi=10.1109%2FTAES.2026.3733933&format=json) yielded no second usable article file. Queries to CNR, DataCite, Zenodo and GitHub appear in the evidence file. An unlisted or differently named release could still exist.

</details>

<details>
<summary>How to reproduce the chart check</summary>

The [original ESA poster](https://lps25.esa.int/lps25-presentations/poster/MIcro-Doppler%20InfrAstructure%20Stability%20Assessment%20using%20SAR%20%28MIDAS%29%20-.pdf#page=1) contains separate charts of 1097 by 541 and 1073 by 541 pixels. The time labels run from -2 to 2 s. The Doppler labels span -400 to 400 Hz. The spectrum labels span 0 to 25 Hz and normalized magnitude 0 to 1.

The [evidence file](evidence.json) stores median blue pixel rows for 969 time columns and 968 spectrum columns. It includes the calibration equations and extraction settings. I removed the mean and calculated a Fourier magnitude spectrum. I then compared its interpolated values with the printed spectrum. The correlation was 0.972 inside the frame and 0.976 including the line ends.

The apparent duration is 4.021 s. If 128 equally spaced samples covered this span, their upper sampling limit would be 15.79 Hz. The printed spectrum reaches 25 Hz. The original sample count or interpolation for that plot remains uncertain. Use these curves only to check the printed charts.

</details>
