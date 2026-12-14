# Duck buoy audit

I checked the records on 14 December 2026. The axes and time conversion agree with the archive. The projection errors are small. The [fixed test](https://github.com/kravtsovd/giza-radar-check/issues/41) did not identify the buoy history. The [added point check](https://github.com/kravtsovd/giza-radar-check/issues/41#issuecomment-7695311630) shows that a sufficiently strong point can pass. The physical buoy's radar return and its absolute sample timing remain unmeasured.

The strongest alternative is a weak, changing return spread across the sea image. In September, shifting the ground clock by just 0.10 s moves 27-29 of 60 predicted centers outside the original windows. In July it moves none. This sensitivity differs by date.

<details open>
<summary>Three records, one clock per record</summary>

| Quantity | 1 Sep 2023 | 11 May 2023 | 23 Jul 2023 |
|---|---:|---:|---:|
| Look side | Left | Left | Right |
| Ground readings in collection | 24 | 25 | 21 |
| Processing times from start, s | .0022-18.3143 | .0024-19.6623 | .0021-16.2639 |
| First and last look centers, s | .718-17.599 | .770-18.894 | .637-15.629 |
| Full look width at center frequency, s | .559 | .602 | .496 |
| Largest time span across range frequencies, s | .403 | .378 | .356 |
| Azimuth shift per m/s away, m | +91.11 | +97.84 | -80.77 |
| GPS positions apart, m | 2.55 | 1.11 | 1.33 |
| Largest range / azimuth model difference, m | .046 / .507 | .006 / .106 | .015 / .255 |
| Median within-look azimuth spread, m | 11.90 | 4.23 | 1.12 |
| Real timing rivals beaten, whole / held | 0 / 0 | 0 / 9 | 4 / 1 |
| With 10 times background voltage, whole / held | 0 / 0 | 0 / 5 | 4 / 2 |
| With 100 times background voltage, whole / held | 32 / 32 | 32 / 32 | 32 / 32 |

Held means the lower score after fitting on each half and testing on the other. Each timing comparison has 32 alternatives. The modeled point alone beats all 32 in every comparison. Grid positions, score order, timestamps, checksums and exact public links are in [the numerical record](evidence.json).

</details>

<details>
<summary>Ground axes, sample times and source boundaries</summary>

[CDIP's English axis key](https://cdip.ucsd.edu/m/products/xyz/) gives positive north and west. Its [archived format, p. 1](https://www.nodc.noaa.gov/archive/arc0056/0104062/1.1/data/0-data/Format_Documentation/cdip_xy_format.pdf#page=1) specifies magnetic north. The [MkIII manual, p. 34](https://cdip.ucsd.edu/documents/index/gauge_docs/mk3.pdf#page=34) confirms positive upward motion. The [deployment attributes](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.das) describe magnetic correction for the wave directions. They list no extra processing for the three raw displacements. The sensor is a Datawell DWR-M3.

For declination D = -11.01 degrees, true north equals X cos D + Y sin D. True east equals X sin D - Y cos D. Z stays up. The code matches this rotation. As a sign check, I estimated incoming wave directions from horizontal motion in quadrature with heave. At 0.07-0.14 Hz the corrected bearings are 62.2, 68.3 and 94.8 degrees. The neighboring half-hour peak directions are 74.8/49.5, 67.8/63.5 and 94.5/101.5 degrees. Their frequency and time windows differ. This only checks broad consistency.

The [constants](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzStartTime,xyzSampleRate,xyzFilterDelay,metaDeployLatitude,metaDeployLongitude,metaDeclination) and attributes specify UTC seconds as `1659715200 + index * 25/32 - 133.3`. The first index is zero. The [MkIII specifications, p. 40](https://cdip.ucsd.edu/documents/index/gauge_docs/mk3.pdf#page=40) separate the filter delay from a 5.5 s radio buffer delay. The latter excludes logger files. The archive equation gives no basis for subtracting it again.

The [September source index](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzSourceIndex%5B43284736:1:43285760%5D) changes at 43,285,418. Six checked transitions occur at half-hour index times 2,304 plus 170. The computed time is 0.4875 s before each half-hour boundary, within one 0.78125 s sample. This does not prove a clock bias. Using the binary expansion of the file's single-precision rate would add 0.756, 0.539 and 0.679 s. The code correctly uses the nominal rate. The first ground samples fall 0.1402, 0.7407 and 0.1436 s after image start.

All extended ground records have primary flag 2, meaning unevaluated, and secondary flag 0. Each GPS status is 3. The archive warns that a fresh fix can still be wrong. The [manufacturer's manual](https://datawell.nl/support/manuals/datawell_manual_dwr-mk3_dwr-g/) discusses GPS clock synchronization and fallback to the internal clock. There is no pulse-by-pulse time certification in these records. The inconsistent May phase-history timestamp is outside this image-only analysis.

</details>

<details>
<summary>Independent image clock, projection and window checks</summary>

The three [Capella](https://support.capellaspace.com/how-do-i-access-capellas-open-data) headers specify one uncompressed image, signed complex integer pairs, and an image offset of 1,089 bytes. I checked the dimensions and all 27 starting byte offsets. Both transform signs are -1. The image-to-spectrum operation is a [forward FFT](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/processing/sicd/fft_base.py#L198-L242). The [polar grid](https://github.com/ngageoint/MATLAB_SAR/blob/63f0401726840e82dadb7fdf937c7ec5603e70c5/Processing/IFP/PFA/pfa_inv_mem.m#L43-L87) uses total radial frequency. All three headers mark space-time deskew inactive. Native range samples remain in rows.

Write r and s for radial and azimuth spatial frequencies. At angle θ(t), s = r tan θ. For motion x(t), y(t), let V = r x' + s y'. The apparent coordinates are

`(x, y) + (-s, r) V / ((r² + s²) θ')`.

This follows by differentiating the phase in cycles, r x + s y. It keeps the sign of θ'. Positive range rate moves toward smaller columns in July. Reversing the trajectory also reverses its velocity. The scripts implement both signs correctly.

I projected the orbit onto the image plane along the [focus normal](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/io/complex/sicd_elements/PFA.py#L187-L228). Across 180 centers, the angle discrepancies correspond to less than 26 microseconds. This checks consistency inside the product. It cannot establish an independent UTC reference. The processed times lie about 2 ms later than the raw collection endpoints. Every sampled point of the retained bands lies within the processing interval.

I also solved the [range and range-rate equations](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/geometry/point_projection.py#L198-L216) from orbital and ground coordinates. For scale F(θ), use u = ΔR/F and v = (ΔR'/θ' - F' u)/F. Rotate (u,v) by θ into image coordinates. This includes the scale derivative and the off-center position. The static GPS solutions reproduce the stored projections within 0.0033 m. For the moving target the table reports the largest differences including the static drift across looks. They are small relative to the ±1.5 m by ±12 m scoring window.

The position offsets and windows fit inside the background rectangle throughout the search. Including the grid margins, the maximum dimensions from the origin are 32.12 m and 297.72 m. The available half-widths are 40 and 500 m. The inverse transform samples azimuth at about 0.612 m. Its ideal stationary Hann response is about 3.65 m wide at half power. The 72 square metre scoring area therefore covers roughly 60-68 such two-dimensional response areas. These are geometric ratios, with no assumption of independent samples.

</details>

<details>
<summary>Geolocation and water level</summary>

The two fixes do not determine the instantaneous buoy position. Their projected differences reach 1.06 m in range and 1.38 m in azimuth. Each header lists 1 m platform-position components and a 3 m range bias parameter. These describe an error model. They cannot bound the actual error for an individual scene. The [NASA assessment, pp. 36-40](https://ntrs.nasa.gov/api/citations/20250006492/downloads/CSDA%20Capella%20Quality%20Assessment%20SME_final.pdf#page=36) found average spotlight errors near 2 m at Rosamond and occasional larger errors. Those tests used other ground targets.

The [Duck tide gauge](https://tidesandcurrents.noaa.gov/datums.html?id=8651370) lies about 3.4 km away. I interpolated its six-minute observations at mid-pass for [September](https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date=20230901%2001:24&range=1&station=8651370&product=water_level&datum=NAVD&time_zone=gmt&units=metric&format=json), [May](https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date=20230511%2017:48&range=1&station=8651370&product=water_level&datum=NAVD&time_zone=gmt&units=metric&format=json) and [July](https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date=20230723%2003:12&range=1&station=8651370&product=water_level&datum=NAVD&time_zone=gmt&units=metric&format=json). Heights were 1.179, 0.189 and 0.532 m above NAVD88. [GEOID18](https://geodesy.noaa.gov/api/geoid/ght?lat=36.1994&lon=-75.71484) gives -38.868 m at the buoy. It uses [NAD83](https://geodesy.noaa.gov/GEOID/GEOID18/computation.html). I removed the vertical component of the [NOAA frame translations](https://geodesy.noaa.gov/CORS/news/mycs2/mycs2.shtml) at 2010.0 to estimate the scale of the difference. This approximation omits rates, rotation, scale and station motion.

Relative to the assumed scene-center height, water level would move the range origin by about -1.26, -0.38 and -0.49 m. The ±12 m search covers these offsets. These are rough scale checks, without a local wave or antenna height survey. The September fitted offset of +12 m has the opposite sign. Its early and late estimates differ by 7 m in range and 38 m in azimuth. Fourteen of 33 timing candidates hit a search boundary. The GPS-only result beat 25 shifts before the position search and zero after it.

</details>

<details>
<summary>What could hide the return</summary>

The measured sea displacement is sampled every 0.78125 s. A short radar look spans about half a second. I replaced the cubic interpolation by a sinc interpolator with a Lanczos window extending 42 samples each way. The predicted centers then leave the original windows 10, 2 and 0 times on the three dates. No new image scores were fitted. A hypothetical ±0.4875 s clock shift moves 49-53, 39-42 and 11-12 centers outside. There is no evidence for applying that adjustment.

For each look I evaluated the motion gradient across 17 range and 21 azimuth frequencies. I used squared Hann weights in azimuth and uniform range with half-weight endpoints. The average geometric fractions inside the window are 69%, 92% and nearly 100%. In September, 17 of 60 looks fall below half coverage. These fractions describe predicted locations in the aperture. They are not measured energy capture. Coherent interference, the size of the buoy and the change in its orientation can modify the response.

The published reference power sits 11.41, 2.52 and 1.77 dB above the header noise estimate. Applying the [SICD point calibration](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/io/complex/sicd_elements/Radiometric.py#L75-L97) to an ideal stationary peak gives useful scale. At ten times the background RMS amplitude the equivalents are 1.33, 0.134 and 0.067 square metres. At 100 times they become 133, 13.4 and 6.75 square metres. The moving buoy's radar cross section is unknown. Two tested amplitudes do not establish a detection threshold.

The real whole-record score falls as mean absolute azimuth excursion rises. The descriptive correlations among 33 histories are -.40, -.29 and -.49. A common per-look background subtracts the same term from each log score. It does not remove spatial changes in sea brightness along different tracks. Static beat the true record on all three dates. None of these observations uniquely identifies a physical cause.

</details>

## Next test

First measure the image offset using independent surveyed landmarks. Use contemporaneous buoy positions and a verified sampling clock where available. Freeze those choices before inspecting the buoy response.

Compare each of the 33 paths with its predicted two-dimensional moving-point response across frequency. Integrate power over short blocks to allow the scattering phase to change. Weight the search with the predicted spatial spread and normalize every template to equal energy. Apply the same clock tolerance and position uncertainty to every path. Repeat on nearby open sea and on injected targets across a range of strengths. Require the actual path to beat both shifted paths and displaced control windows on held data. An independent instrumented pass with a calibrated reflector would distinguish an inadequate signal from a timing error most directly.

<details>
<summary>Provenance and scope</summary>

Data were provided by the [Coastal Data Information Program](https://cdip.ucsd.edu/a/documents/terms.html), Scripps Institution of Oceanography, UC San Diego, and [Capella Open Data](https://support.capellaspace.com/how-do-i-access-capellas-open-data). I used the source programs, available metadata, small ground records and the reported scores. No raw radar pixels were opened. The area resampling and reported Fourier residuals were inspected in the code. I did not repeat the radar transforms.

The recorded SHA-256 hashes match the source record and its input index. The inspected working copy lacked the default index location. Supply the matching index with `--index` for a replay. The old manufacturer link for the combined MkIII and WR-SG manual returns 404. The live CDIP-hosted MkIII manual and current [manufacturer listing](https://datawell.nl/support/manuals/) are linked above.

</details>
