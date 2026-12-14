# Glasgow Green shaker tests 2 and 3

Checked 14 December 2026. Both passes were over Glasgow on 14 March 2024. The equipment photographs show the other site in Trento.

**The published curves establish a 2 Hz oscillation. They leave the absolute phase, logger polarity and surveyed position unresolved.**

- At 2 Hz, a 125 ms lag gives zero correlation for a sine wave. The paper fitted a lag over the entire phase cycle.
- The public radar images were processed after publication. The published geometry fits reference times 0.60-0.62 s earlier, assuming a common scene centre.
- An earlier plot likely shows Test 2 with reversed polarity. Its fine structure distinguishes this from a simple half-cycle shift.

**What survives alignment.** The printed ground and radar curves reproduce the reported correlations of .89 and .73. Their fitted 2 Hz phases already agree within 1.3°. A constant lag alone cannot explain the remaining waveform error. A different processing window, mixed echoes or a time-scale error could affect the shape.

**Which point moved.** Both image candidates have the expected paired echoes. The moving reflector itself produces a strong central peak. No inspected source locates a separate fixed reflector. One shared 3D position leaves 1.52 m of azimuth error per pass. The close-up in the paper matches Test 9.

**Independent test.** Use the radar metadata to set time order and range sign before comparing waveforms. Report the score with this fixed convention separately from the best fitted lag. The open plots do not establish a common clock.

<details>
<summary>Ground instrument, motion components and satellite geometry</summary>

[IEEE Figs. 7-8 and procedure](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=8) describe the Glasgow TIRA-TV 51140 shaker. The actuator moved a corner reflector vertically. The authors report 20° tilt and alignment opposite the mean acquisition azimuth, facing the satellite. No surveyed heading, height or second fixed reflector position appears in that account. The 20° describes reflector tilt. Motion stayed vertical.

The linear variable differential transformer (LVDT) ran about ten minutes either side of the scheduled pass. The paper reports 50 Hz. The authors differentiated the vertical displacement, cropped around the aperture centre and projected velocity along the changing radar line of sight. The passes were about 54 minutes apart, with different drive amplitudes. They cannot yield simultaneous horizontal and vertical components.

| Measurement | Test 2 | Test 3 |
|---|---:|---:|
| [Vertical peak / RMS displacement](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=10), mm | 3.43 / 2.53 | 1.08 / 0.80 |
| Vertical peak / RMS velocity, mm/s | 48.26 / 31.79 | 16.55 / 10.24 |
| Radial peak / RMS displacement, mm | 2.24 / 1.65 | 0.70 / 0.52 |
| Radial peak / RMS velocity, mm/s | 31.38 / 20.70 | 10.75 / 6.66 |
| Public centre bearing to radar, degrees clockwise from north | 89.07 | 242.60 |
| Toward-radar unit vector, north / east / up | +.012 / +.758 / +.653 | -.349 / -.674 / +.651 |
| Increasing native column, equivalent receding velocity in mm/s | +2.270 | -2.066 |
| Chronological order of centred azimuth FFT bins | Ascending | Descending |

Upward motion is positive toward the radar in Fig. 8c. Increasing range has the opposite sign. The horizontal look changes between passes. The vertical factor stays positive, roughly 0.646 to 0.658 across both processed windows. A constant positive scale error changes amplitude without lowering Pearson correlation.

</details>

<details>
<summary>Published curves, polarity and reproduced errors</summary>

[IEEE IV-C](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=9) maximizes temporal correlation over ±250 ms for these tests. It also selects extraction settings against the ground curve. A fitted delay can absorb a polarity reversal. No per-test lag is printed. A low correlation *after* a full lag search needs another explanation beyond constant phase for a pure tone.

I calibrated the PDF paths against the printed axes. I interpolated the black line at the coloured sample times with no further shift. [Fig. 10](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=12) and [Fig. 11](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=13) give these results.

| Measured from the PDF | Test 2 | Test 3 |
|---|---:|---:|
| Red marker count / mean plotted time, s | 35 / 3.19789 | 33 / 3.93675 |
| Black interior vertices / mean interval, ms | 537 / 10.00 | 587 / 10.00 |
| Black fitted fundamental, Hz | 1.9998 | 2.0001 |
| Black 2 Hz amplitude, mm/s | 29.056 | 9.261 |
| Black / red cosine phase at red mean, degrees | -153.79 / -155.00 | -127.14 / -127.91 |
| Red versus black correlation / RMSE, mm/s | .8905 / 9.35 | .6825 / 5.41 |
| Blue versus black correlation / RMSE, mm/s | .8879 / 9.59 | .7332 / 4.91 |

Blue reproduces the four rounded values in [Table 3](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=11). The plotted phases already agree within 1.3°, yet Test 3 still has substantial residual error. The 10 ms graphical step does not establish the logger rate. Neither alternating set is a simple linear midpoint interpolation. No time origin on these axes establishes UTC.

**Polarity cross-check.** [Suppi et al., Table I and Fig. 2d](https://www.dpi-proceedings.com/index.php/shm2025/article/download/37524/36097#page=5) label a likely Test 2 counterpart as Test 4. Frequency, duration, incidence, slant range and waveform agree. Its date is missing. The 524 orange ground points agree with the negative of the IEEE black trace evaluated 0.59488 s later on its plot. Correlation is .99984 and RMS difference is 0.374 mm/s. On 455 common points the best same-sign local fit gives 3.50 mm/s versus 0.36 after sign reversal. The time-shift invariant phase of harmonic two minus twice the fundamental is +102.91° versus -77.24°. [Suppi Eq. 1](https://www.dpi-proceedings.com/index.php/shm2025/article/download/37524/36097#page=3) prints a plus where [IEEE Eq. 2](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=3) prints a minus. The axis definitions and logger wiring remain unverified. Periodic matches repeat every 0.5 s.

[SHMII Table 1 and Fig. 4.2](https://repository.tugraz.at/publications/marc21/x90s4-dk850/files/shmii_13_142.pdf?download=1#page=4) call the likely IEEE Test 3 counterpart Test 2. Date, satellite and time agree. On 890 raster columns the same sign fits slightly better, 0.82 versus 1.11 mm/s. Overprinted points and free lag limit this check.

</details>

<details>
<summary>Reference times, angle and slant range</summary>

[Umbra 04](https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/task-data/fea10fbd-a600-4134-97ea-a9ab3e82084a/2024-03-14-20-35-52_UMBRA-04/2024-03-14-20-35-52_UMBRA-04.stac.v2.json) and [Umbra 05](https://umbra-open-data-catalog.s3.amazonaws.com/sar-data/task-data/664ca27d-b2c2-486a-b190-0b14ec4c1597/2024-03-14-21-29-26_UMBRA-05/2024-03-14-21-29-26_UMBRA-05.stac.v2.json) use collection starts one second later than Table 2. One second spans exactly two cycles. The public SICD creation times are 6 May 2026. The paper was published 12 January.

| Reference UTC or model result | Test 2 | Test 3 |
|---|---:|---:|
| Paper start / SICD and CPHD start | 20:35:48 / 20:35:49 | 21:29:22 / 21:29:23 |
| Public SICD aperture reference | 20:35:53.0991 | 21:29:27.4684 |
| Catalog midpoint earlier by, s | .7991 | .7684 |
| Processed interval midpoint earlier by, s | .0218 | .0205 |
| Time before public reference consistent with paper geometry, s | .5604-.6228 | .5963-.6728 |

The last row uses the public orbit polynomial, the same scene reference point and nearest rounding of Table 2. A common earlier time by 0.5963-0.6228 s fits both rows. The 715797.72 m range in Suppi gives 0.61555 s earlier and 49.36384° in Test 2. The same assumed offset would leave an ideal 2 Hz correlation of .118. This is a sensitivity calculation. Different scene centres, reference conventions or orbits could produce other offsets. No inspected record ties that offset to the transducer.

[IEEE Eq. 6](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=7) uses window centres. Labelling a window by its edge introduces 120 or 140 ms. For a 2 Hz cosine those give correlations .063 and -.187. Averaging velocity over those windows can also reduce amplitude. Differentiation changes the phase of sinusoidal displacement by 90°. A single 20 ms logging interval alone still gives .969.

</details>

<details>
<summary>Reflector locations and image checks</summary>

Fig. 7b marks a site at 55.84379°, -4.23634°. Its enlarged radar inset matches **Test 9** among the four candidate Glasgow chips. After image registration, excluding 13 central rows, the background correlations for Tests 2, 3, 8 and 9 are -.005, .002, -.006 and .204. All four Test 9 quadrants are positive (.180-.230). Its excluded central row gives .723. The authors did not identify this pass in the caption.

For Tests 2 and 3, the candidate pixels are [13575, 15653] and [13002, 15513] in zero-based native row and column. [NGA's PFA equations](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/geometry/point_projection.py#L197-L216) put them 9.67 and 23.00 m from the caption coordinates at scene height. Raising the assumed height 1 m changes inferred east by -0.86 and +0.91 m. Fitting one common 3D point still leaves about 1.52 m azimuth error in each image. This cannot establish a sub-metre survey. Reorientation and separate setups remain possible.

[Paired-echo theory, Eqs. 9-10](https://pure.strath.ac.uk/ws/portalfiles/portal/287447534/Rollo-etal-2025-Advances-in-micro-doppler-processing-in-synthetic-aperture-radar.pdf#page=7) predicts first side peaks 13.59 and 14.93 columns from the centre. The magnitude images show -13 and +14 around a split central peak in Test 2, and ±15 in Test 3. The central return is expected even from an oscillating reflector. Another stationary contribution within that same cell cannot be separated by this check. A 2π range cycle is 15.43 mm. Both published peak displacements are below its half-cycle. Simple phase wrapping of the isolated oscillation is unlikely. Mixing with static clutter can still alter apparent phase.

</details>

<details>
<summary>Public sources, files and search limits</summary>

[Lotti's thesis, Chapter 6](https://iris.unitn.it/bitstream/11572/491650/1/PhD_thesis_IRIS_def.pdf#page=131) repeats the protocol. [EWSHM §2.1](https://strathprints.strath.ac.uk/97090/1/Vattulainen-etal-eJNDT-2026-Experimental-validation-of-spaceborne-SAR.pdf#page=3) lists a different sensor and interval for the 31.38 mm/s case. Neither supplies an absolute timestamp for a ground sample.

I found no raw logger file, channel calibration, clock trigger, fitted lag list, surveyed phase centre or fixed-reference coordinates in the inspected material. DataCite returned unrelated datasets. Indexed GitHub README matches led to a third-party bibliography. [Strathprints](https://strathprints.strath.ac.uk/95237/) linked the paper. IEEE's media response was empty, Pure and DICAM returned 403, and the IRIS record pages returned 503. I checked the archived thesis PDF directly. The exact Zenodo DOI query timed out. These checks cannot exclude unindexed or restricted material.

[Measurements and source URLs](evidence.json) include PDF hashes, the four chip origins, radar objects, registration details, geometry, fits and public lookup outcomes. The image checks used intensities only. No radar waveform reconstruction entered these measurements.

</details>
