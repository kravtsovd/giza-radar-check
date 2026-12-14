# What time means in Equation 22

**The paper defines time from the start of radar acquisition.** It gives no rule for assigning that time to a depth row. A plausible Fourier calculation gives 0.929 m from the printed inputs. It does not establish a measured travel time.

The strongest new clue comes from [Biondi and coauthors in 2020, p. 11](https://arxiv.org/abs/2012.03899v1). Their earlier matrix put a frequency where the Giza paper now puts a spatial wave number. Three author source packages preserve the same unusual sequence of equation labels.

**When can a row mean seconds?** A calibrated frequency sweep can produce a delay axis. A series of surface positions sampled over time produces a frequency axis. The missing step is a demonstration of which frequencies carry the phase of a mechanical return.

This check uses the [original 46-page article, pp. 14-16](https://doi.org/10.3390/rs14205231). The journal [retracted it on 10 August 2026](https://www.mdpi.com/2072-4292/18/16/2679). The analysis below tests the equations independently of that notice. Checked 14 December 2026.

<details>
<summary>How the printed expression changed between 2020 and 2024</summary>

[Source records, equations and arithmetic](evidence.json). [Original 46-page PDF, pp. 14-16](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872#page=14).

In the [2020 electromagnetic simulation, pp. 7-11](https://arxiv.org/pdf/2012.03899v1#page=7), the transmitter changes frequency in steps. Equations 28-29 contain a carrier phase with frequency times time. Equation 30 adds an elevation factor. The visible matrix repeats f₁ in both displayed exponential columns. Equations 31-32 give a forward model and a generalized inverse.

The authors explicitly distinguish two scales. Equation 33 gives λR/(2A) for multiple spatial baselines. Equation 34 gives c/(2B) for a frequency sweep. Their [500 MHz example on p. 13](https://arxiv.org/pdf/2012.03899v1#page=13) yields about 30 cm in a simulation. This is a numerical example for electromagnetic waves.

The internal LaTeX labels give stronger evidence than a similar drawing. These are line numbers in the original archives, including blank lines.

| Archive | Member | Matrix, model, inverse labels by line | Factor in the exponential |
|---|---|---|---|
| [2020, orbital angular momentum](https://arxiv.org/src/2012.03899v1) | manuscriptv13.tex | 486, 495, 499 | f₁ t zⱼ |
| [2022, Vesuvius](https://arxiv.org/src/2206.09200v1) | templateArxiv.tex | 213, 222, 227 | k_z,i t zⱼ |
| [2022, Khufu](https://arxiv.org/src/2208.00811v1) | templateArxiv.tex | 453, 462, 466 | k_z,i t zⱼ |

All three use `Eq_31`, `Eq_35`, `Eq_34` in that order. The coefficient changes while t stays. This supports reuse of a template. The authors' intent and their software cannot be read from those labels.

The [Giza paper, p. 9](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872#page=9) defines t between zero and T. Equation 1 separately contains the radar round-trip time 2R/c. On p. 14, k counts looks. Equations 19-21 move from an oscillator in time to k complex samples. Equation 22 assigns elevations to z and baselines to the other index. The t has no subscript, unit conversion or sampling instruction there.

The [Vesuvius journal paper, p. 7, Eq. 10](https://strathprints.strath.ac.uk/81781/1/Biondi_RS_2022_Scanning_inside_volcanoes_with_synthetic_aperture_radar_echography.pdf#page=7) and [international application, PDF pp. 15-18](https://patentimages.storage.googleapis.com/54/5e/77/ca7edecc04c7d2/WO2024008365A1.pdf#page=15) retain that ambiguity. The application calls the baseline spatial on PDF p. 8. Blocks 7-11 take complex shifts through a discrete Fourier transform and then geocode the image. They omit a numerical row-to-delay mapping.

</details>

<details>
<summary>How to recover the scale using the acquisition clock</summary>

Let xₙ = B⊥,ₙ / sin θ in metres. Hold slant range R constant. Let λ be the chosen sound wavelength. Then K_z,ₙ = 4πxₙ/(λR) is in radians per metre. K_z,ₙ z is already an angle for z in metres. Multiplication by t in seconds leaves an extra time unit. A leading 2π would require a coefficient expressed in cycles.

**A consistent reconstruction** uses one measurement per row and one trial depth per column. This follows the matrix size declared in the text. The printed array shows the opposite orientation. The unknown depth profile must also be a column for the stated multiplication.

```text
x_n = x_0 + U (t_n - t_0)
A[n,j] = exp(+i 4 pi x_n z_j / (lambda R))
f_fit(z) = 2 U z / (lambda R)                           Hz
z_j = (j-j0) lambda R / (2 U F dt)                     m
```

Here U is the signed rate of the projected baseline. The phase from x₀ can enter a complex amplitude. The time multiplier survives if the coefficient becomes 2U/(λR) in cycles per metre per second. That replaces the printed spatial wave number with a rate. Using a cumulative baseline and multiplying by elapsed time again counts time twice.

For N uniformly timed samples, dt is their separation. F is the transform length and j₀ the zero bin. The periodic interval is N dt. The first and last sample centers span (N−1) dt. For F = N, a rectangular aperture and A = |U| N dt, the bin magnitude is λR/(2A). Increasing F by zero padding changes the grid without improving resolution. A general matrix inverse need not equal a scaled Fourier adjoint.

The [journal charts on p. 8](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872#page=8) run from 0 to 12 seconds. Assume 12 s is the transform interval. Substitute 7,000 m/s for U, 650,000 m for R and 0.24 m for λ. This gives 84 km, 11.142857 m/Hz and 0.928571 m for the first 1/12 Hz bin. Equating projected speed with orbital speed is an extra assumption. Table 1 instead lists 15 s. The same calculation over 15 s gives 0.742857 m.

| Inputs from the papers | Frequency used | Aperture used | Calculated scale |
|---|---:|---:|---:|
| [Khufu preprint p. 11](https://arxiv.org/pdf/2208.00811v1#page=11) and journal prose | 12,500 Hz | 42 km | 3.714286 m |
| Change only the frequency | 25,000 Hz | 42 km | 1.857143 m |
| Change only the aperture | 12,500 Hz | 84 km | 1.857143 m |
| [Journal p. 16, numbers in the calculation](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-14-05231/article_deploy/remotesensing-14-05231.pdf?version=1666593872#page=16) | 25,000 Hz | 84 km | 0.928571 m |
| [International application, PDF p. 17](https://patentimages.storage.googleapis.com/54/5e/77/ca7edecc04c7d2/WO2024008365A1.pdf#page=17) | 22,000 Hz | 75 km | 1.300000 m |

The first four rows use 6,000 m/s. The last uses 6,600 m/s. The journal prints approximately 0.92 m. Page 14 mentions longitudinal motion near twice the transverse frequency. This could motivate a factor of two. The preprint already gives that argument and still uses 12,500 Hz. Neither source assigns 25,000 Hz to a measured longitudinal mode. The 12-second chart likewise cannot establish the span of the actual look centers.

</details>

<details>
<summary>What a measured delay would require</summary>

The [2022 IGARSS paper, pp. 2-3, Eqs. 2-5](https://strathprints.strath.ac.uk/82820/1/Fiscante_etal_IGARSS_2022_Towards_3D_synthetic_aperture_radar_echography.pdf#page=2) offers a different starting point. It gives v/(2B_D) and a frequency-indexed matrix. The printed exponential lacks both an imaginary unit and the conversion from metres to seconds. Its 1 kHz sweep and 2,000 km/h imply 0.27778 m under that formula. The account also mentions about 2 kHz of stepped shift and a 24 kHz full band. Figure 5 labels its vertical axis in pixels.

A possible completion uses a coherent frequency response. Adopt the positive phase convention in the printed matrix. Let q equal 1 for a direct path or 2 for a vertical reflection. Assume uniform speed v and known phase reference.

```text
f_n   = f_0 + n df                                   Hz
A[n,j] = exp(+i 2 pi f_n tau_j)
tau_j = (j-j0)/(F df) modulo 1/df                     s
z_j   = v tau_j / q                                   m
```

A reversed phase convention reverses the delay axis. A fixed starting frequency contributes a constant phase per depth. **The rule (j−j₀) T/F requires df = 1/T.** That holds for contiguous Fourier frequencies of a T-second record. Transforming an ordinary displacement record and then undoing that transform simply recovers the record. A travel time requires a physical reference or a model that identifies the source.

A geometric calculation can mimic this expression exactly. Put f_ref = v/λ and f_eff,ₙ = 2 f_ref xₙ/(qR). Substituting τ = qz/v recovers the geometric phase above. At 25 kHz and 84 km this gives a two-way effective span of 3,230.77 Hz. The implied first delay is 309.524 microseconds, equal to twice 0.928571 m divided by 6,000 m/s. Calling the full 25 kHz a two-way sound sweep would instead yield 0.12 m. Relabeling a geometric coordinate cannot identify an observed echo.

A single oscillation illustrates the ambiguity. If the complex amplitude a is unknown, a different delay can produce exactly the same samples.

```text
Y(t) = a exp(i 2 pi f (t - tau))
a_new = a exp(i 2 pi f (tau_new - tau))
```

A standing-wave explanation also needs boundary conditions, a mode order and a path length. An [independent frequency-sweep example, Eq. 13 and Figs. 16-17](https://www.mdpi.com/2813-477x/4/1/6) shows how known distances and measured peak times constrain a clock offset.

</details>

<details>
<summary>What the authors actually say about the two clocks</summary>

- [Biondi et al., 2019, pp. 7-9](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-11-01637/article_deploy/remotesensing-11-01637.pdf#page=7) explicitly divide 12 seconds by 200 temporal looks. The result is 0.06 s between observations of ships. Their half-sampling rule gives 8.33 Hz for a real component at that interval. The text reports about 33 Hz. Interpolation cannot supply missing independent samples.
- [River measurements, 2020, PDF p. 2 Eq. 1 and p. 4 Eqs. 6-8](https://pure.strath.ac.uk/ws/portalfiles/portal/100055392/Biondi_etal_IEEE_JSTAEORS_2020_Measurements_of_surface_river_doppler_velocities.pdf#page=2) use B/V as a time in a radar phase difference. This measures line-of-sight speed. [Livorno, 2022, slides 8-13](https://corradomalangaexperience.com/wp-content/uploads/KHUFU-LIVORNO-2022-low.pdf#page=10) describes N measurements using part of an orbital arc. Neither identifies N with the number of vertical output rows.
- [Malanga, 2022, 560-609 s](https://www.youtube.com/watch?v=_Cz1I1nm5cY&t=560s) reports trying several frequencies including 4.32 Hz. [Biondi, 2025, 1328-1386 s](https://www.youtube.com/watch?v=KgB7j9YVF74&t=1328s) relates his acoustic bandwidth to half the Spotlight Doppler band. [At 1438-1523 s](https://www.youtube.com/watch?v=KgB7j9YVF74&t=1438s), he distinguishes 10-15 s of acquisition from 5-7 s of listening. These statements do not identify a measured 25 kHz mechanical reference.
- [Biondi at Spoleto, 5585-5664 s](https://www.youtube.com/watch?v=UrC0mrWFVo4&t=5585s) likens radar bursts to the source in reflection seismology. [Malanga, 8462-8540 s](https://www.youtube.com/watch?v=UrC0mrWFVo4&t=8462s) says frequency times time should be dimensionless. He then uses distance divided by speed. He mentions 4,000 m/s in granite and a point 30 m away. These numbers imply **7.5 ms one way or 15 ms round trip**. He asks for the contribution at that distance. He gives no measured row or phase slope. [The 88 and 8 counts that follow](https://www.youtube.com/watch?v=UrC0mrWFVo4&t=8540s) describe harmonics used to redraw a curve.
- [Biondi, March 2026, 6948-7143 s](https://www.youtube.com/watch?v=fszqQaODIcs&t=6948s) answers a direct question about distinguishing 10 m from 500 m. He describes a surface time series, a Fourier spectrum and about ten seconds of observations. [The Italian interview, 4368-4415 s](https://www.youtube.com/watch?v=UlNtCrDEAFs&t=4368s) identifies a history of Doppler centroid estimates. Neither supplies a frequency-by-frequency calibration of a mechanical response.

These are targeted readings of timed captions. The Spoleto slide sequence was checked at preview resolution. The [publisher transcript](https://transcription.spreaker.com/starship/3906d9c3-f421-481d-b298-143217e2471b/3906d9c3-f421-481d-b298-143217e2471b.vtt) also supports the Cosmic Summit passages. No fresh independent audio transcription was used.

</details>

<details>
<summary>What code and tests are public</summary>

I found no author executable or worked chain from complex Giza measurements to a specified delay bin in the materials checked. The [HarmonicSAR papers page](https://www.harmonicsar.com/Scientific_Papers.html) links publications. The three TeX packages contain no inversion script. The [Vesuvius article, p. 22](https://strathprints.strath.ac.uk/81781/1/Biondi_RS_2022_Scanning_inside_volcanoes_with_synthetic_aperture_radar_echography.pdf#page=22) mentions custom software. [Biondi, 863-974 s](https://www.youtube.com/watch?v=SjJTRVgr9Mw&t=863s) discusses a desktop application. The [Khefren sound file](https://www.harmonicsar.com/HarmonicSAR/Sound_1.wav) specifies 1,189 samples/s for playback. Its header does not calibrate a vertical row.

[Seyfzadeh's public explanation, reply 6 and follow-up 2](https://www.accadradinuovo.com/Lab/giza_sar/sette_filtri/package_en.zip) explicitly adds an elapsed-time divisor. He treats time as cumulative and perpendicular baseline as incremental. If both times are equal and each increment is constant, they cancel and later rows repeat at constant geometry. Other interpretations require the two clocks and the zero-time rule. [At 4894-4955 s](https://www.youtube.com/watch?v=SjJTRVgr9Mw&t=4894s), he describes a wavelength calibrated at a known site. This is an independent solution.

The [existing implementation review](https://github.com/teoAmico/ResonarSat/blob/3af02ffb6798c7602575f576fdb7d2d4f0c75e92/docs/IMPLEMENTATION-VERIFICATION.md#L287-L355) is in ResonarSat. Its [C implementation](https://github.com/teoAmico/ResonarSat/blob/3af02ffb6798c7602575f576fdb7d2d4f0c75e92/src/core/tomo.c#L312-L355) uses angular spatial phase by default. [Python](https://github.com/simossss/sar-tomography-reproduction/blob/c34bd03c07422ea4130ee51504ba576628d2dbfa/scripts/run_tomo.py#L128-L131) and [CUDA](https://github.com/not-JASH/sar-doppler-tomography/blob/8fa3f5fdbafdad76b6978fd45e97bcbce37d8711/cuda/src/sar_tomo_kernels.cu#L42-L65) examples also multiply a supplied wave number by depth. [Another independent project](https://github.com/mfwarren/Pyramid/blob/b65e87ede6e8b94b1c54304f81016e2bf2f7b7ca/biondi_core.py#L230-L258) tests three path models. The code review was static.

The [archived Giza review](https://web.archive.org/web/20251004064313/https://www.mdpi.com/2072-4292/14/20/5231/review_report) includes a question about the vertical direction. Linked author replies returned HTTP 403. The [Malta register](https://ips.gov.mt/NR/patent/PT4451) also returned 403. Direct Zenodo searches timed out. These limits prevent a universal absence claim.

A decisive example would give the complex input, look times, signed baselines, frequency grid, phase reference, depth datum and a known path. One row traced through that example would test the missing conversion.

</details>

