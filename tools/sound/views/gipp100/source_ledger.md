# Satellite radar over Khufu during the acoustic campaigns

Public catalogues confirm 15 passes over Khufu in the two study windows. Anonymous download tests yielded zero complex samples. Public ESA orbits locate the nine Sentinel-1 passes. No published shot time ties a pass to a source sweep.

- **Access.** Nine Sentinel-1 burst files and their nine annotations redirected to sign-in. Twelve NISAR products also redirected to sign-in.
- **Time.** The Sentinel-1 estimates for 10 and 16 November 2025 are 15:56:00.39 and 15:57:03.00 UTC. The closest estimates to the November 2026 ministry report fall on 18 and 24 November. Both are around 17:56 Cairo time.
- **View.** Sentinel-1 looked at Khufu from the west-southwest. The satellite was about 851 km away, at 36.90° from vertical.
- **Frequency.** A single Sentinel-1 target contributes about 0.143 s to the image. Its ideal frequency separation is about 7 Hz. The NISAR design gives about 2 s and 0.5 Hz.

<details>
<summary>Campaign timing and the public record</summary>

TUM puts its 2025 field campaign on 9-17 November. The GFZ equipment record gives 27 October-18 November. Two of the four Sentinel-1 passes fall within both windows. BR describes nighttime work on the November 2026 trip. The source sound in the BR recording starts at about 20:53 into the program. The clip supplies no field date or UTC time. The Egyptian ministry's November notice supplies no shot clock. [TUM field account](https://www.mae.ed.tum.de/en/zfp/news/#c13658) · [GFZ register](https://gipp.gfz.de/projects/view/848) · [Bayern 2 recording](https://www.br.de/radio/bayern2/sendungen/iq-wissenschaft-und-forschung/iq-exklusiv-nachts-auf-der-cheops-pyramide-das-raetsel-um-den-hohlraum-100.html) · [Egyptian ministry](https://mota.gov.eg/ar/الأخبار-2-1-1/مشروع-scanpyramids-يواصل-أبحاثه-العلمية-بهرم-خوفو-باستخدام-تقنيات-صوتية-متطورة-لدراسة-الفراغ-الكبير-أعلى-البهو-العظيم/)

In November 2026 the closest Sentinel-1 passes to the 22 November report were 18 and 24 November at **15:56:15.31 and 15:56:02.18 UTC**. Nearby NISAR *scene* times were 17 November **16:42:21-58 UTC** and 26 November **03:16:18-51 UTC**. The other NISAR dates were 2, 5, 14 and 29 November. The NASA bounds describe full scenes. Their point-specific clocks remain unverified. [ASF public search parameters](https://docs.asf.alaska.edu/api/keywords/) · [Public scene query and results](access.json) · [22 November reporting](https://www.shorouknews.com/news/view.aspx?cdate=22112026&id=5344d915-9e47-4c8e-90ef-66ea64847719)

</details>

<details>
<summary>All nine Sentinel-1 times and how to reproduce them</summary>

| Date | Satellite | Modelled zero-Doppler UTC | Orbit source |
|---|---|---|---|
| 2025-10-29 | S1C | 15:56:00.71 | Precise |
| 2025-11-04 | S1A | 15:57:03.71 | Precise |
| 2025-11-10 | S1C | 15:56:00.39 | Precise |
| 2025-11-16 | S1A | 15:57:03.00 | Precise |
| 2026-11-06 | S1D | 15:56:15.82 | Precise |
| 2026-11-12 | S1C | 15:56:02.39 | Precise |
| 2026-11-18 | S1D | 15:56:15.31 | Precise |
| 2026-11-24 | S1C | 15:56:02.18 | Restituted |
| 2026-11-30 | S1D | 15:56:14.77 | Restituted |

The calculation interpolates official positions and velocities in an Earth-fixed frame. It solves `(satellite position - target position) · satellite velocity = 0`. At that time the target's geometric range has no first-order change. The target is a fixed WGS 84 point at a nominal ellipsoidal height of 75 m. Testing 0 m and 225 m changes the time by at most 0.044 ms over this set. Changing the target along track matters more. A 230 m shift along track would change the estimate by about 34 ms. Orbit type, processing corrections and the choice of target also matter. The decimal places describe the model output. [ESA orbit archive](https://step.esa.int/auxdata/orbits/Sentinel-1/) · [Copernicus POD handbook, orbit format](https://sentiwiki.copernicus.eu/__attachments/1673407/GMV-CPOD3-PH-0001-v1.11-Copernicus-POD-Product-Handbook.pdf#page=31) · [ESA processing and timing corrections](https://sentiwiki.copernicus.eu/web/s1-processing)

All nine centre estimates fall within the wider ASF burst interval. All fall **0.449-0.452 s after** the Copernicus `ContentDate.End` field. The centre estimates are roughly 2.51 s after Copernicus `AzimuthTime`. These fields cannot be used interchangeably. The focused zero-Doppler time can differ from the time of the echoes. TOPS steering of ±0.6° gives an illustrative offset scale of **±1.31 s** at these orbital speeds. The value describes nominal steering geometry. The actual offset and the pulse record require the beam and timing annotation for that burst. [Original TOPS processing study, Fig. 2 and Table I](https://elib.dlr.de/100050/1/07390052.pdf#page=3) · [Exact comparison](zero-doppler.csv)

All nine passes were right-looking on ascending relative orbit 58. The near-centre incidence range is **36.891-36.900°** from the ellipsoid normal. Slant range is **850.817-850.906 km**, or **5.6760-5.6766 ms** round trip. From the ground, the satellite lies at azimuth **259.470-259.472°** clockwise from north. The line-of-sight unit vector is about **(-0.590, -0.110, +0.800)** in east, north and up. Phase responds to displacement projected on this vector. The slopes of pyramid faces and radar layover can change the actual surfaces mixed into each cell. [Orbit vectors and direct URLs](orbit-anchors.json) · [Full geometry](orbit-geometry.json)

Run `python3 tools/sound/views/gipp100/public_orbit.py` with the bundled orbit extracts. `--fetch` refreshes the ESA files using the prior Copernicus inventory. The successful orbit fetch used 4,612,818 bytes. Run `python3 tools/sound/views/gipp100/vibration_limits.py` to reproduce the calculations below. Both recorded outputs are included. [Orbit code](public_orbit.py) · [Vibration code](vibration_limits.py) · [Numeric results](vibration-limits.json)

</details>

<details>
<summary>Exact download tests and catalogue scope</summary>

- **Sentinel-1 at ASF.** Anonymous point searches returned eight and ten burst entries. There are two polarizations per pass. All nine VV TIFFs and all nine associated XMLs returned HTTP 307 to `auth.asf.alaska.edu`. The test requested only bytes 0-31 and disabled redirects. ASF requires an Earthdata account to deliver burst files. [ASF Burst Extractor access documentation](https://sentinel1-burst-documentation.asf.alaska.edu/) · [Query URLs and all delivery responses](access.json)
- **Sentinel-1 at Copernicus.** Anonymous OData exposed matching parents and burst footprints. Its product download route redirected to `download.dataspace.copernicus.eu`. DNS resolution for that host failed in this environment. The former zipper and unsigned object endpoint also failed to connect. The official download documentation specifies authenticated delivery for SLC parents, bursts and S3. The connection failures do not establish the server response after authentication. [Copernicus OData](https://documentation.dataspace.copernicus.eu/APIs/OData.html) · [Burst API](https://documentation.dataspace.copernicus.eu/APIs/Sentinel-1%20SLC%20Burst.html) · [S3 API](https://documentation.dataspace.copernicus.eu/APIs/S3.html) · [2025 test](cdse-alternatives-pilot_2025.json) · [2026 test](cdse-alternatives-campaign_month_2026.json)
- **NISAR at ASF.** The November query included Radar SLC, Geocoded SLC and Level 0B. It returned six Radar SLCs, six Geocoded SLCs and no Level 0B matches for the point and window. Both SLC families carry complex data. Radar SLC keeps radar coordinates and is preferable for testing azimuth structure. Geocoded SLC resamples the complex image onto map coordinates. All 12 HDF5 download URLs returned HTTP 302 to `urs.earthdata.nasa.gov`. A direct unsigned S3 object request returned HTTP 403. Four NASA ancillary orbit grades covering 17 November also redirected to sign-in. The 2025 inventory gave no NISAR complex scene over the point. [NASA/ASF product guide](https://nisar-docs.asf.alaska.edu/products-overview/) · [Access guide](https://nisar-docs.asf.alaska.edu/earthaccess/) · [Orbit probe](nisar-orbit-probe.json) · [Exact data probes](access.json) · [Prior point inventory](../gipp99/source_ledger.md)
- **Larger open bypasses.** The published AWS Sentinel-1 SLC mirror serves parts of Asia and misses Egypt. ASF reports North American coverage for OPERA Sentinel-1 complex products. The direct OPERA CSLC point queries returned zero in both windows. ASF lists four and five Sentinel-1 Level 0 raw products and the same numbers of standalone SLC metadata products. Two delivery probes per product class and window all redirected to authentication. Google Earth Engine serves detected Sentinel-1 intensity, which loses the complex phase. India's NISAR S-band release points users to a registered-user portal. No commercial inventory or login was used for this work. [SLC mirror coverage](https://github.com/earthobservatory/sentinel1-opds) · [ASF OPERA coverage](https://docs.asf.alaska.edu/datasets/using_ASF_data/#opera-sentinel-1) · [Exact raw, metadata and OPERA probes](extra-catalog-probe.json) · [Google Earth Engine collection](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) · [ISRO release](https://www.isro.gov.in/NISARS_Band_SAR_Data_Products_Release.html)

</details>

<details>
<summary>What frequency content the radar could distinguish</summary>

**Sentinel-1.** The reference IW2 values are 313 Hz processed azimuth bandwidth, 48.3 MHz range bandwidth and 22.7 m azimuth resolution. The carrier is 5.405 GHz, giving a wavelength of 55.47 mm. The range-band figures give 3.10 m ideal slant resolution and 5.17 m when projected on flat ground at the observed angle. The orbit calculation gives a stationary target Doppler rate near 2,187 Hz/s. Dividing 313 Hz by this rate gives about **0.143 s** per target. The published 2.75 s focused burst spans many targets, each at a different time. The antenna's nominal physical azimuth width is 0.23°, or about 3.42 km at this slant range. TOPS sweeps that beam and reduces the time spent on one target. ESA specifies a 1,000-3,000 Hz programmable raw pulse rate. The study reports a nominal focused line rate of 486.49 Hz. These rates do not describe independent time samples of one focused target. [DLR study, dwell relation and Table I](https://elib.dlr.de/100050/1/07390052.pdf#page=2) · [ESA Sentinel-1 antenna and pulse rates](https://sentiwiki.copernicus.eu/__attachments/1673968/S1-RS-MDA-52-7440-Sentinel-1-Product-Definition-2025-2.8.pdf?inst-v=b0801e75-09ce-4554-81b3-1df420f76802#page=24)

| Example | Cycles in 0.143 s | Ideal offset of first sideband | Minimum uniform looks for sampling bound | Nominal along-track resolution at that count |
|---|---:|---:|---:|---:|
| 2.0 Hz stable tone | 0.29 | 6.2 m | 1 | 23 m |
| 2.6 Hz stable tone | 0.37 | 8.1 m | 1 | 23 m |
| 30 Hz stable tone | 4.29 | 93 m | 9 | 204 m |
| 240 Hz stable tone | 34.34 | 746 m | 69 | 1,566 m |

The sampling count is a lower bound from Nyquist for equal and independent pieces of an aperture. One look cannot establish a frequency. The resolution cost scales with the number of pieces. Slow motion could affect recorded phase even when the aperture covers less than one cycle. The frequency separation scale of `1/dwell` assumes a stationary signal and a simple Fourier analysis. Strong prior information and high signal-to-noise can help parameter estimation below that scale. The ~21 Hz/s chirp estimate comes from the audible 2026 source sound. It changes by about 3 Hz during one IW2 target aperture, and the radar cannot reconstruct the complete seconds-long sweep from a single target. [BR source sound, 20:53-21:03](https://www.br.de/radio/bayern2/sendungen/iq-wissenschaft-und-forschung/iq-exklusiv-nachts-auf-der-cheops-pyramide-das-raetsel-um-den-hohlraum-100.html) · [Audio fit and limitations](../ard97/aligned-cue-fit.json)

A moving isolated bright reflector can create sidebands that map to displaced lobes in azimuth. The table uses the ideal local relation `offset = ground speed × vibration frequency / Doppler rate`. The TOPS filter, beam weights, target mixing and unknown displacement all affect their visibility. Half of the 313 Hz processing bandwidth is not a universal vibration cutoff. The illustrative 240 Hz response cannot be classified as observable or excluded from metadata alone. [Radar micro-Doppler review](https://pure.strath.ac.uk/ws/portalfiles/portal/287447534/Rollo-etal-2025-Advances-in-micro-doppler-processing-in-synthetic-aperture-radar.pdf#page=7) · [Instrumented satellite SAR vibration tests](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf)

**NISAR.** The mission design lists left-looking L-band at 1.257 GHz, about 747 km altitude and 7 m azimuth resolution. This gives a 238.50 mm wavelength. These catalogue rows report the 40 + 5 MHz L-band configuration. The ideal slant-range scales are 3.75 m and 29.98 m before processing weights. The ISRO design incidence range of 33-47° gives 872-1,036 km slant in a spherical Earth approximation. Using a nominal speed of 7.5 km/s and `aperture = wavelength × slant range / (2 × speed × azimuth resolution)` gives 1.98-2.35 s. At 21 Hz/s that covers 42-49 Hz of a chirp. NISAR records a nonuniform raw pulse sequence. The product format gives a 1,520 Hz focused time grid and a 6 m processing specification. That spacing does not supply a per-target time series. Using 6 m in place of 7 m gives an ideal 2.31-2.75 s aperture. The actual aperture, pulse intervals and exact look direction at the pyramid remain unverified. The catalogue gives ascending path 129 and descending path 7. [ISRO mission design table](https://www.sac.gov.in/data/Event/524/NISAR_Utilization_Programme_Jul_2023.pdf#page=23) · [NASA instrument description](https://science.nasa.gov/mission/nisar/about-the-satellite/) · [NISAR RSLC format, pp. 58-59](https://bhoonidhi.nrsc.gov.in/NISAR/NISAR_Data_Product_Format_Document_V1.2.1_digisigned.pdf#page=58)

**Amplitude.** With `phase amplitude = 4π × radial displacement / wavelength`, a 0.1 mm peak motion produces **0.0227 rad** in Sentinel-1 C-band and **0.00527 rad** in NISAR L-band. For a single isolated reflector with that sinusoidal displacement, the first sideband is about **-39 dBc** and **-52 dBc**, respectively, relative to the unmoving carrier power. This calculation sets no detection limit. Ground coupling, the source shot time, radar processing, a visible scatterer and its vibration amplitude all remain unknown for these passes. [Numeric examples](vibration-limits.json)

</details>
