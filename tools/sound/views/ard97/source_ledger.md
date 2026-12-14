# Khufu vibration records

The public BR photo shows traces on a field laptop. No numerical trace axis can be read. The radio cue independently yields a rising tone of about 34 to 238 Hz in ten seconds. A short synchronized export would test the source and recording chain. Locating a reflector would require more shots and surveyed geometry.

Checked 14 December 2026 UTC. Times refer to the original Bayern 2 direct AAC. Numbers from the spectrogram describe the broadcast audio. Data release and the exact equipment used in 2026 remain unconfirmed.

The first input seek displaced the 15 s excerpt by 36 ms. The corrected fit uses a full decode and output trim. [Timing check](seek.json) and [four seconds left out](phase.json).

<details>
<summary>Field photograph, waveform and instrument sources</summary>

| Evidence | Finding |
|---|---|
| [Bayern 2 episode](https://www.br.de/radio/bayern2/sendungen/iq-wissenschaft-und-forschung/iq-exklusiv-nachts-auf-der-cheops-pyramide-das-raetsel-um-den-hohlraum-100.html) | At 23:01 the host asks for results. At about 23:08-23:20, reporter Sebastian Kirschner describes the photo and vibration traces on a monitor. At 23:20-23:39 he describes further processing. This passage is the reporter's account. |
| [BR24 coverage](https://www.br.de/nachrichten/wissen/cheops-pyramide-auf-der-suche-nach-dem-raetselhaften-big-void,VdKvh2P) · [Full field photograph](https://img.br.de/2f73ad88-06cc-46da-8d9c-2be563b50cd7.jpeg?q=95&rect=0,0,4032,2265&w=4032) | The article gives the site and credits Kirschner. The screen matches his description. The broadcast gives no image ID for a definitive match. |
| [Geometrics manual, Figure 7](https://www.geometrics.com/wp-content/uploads/2019/03/Geode-NZ-SmartSeis-ES-3000-Operations-Manual.pdf#page=20) | The toolbar, trace windows, survey diagram, hardware icons and green status strip match the Seismodule Controller interface. The lower strip depicts survey geometry. Exact scale, channel labels and upper trace axes remain unreadable. Several instrument models use this software. |
| [2025 GFZ experiment](https://gipp.gfz.de/projects/view/848) · [GFZ seismic instrument pool](https://www.gfz.de/en/section/geophysical-imaging/infrastructure/geophysical-instrument-pool-potsdam-gipp/pool-components/seismic-pool) | The equipment list confirms one Geode recorder for the 27 October-18 November 2025 pilot. GFZ lists selectable recorder settings and formats. The 2026 model, channel count, gain, formats and sample interval remain unknown. |
| [Original audio](https://cdn-storage.br.de/3b/90/3b90e96e-e071-4f05-9e66-4f8af02b371d/3b90e96e-e071-4f05-9e66-4f8af02b371d_3.mp4) · [Reproduce the aligned spectrum](aligned.py) | Around 20:53-21:03, the fundamental and harmonics rise together. The fundamental fit gives about 33.72 Hz at 20:53.25 and 238.45 Hz at 21:03.00, around 21 Hz/s. A nominal linear 30-240 Hz, 10 s sweep is consistent with the broadcast cue. The source drive, force, phase, taper and gain remain unverified. |
| [ElViS specifications](https://www.geosym.de/en/systems) · [ElViS III example, p. 27](https://publikationen.bibliothek.kit.edu/1000063865/3975922#page=27) | The VII and III have listed ranges of 20-240 and 20-320 Hz. A published ElViS III survey used a 30-240 Hz linear sweep lasting 10 s. The Giza cue therefore cannot distinguish these models. The manufacturer documents sending a pilot reference into a Geode. The Giza wiring remains unconfirmed. |

</details>

Thomas Schumacher led the acoustic pilot. Christian Große led the TUM work. The North Face Corridor papers show processed results from different instruments. Their underlying data are available by request.

<details>
<summary>Archive checks and public professional routes</summary>

| Request | Public source or route |
|---|---|
| 2025 acoustic pilot and 2026 export format | Thomas Schumacher is the GFZ pilot principal investigator. He is also corresponding author of the North Face Corridor fusion paper. Christian Große led the TUM work and is named on the GFZ pilot. The public records do not assign custody of the 2026 raw files. [Public Schumacher page](https://www.pdx.edu/profile/thomas-schumacher) · [Public Große page](https://www.professoren.tum.de/en/grosse-christian) · [GFZ register](https://gipp.gfz.de/projects/view/848) |
| Cairo coordination, permissions and field scope | Mohamed Elkarmoty is the Cairo laboratory director and speaks for the research team. The ministry describes Supreme Council of Antiquities oversight. [Cairo University laboratory](https://eng.cu.edu.eg/en/rock-engineering-laboratory/) · [Researcher interview](https://www.dgzfp.de/interview-forschung-pyramiden-gizeh/) · [Ministry announcement](https://mota.gov.eg/ar/الأخبار-2-1-1/مشروع-scanpyramids-يواصل-أبحاثه-العلمية-بهرم-خوفو-باستخدام-تقنيات-صوتية-متطورة-لدراسة-الفراغ-الكبير-أعلى-البهو-العظيم/) |
| Archive policy and equipment documentation | Christian Haberland is a GFZ archive contact. Falk Brethauer is listed on the seismic instrument pool page. The broadcaster's author page is the route for identifying the precise photograph. [GFZ archive](https://research-infrastructure.gfz.de/en/infrastructure/41) · [GFZ pool](https://www.gfz.de/en/section/geophysical-imaging/infrastructure/geophysical-instrument-pool-potsdam-gipp/pool-components/seismic-pool) · [BR author](https://www.br.de/nachrichten/autoren/sebastian-kirschner,97552cf8-b11c-4ebc-b8ea-0bdcfa21cc26) |
| North Face Corridor results and waveform access | The 2023 work and 2025 fusion paper publish reconstructed panels. Figure 2(a-f) shows device placement and profiles. Figure 4 and Appendix Figures A1-A3 show reconstructed images. The shear-wave instrument was a PD8000 pulse-echo array at 25 kHz. The other surveys used radar and electrical resistivity. The corresponding author offers data on reasonable request. A separate resistivity paper requires ministry approval. [2023 paper](https://doi.org/10.1016/j.ndteint.2023.102809) · [2025 fusion](https://www.nature.com/articles/s41598-025-91115-8) · [Resistivity](https://www.nature.com/articles/s41598-025-29081-4) |
| A published frequency axis from the same team | A June 2026 paper covers the 2022 King's Chamber tests. Its Figure 16 plots the laboratory response of the PD8000 contact sensors. The resonance was 44.9 kHz, with a 20.1-60.8 kHz band at -6 dB. Figure 3(d) gives the 25 kHz test setting. These calibrations apply to the ultrasound array. Raw data require ministry permission. [King's Chamber ultrasound paper](https://www.nature.com/articles/s41598-026-54151-6) |
| Same type of equipment in an open archive | GFZ's Mont Terri deposit describes ElViS VII, a Geode and single-component horizontal geophones. It provides source and receiver geometry, uncorrelated field data and processed traces in SEG-Y. Its documentation describes the original SEG-2 records and the pilot channel. This is a useful export precedent from a different site. [Open deposit](https://doi.org/10.5880/GIPP.202112.1) · [Dataset description, pp. 2-5](https://gfzpublic.gfz.de/pubman/item/item_5037224_1/component/file_5037225/iCross_elvis_survey_description_GIPP.pdf#page=2) |

</details>

## A small export can answer a specific question

Ask for two or three individual, unstacked repetitions at one source location. Include one source-off record at the same settings. Keep the original sample interval and pre-trigger samples. Include the full sweep and several seconds of decay. A 15-20 s record covers the observed radio cue.

Request the source reference and any measured baseplate force or acceleration channels. Provide channel and shot IDs, geometry and elevations, sensor axes, coupling, original units and response calibration. Ask for the UTC start and time base if available. Relative delay between source and receivers, trigger and processing history are essential. Include a short surveyed source-to-receiver path or a known reflector if one was tested.

Eight channels at 2,000 samples per second take 1.28 MB per 20-second record. This assumes four bytes per sample. This example assumes no particular field setting. These traces can test the sweep, timing, repeatability, noise and near-path arrivals. A Big Void location needs many surveyed paths and an appropriate model for wave speeds.

<details>
<summary>Media check and reproduction</summary>

- The [BR night image](https://img.br.de/3f7440f8-a5ca-40f7-bd3e-afa89eb7538a.jpeg?q=95&rect=0,3,3840,2157&w=3840) shows the team and lights. A display or label cannot be read. The [ministry cover](https://mota.gov.eg/media/p0rbei1a/main22-11.jpg) is a group photograph. The October DGZfP interview photos show a meeting, the corridor and a team photograph. The TUM project, cooperation and news pages furnished no matching image.
- Two earlier HIP video links lead to [North Face Corridor coverage](https://vimeo.com/803685954) and an [endoscopic model](https://vimeo.com/1019127488). These do not document the 2026 recording console. No relevant 2026 field clip surfaced in the selected German, English and Arabic public searches. The two old project web domains returned TLS errors over HTTPS. The HTTP ScanPyramids URL returned 404. The linked video pages still responded.
- Open data checks covered GFZ project 202525, published corridor data statements and public DataCite and Zenodo searches. No matching North Face Corridor geophone file surfaced. The 2025 Khufu pilot register says data exist and provides no DOI or file link. The main fusion paper identifies the supplementary figures as reconstructions. The direct supplement link returned an HTML page to the command-line client.
- [GFZ field data delivery specification](https://www.gfz.de/en/section/geophysical-imaging/infrastructure/geophysical-instrument-pool-potsdam-gipp/documents/data-delivery)
- For the rectified monitor, the four original corners in clockwise order are (323, 1355), (777, 1206), (890, 1559), (534, 1912) pixels. A bicubic perspective transform maps those corners to a 1152 × 720 image. OCR yielded no dependable axis number or unit.
- The corrected [fit](aligned-cue-fit.json) and [script](aligned.py) use an 8 kHz mono excerpt, Hann windows of 2048 samples and 256-sample hops. The fundamental, second and third harmonic yield slopes of roughly 21.00, 21.05 and 21.10 Hz/s, after division by harmonic order. The interval used for the fit is 20:53.60-21:02.90. The start and end estimates are short extrapolations. The small residuals describe the fit. Editing, transfer and the source channel remain uncalibrated.

</details>
