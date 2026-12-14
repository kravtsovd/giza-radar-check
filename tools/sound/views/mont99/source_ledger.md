# One ElViS field shot and the Mont Terri record

Mont Terri's GFZ record provides metadata. Its field files were unavailable through the public record checked here. A German survey at Schäftlarn used the same vibrator model and recorder family. Its archive yielded one complete shot and three simultaneous source channels.

The comparison concerns the source, records and processing. The surveys took place in different media and used different layouts. Their speeds and arrival times do not establish anything about the masonry at Giza.

## What the three signals represent

- Mont Terri's report specifies 30-120 Hz over 10 seconds. The rate is 9 Hz per second. Channel 120 carries a synthetic reference.
- Schäftlarn's source reference rises from 20.0 to 119.9 Hz over 12 seconds. The source reference and baseplate both rise about 8.33 Hz per second.
- The Bayern 2 audio rises from about 34 to 238 Hz in ten seconds. The tone rises about 21 Hz each second.

Schäftlarn's individual receiver records reproduce the archive's processed pulses after correlation with the source reference. At three surveyed offsets, the strongest pulses arrive at 11, 53 and 119 milliseconds. They illustrate timing and processing on the actual archive. They do not provide an independent clock calibration or validate a reflector.

<details>
<summary>Decoded shot, geometry, timing and reproduction</summary>

- Schäftlarn `SL-2aS`, field record 1000, contains 120 horizontal receiver channels and three source channels. Field record 1001 begins immediately afterward in both members. Source station 1362 is at **(32,684,525.05 E, 5,316,741.81 N, 555.66 m elevation)** in EPSG:4647. Coordinates use the text-header offsets and binary scalars. The header gives 16 September 2023 at 09:41:42 with an unspecified time basis.
- Channels 121, 122 and 123 carry pilot, mass and baseplate signals. A Hann-window ridge fitted between 1 and 11 s yields **8.329, 8.261 and 8.328 Hz/s**, respectively. The fitted endpoints extrapolate the interior line to 0 and 12 s. The mass and baseplate show rising harmonics. The radio cue also has rising harmonics, at a different sweep rate. The baseplate best signed correlation with the pilot is +0.896 at +2 ms. Mass gives -0.878 at +5 ms. These lags are waveform-correlation results. The archive excerpt does not establish calibrated acceleration, force or electronic latency.
- For four receiver channels, positive-lag correlation against the archived pilot reproduces the archived trace over 0-125 ms to within numerical rounding. At 1.017, 10.043 and 24.687 m, the largest pulses occur at 11, 53 and 119 ms. At 48.954 m the strongest pulse inside the same window is 114 ms. This last pick shows why a fixed-window maximum alone cannot identify the same arrival at every receiver. No absolute clock check or independent surveyed reflector test was found in the single-shot data.
- The retained record prefixes are 6,921,120 B (raw) and 1,017,120 B (correlated). This extraction and the ZIP probes transferred **7,939,862 B** of archive data, including the one-byte availability test. The first-shot extraction transferred 7,343,367 B. File names, hashes, scalars, fits and lags are in [the analysis output](bgr-shot-analysis.json). [Numerical waveforms and source spectra](bgr-shot-analysis.json) · [Shot range receipt](bgr-shot-receipt.json)
- Recreate each file through the standard range reader, using `--member SL-2aS_raw.sgy --prefix 6921120` or `--member SL-2aS_corr.sgy --prefix 1017120`. Set `--output` to the respective file beside the analysis script and choose a receipt path. The analysis uses NumPy, SciPy and Matplotlib. The downloader only uses the Python standard library. [Range reader](range_zip.py) · [Analysis script](inspect_shot.py)

</details>

<details>
<summary>Mont Terri archive and technical documentation</summary>

- GFZ lists the field campaign on 7-11 June 2021 and five Geodes. On 14 December 2026 UTC the DOI returned HTTP 200. The public record was published and marked open. Its download control reported files unavailable, with no files, external links, or FTP delivery URL. The record shows no active embargo. [GFZ project](https://gipp.gfz.de/projects/view/720) · [Current public record](https://dataservices.gfz.de/10.5880/gipp.202112.1/seismic-shear-wave-data-acquired-using-the)
- DataCite reports availability on 31 March 2026 but supplies no content URL. The B2FIND entry has the same DOI and an empty file list. The report's opening and acquisition sections remain indexed. Its direct PDF requests returned 403. Its data-access section describes availability after December 2025. A public file transfer could not be verified. [DataCite](https://api.datacite.org/dois/10.5880/GIPP.202112.1) · [B2FIND](https://b2find.eudat.eu/dataset/af4c0241-3e4e-58f4-bf44-cadc4cd8ff17) · [Technical report, p. 5](https://gfzpublic.gfz.de/pubman/item/item_5037224_1/component/file_5037225/iCross_elvis_survey_description_GIPP.pdf#page=5)
- The source was an ElViS VII in horizontal shear mode. The setup used 119 horizontal, single-component geophones spaced 1 m apart. The Geodes recorded 12 s per trace at 0.5 ms intervals in SEG-2. Each source position had two sweeps in each polarity. The report gives 181 source locations, 408 receiver locations and a 407 m line with azimuth 152°. The geometry is in Swiss grid LV95 (CH1903+). [Technical report, pp. 1-3](https://gfzpublic.gfz.de/pubman/item/item_5037224_1/component/file_5037225/iCross_elvis_survey_description_GIPP.pdf#page=2)
- The raw SEG-Y export is documented as `elvis_SH_raw_data.sgy`. Channel 120 carries the recorded synthetic sweep. Another export replaces it with an average reference, and a third contains correlated and stacked data. The coordinate and acquisition tables define shot IDs, receiver IDs and elevations. The technical report gives no trace-level delay or known-reflector calibration test. The 2019 Mont Terri pilot lists separate 30-160 Hz and 30-360 Hz, 10 s source references. It likewise supplies no public download in its GFZ record. [2021 file descriptions](https://gfzpublic.gfz.de/pubman/item/item_5037224_1/component/file_5037225/iCross_elvis_survey_description_GIPP.pdf#page=3) · [2019 public record](https://doi.org/10.5880/GIPP.201999.1) · [2019 report, p. 7](https://gfzpublic.gfz.de/pubman/item/item_5012219_3/component/file_5013470/GIPP_Data-Description_Wawerzinek_Mont-Teri.pdf#page=7)

</details>

<details>
<summary>Schäftlarn retrieval and scope</summary>

- The DOI and official German catalogue give a public ZIP. Its exact length is 28,748,097,566 bytes. The server returned HTTP 206 for an initial one-byte request. The standard ZIP directory contains 28 entries. This check read the directory and bounded prefixes of individual members. It did not unpack any full survey member. [Dataset](https://doi.org/10.25928/960y-8w55) · [Catalogue entry](https://md.umwelt.info/dataset/geoportal-bgr/943beffd-9b6e-41c1-9de7-5892bc2343d9) · [ZIP](https://download.bgr.de/bgr/geophysik/Schaeftlarn/segy/Schaeftlarn_segy.zip)
- The paper describes both vertical and horizontal ElViS VII setups. The horizontal source swept 20-120 Hz over 12 s with Geodes and a land streamer. The 20-200 Hz vertical survey used more than one source. No vertical claim comes from the shot inspected here. [Schäftlarn paper, §§ 3.1-3.2](https://se.copernicus.org/articles/16/1493/2025/#section3)
- Retrieved the first field record from `SL-2aS_raw.sgy` and its `SL-2aS_corr.sgy` counterpart. The raw member's text header names the source, uncorrelated status and three reference channels. The raw sampling interval is 1 ms. The raw record has 14 s of samples per channel. The correlated archive shortens records to 2 s. Header text gives the projected coordinate origin, and binary headers contain positioning, source and receiver IDs and clock fields. The visible text header's sweep line is malformed. The paper and independently decoded reference are the appropriate checks.
- The Bayern 2 audio offers an audible source example. It contains no synchronized receiver traces, baseplate record, positions or clock calibration. The three sources show that a linear frequency rise is a common programmed waveform. Rates of rise vary with the program. [Bayern 2 original](https://www.br.de/radio/bayern2/sendungen/iq-wissenschaft-und-forschung/iq-exklusiv-nachts-auf-der-cheops-pyramide-das-raetsel-um-den-hohlraum-100.html) · [Audio analysis](../ard97/aligned-cue-fit.json)

</details>
