# Three new satellite passes

**Start with Capella 9 on 1 September 2023.** The satellite passed Duck, North Carolina. A moored buoy recorded nearly four vertical cycles during the radar observation. Both the complex image and the measured motion are open. I verified the metadata and the buoy samples. I did not examine the radar returns.

**The test has a limit.** The sea moved the buoy over metres. The motion has several frequency components. This tests recovery of a measured surface motion. It cannot replace a controlled millimetre shaker with a prescribed tone.

The buoy recorded 24 vertical positions over 18.31 seconds. Its strongest component fell at 0.2133 Hz. A single sinusoid explains 61.5% of the measured variance.

I found no open match for Umbra tests 1, 6 or 7. Two other controlled airborne trials have published plots. Their complex data remain unverified.

Checked 14 December 2026.

<details open>
<summary>Three matches with direct links to the observations</summary>

| UTC date | Radar duration | Buoy samples | Main vertical frequency | One sine explains |
|---|---:|---:|---:|---:|
| [1 Sep 2023](https://capella-open-data.s3.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2023/capella-open-data-2023-09/capella-open-data-2023-09-01/CAPELLA_C09_SP_SICD_VV_20230901012910_20230901012928/CAPELLA_C09_SP_SICD_VV_20230901012910_20230901012928.json) | 18.31 s | [24](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzFlagPrimary%5B43285098:1:43285635%5D,xyzFlagSecondary%5B43285098:1:43285635%5D,xyzXDisplacement%5B43285098:1:43285635%5D,xyzYDisplacement%5B43285098:1:43285635%5D,xyzZDisplacement%5B43285098:1:43285635%5D) | 0.2133 Hz | 61.5% |
| [11 May 2023](https://capella-open-data.s3.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2023/capella-open-data-2023-05/capella-open-data-2023-05-11/CAPELLA_C09_SP_SICD_HH_20230511175027_20230511175047/CAPELLA_C09_SP_SICD_HH_20230511175027_20230511175047.json) | 19.66 s | [25](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzFlagPrimary%5B30863590:1:30864128%5D,xyzFlagSecondary%5B30863590:1:30864128%5D,xyzXDisplacement%5B30863590:1:30864128%5D,xyzYDisplacement%5B30863590:1:30864128%5D,xyzZDisplacement%5B30863590:1:30864128%5D) | 0.1024 Hz | 64.3% |
| [23 Jul 2023](https://capella-open-data.s3.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2023/capella-open-data-2023-07/capella-open-data-2023-07-23/CAPELLA_C08_SP_SICD_VV_20230723031747_20230723031804/CAPELLA_C08_SP_SICD_VV_20230723031747_20230723031804.json) | 16.26 s | [21](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzFlagPrimary%5B38869759:1:38870293%5D,xyzFlagSecondary%5B38869759:1:38870293%5D,xyzXDisplacement%5B38869759:1:38870293%5D,xyzYDisplacement%5B38869759:1:38870293%5D,xyzZDisplacement%5B38869759:1:38870293%5D) | 0.1219 Hz | 42.4% |

The frequencies come from the buoy alone. The last column gives the fraction of vertical variance explained within each short record. The September frequency spacing is 0.0533 Hz. The other records contain about two cycles each.

The [timing for Umbra tests 1, 6 and 7](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=10) comes from Tables 1 and 2.

[Exact samples, coordinates, time windows, links and checksums](evidence.json)

</details>

<details>
<summary>How to start the September test</summary>

1. Use the [Capella complex image](https://capella-open-data.s3.amazonaws.com/data/2023/9/1/CAPELLA_C09_SP_SICD_VV_20230901012910_20230901012928/CAPELLA_C09_SP_SICD_VV_20230901012910_20230901012928.ntf) or the [phase history](https://capella-open-data.s3.amazonaws.com/data/2023/9/1/CAPELLA_C09_SP_CPHD_VV_20230901012910_20230901012928/CAPELLA_C09_SP_CPHD_VV_20230901012910_20230901012928.cphd). These links point to large files. The [catalogue entry](https://capella-open-data.s3.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2023/capella-open-data-2023-09/capella-open-data-2023-09-01/CAPELLA_C09_SP_SICD_VV_20230901012910_20230901012928/CAPELLA_C09_SP_SICD_VV_20230901012910_20230901012928.json) and [thumbnail](https://capella-open-data.s3.amazonaws.com/data/2023/9/1/CAPELLA_C09_SP_GEO_VV_20230901012910_20230901012928/CAPELLA_C09_SP_GEO_VV_20230901012910_20230901012928_thumb.png) are smaller. Each product returned HTTP 206 for a short range.
2. The complex image starts at 01:29:10.153561274 UTC. It has 9,133 rows and 76,740 columns. Its sample spacings are 0.26981 m and 0.06531 m, respectively.
3. The [two GPS fixes](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?metaDeclination,gpsTime%5B18780:1:18790%5D,gpsStatusFlags%5B18780:1:18790%5D,gpsLatitude%5B18780:1:18790%5D,gpsLongitude%5B18780:1:18790%5D,waveTime%5B18780:1:18790%5D,waveHs%5B18780:1:18790%5D,waveTp%5B18780:1:18790%5D,waveDp%5B18780:1:18790%5D) are at 01:21 and 01:51 UTC. Both have valid fix flags. Their positions are 36.199406 N and 36.199383 N at 75.714836 W. The nominal buoy position is insufficient for pixel selection.
4. [Sarpy's projection](https://github.com/ngageoint/sarpy/blob/78550aaca74a848e88f5d77d219ab52e2ac27b94/sarpy/io/complex/sicd_elements/SICD.py#L759-L797) puts them near row 8215, column 30120 and row 8211, column 30099. Coordinates start at zero. Begin a search around row 8213, column 30109. The calculation uses the image centre's height of -40.51 m above the ellipsoid. One metre more height moves the static prediction about 3.22 rows.
5. Verify whether the buoy can be localized independently. The waves also scatter radar energy. Sea level, rapid motion, tether movement and acquisition geometry can shift its apparent position. A spectral line alone cannot identify the buoy.

The [USACE summary](https://chldata.erdc.dren.mil/thredds/dodsC/frf/oceanography/waves/waverider-17m/2023/FRF-ocean_waves_waverider-17m_202309.nc.ascii?latitude,longitude,time%5B0:1:4%5D,waveHs%5B0:1:4%5D,waveTp%5B0:1:4%5D,waveTm%5B0:1:4%5D,spectralWidthParameter%5B0:1:4%5D,wavePeakDirectionPeakFrequency%5B0:1:4%5D) near the pass reports longer periods. The sensor's [half-hour summaries](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?metaDeclination,gpsTime%5B18780:1:18790%5D,gpsStatusFlags%5B18780:1:18790%5D,gpsLatitude%5B18780:1:18790%5D,gpsLongitude%5B18780:1:18790%5D,waveTime%5B18780:1:18790%5D,waveHs%5B18780:1:18790%5D,waveTp%5B18780:1:18790%5D,waveDp%5B18780:1:18790%5D) also give periods between 8.33 and 10.53 s. Those estimates refer to much longer windows. The 24 instantaneous samples range from -1.32 to +1.30 m.

</details>

<details>
<summary>How to reproduce the ground measurement</summary>

[NOAA station 44056](https://www.ndbc.noaa.gov/station_page.php?station=44056) is [CDIP station 433](https://cdip.ucsd.edu/a/stations/433p1/deployments/). [CDIP at Scripps](https://cdip.ucsd.edu/) provides these data. The US Army Corps of Engineers operates the field site. Deployment 12 used a Datawell directional buoy 0.9 m in diameter. It ran from August 2022 to October 2023.

The [archive attributes](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.das) give the time equation and flags. Read the [time constants](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzStartTime,xyzSampleRate,xyzFilterDelay,metaDeployLatitude,metaDeployLongitude) and [deployment samples](https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/433p1/433p1_d12.nc.ascii?xyzFlagPrimary%5B43285098:1:43285635%5D,xyzFlagSecondary%5B43285098:1:43285635%5D,xyzXDisplacement%5B43285098:1:43285635%5D,xyzYDisplacement%5B43285098:1:43285635%5D,xyzZDisplacement%5B43285098:1:43285635%5D). Observe the [provider's terms](https://cdip.ucsd.edu/a/documents/terms.html) for programmatic access.

```text
UTC seconds since 1970 = 1659715200 + i / 1.28 - 133.3
September indices       43285355 through 43285378
May indices             30863823 through 30863847
July indices            38870016 through 38870036
```

The index begins at zero. The filter delay is already subtracted in this expression. Use the nominal decimal rate. Expanding its single-precision binary approximation can change the September time by 0.756 s. That is a numerical effect. The absolute clock error remains unmeasured.

The axes are north, west and vertical in metres. Every selected displacement sample has primary quality code 2, meaning unevaluated. No selected sample carries the missing value. The GPS fixes have status 3. The two position readings cannot determine the exact location throughout the pass.

Keep samples within the full collection interval given by the complex image. Subtract the vertical mean. Take the ordinary discrete Fourier transform without padding or tapering. Choose the largest positive-frequency magnitude. Divide its bin number times 1.28 by the sample count. Fit an intercept, sine and cosine at that frequency. The percentage measures the fraction of centred variance explained on those same samples.

**Check the clocks before using phase history.** The May [phase history catalogue](https://capella-open-data.s3.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2023/capella-open-data-2023-05/capella-open-data-2023-05-11/CAPELLA_C09_SP_CPHD_HH_20230511175027_20230511175047/CAPELLA_C09_SP_CPHD_HH_20230511175027_20230511175047.json) starts at 17:50:27.675693 UTC. The [image catalogue](https://capella-open-data.s3.amazonaws.com/stac/capella-open-data-by-datetime/capella-open-data-2023/capella-open-data-2023-05/capella-open-data-2023-05-11/CAPELLA_C09_SP_SICD_HH_20230511175027_20230511175047/CAPELLA_C09_SP_SICD_HH_20230511175027_20230511175047.json) agrees within milliseconds. The phase history XML instead gives 17:50:47 UTC. The September XML rounds to 01:29:10 UTC. I used the image timeline for the table. Pulse timing needs a separate check.

</details>

<details>
<summary>How the search covered the public archives</summary>

**Umbra.** [Tables 1-2](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=10) specify a 1 Hz tone on 18 November 2023 at 20:46:27 UTC. The 30 and 31 January 2025 passes started at 10:46:27 and 10:46:52 UTC. Each used a 1 Hz carrier modulated at 0.2 Hz.

I enumerated four branches of the [official bucket](https://registry.opendata.aws/umbra-open-data/). They contain 104,317 object keys across 107 listing pages. This includes [current task data](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/?list-type=2&prefix=sar-data%2Ftask-data%2F&max-keys=1000), [older task paths](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/?list-type=2&prefix=sar-data%2Ftasks%2F&max-keys=1000), [another public prefix](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/?list-type=2&prefix=open-data%2F&max-keys=1000) and [static catalogue keys](https://umbra-open-data-catalog.s3.us-west-2.amazonaws.com/?list-type=2&prefix=stac%2F&max-keys=1000). Product versions overlap. The evidence file lists the same-day names.

For these dates the static catalogue returned 24, 8 and 4 items worldwide. The [dynamic index](https://api.umbra-py.space/search?collections=umbra-open-data&datetime=2023-11-18T00%3A00%3A00Z%2F2023-11-18T23%3A59%3A59Z&limit=100) returned 42, 20 and 13. Both searches covered Glasgow Green and Villa Gherta. No footprint matched either test area. No same-platform object name matched the start minute.

[Trento](https://iris.unitn.it/handle/11572/488451) and [Strathclyde](https://strathprints.strath.ac.uk/95237/) list the paper. A [DataCite match](https://doi.org/10.3217/978-3-99161-057-1-142) is another paper. I could not verify a downloadable signal archive in these records.

**Airborne.** [Wang et al., pp. 4152-4154, Figs. 15-24](https://bsanthan.unm.edu/PUB/Wang-SAR-2012.pdf#page=8) report controlled motion near Julian, California. The two settings were 1 Hz at 15 mm and 5 Hz at 1.5 mm. I found no associated complex samples in the [author's links](https://bsanthan.unm.edu/publications/), [Crossref](https://api.crossref.org/works/10.1109/TGRS.2012.2187665) or [DataCite](https://api.datacite.org/dois?query=%2210.1109%2FTGRS.2012.2187665%22).

**Buoys.** I screened 438 [NOAA buoy locations](https://www.ndbc.noaa.gov/activestations.xml) against 14,924 [catalogue footprints](https://github.com/pmuguda/open-sar-triad/blob/9f0cac103d98612a72a85d3159ccdc7506f5a179/data/scenes.geojson) offering complex products. Fifty location and image pairs passed this initial screen. I checked historical placements at Duck and confirmed three matches using [Capella's archive](https://support.capellaspace.com/how-do-i-access-capellas-open-data). The remaining initial hits have varying levels of support.

Four longer Duck passes in 2025 remain conditional. At least one displacement axis was missing throughout each pass in the current telemetry file. A future recovered archive could change that assessment. The [Majuro deployment record](https://cdip.ucsd.edu/a/stations/163p1/deployments/) also rules out a tempting November 2024 match.

</details>

