# Six excavated shafts lie east of the proposed second Sphinx ridge

Ankhu's main shaft lies about **118 m from the [public marker](https://www.secondsphinx.it/en/)**. The closest of these six shaft centers is about **103 m** away. These shafts cannot test the claim of 20 m of cover beneath the ridge.

| Shaft | Latitude N | Longitude E | East of marker | Distance | Excavation record |
|---|---:|---:|---:|---:|---|
| S 4479 | 29.97980 | 31.12749 | 100 m | 103 m | [Opening narrows in rock, pp. 167-168](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=177) |
| S 4461 | 29.97960 | 31.12747 | 98 m | 108 m | [Brickwork above rock, pp. 169-170](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=179) |
| S 4509 | 29.97995 | 31.12759 | 109 m | 109 m | [5.70 m in rock, pp. 164-165](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=174) |
| S 4500 | 29.97986 | 31.12767 | 117 m | 118 m | [2.75 m lined, then 12.70 m in rock, p. 133](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=143) |
| S 4538 | 29.97979 | 31.12768 | 118 m | 120 m | [Chamber floor cut in rock, p. 133](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=143) |
| S 4450 | 29.97980 | 31.12771 | 121 m | 123 m | [4.20 m into rock from chapel floor, pp. 129, 133](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=139) |

These WGS84 coordinates come from matching old plans to a modern image. The digits help repeat the calculation. The last three rows belong to [Ankhu](https://giza.fas.harvard.edu/sites/1851/full/). The records give local depths. Junker's [foldout, PDF p. 225](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=225) draws 1 m contours above Khufu's northwest corner. The two main shaft centers fall between the +15 and +16 m lines. Those contours do not identify the rock contact or the shaft-mouth heights.

**Why the earlier rectangle fails.** [Junker, p. 1](https://mc.dlib.nyu.edu/files/books/ifa_egypt000182/ifa_egypt000182_lo.pdf#page=11) puts the group 570-620 m west of the pyramid edge. The registered sheet spans about 482-541 m west of Khufu's west face. S 4500 lies about 515 m west. The mismatch remains unexplained. Use the mapped structures for placement. The printed frame does not define the trench boundaries. The comparison uses the [summit GPS tie, pp. 19-20](https://www.aeraweb.org/wp-content/uploads/2019/10/AG19_1.pdf#page=19) and [mean casing width, p. 10](https://www.dashfoundation.org/downloads/archaeology/as-published/AERAGRAM16_2_GDash.pdf#page=3).

<details>
<summary>How to check the result</summary>

Match 16 corners from the foldout to [Harvard's general plan](https://giza.fas.harvard.edu/mapsandplans/5611/full/). Match 17 other corners on that plan to the [optical image](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=31.1263%2C29.9784%2C31.1308%2C29.9814&bboxSR=4326&imageSR=4326&size=1800%2C1200&format=jpg&f=json). Each fit uses rotation, translation and one scale. Root mean square errors were 0.65 and 1.08 m. The 30 m scale bar projects to 30.26 m. For S 4450, two shafts tie figure 33 to the foldout. Two unused corners agree within 0.77 m.

Ten additional image matches give 3.49 m root mean square error. The two weak matches missed by 7.27 and 7.52 m. The other eight missed by 0.60-1.67 m, including both main Ankhu shafts. Four openings from the [G 1400 plan](https://giza.fas.harvard.edu/mapsandplans/5656/full/) agree within 2 m. Dropping one building from either main fit shifted the six positions by at most 0.60 m. These manual comparisons share maps and imagery. They test alignment, with no blind sample or independent ground survey.

</details>

**Conditional overlap test.** The [image provider](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/identify?geometry=31.12767625%2C29.97986375&geometryType=esriGeometryPoint&sr=4326&layers=all&tolerance=2&mapExtent=31.1263%2C29.9784%2C31.1308%2C29.9814&imageDisplay=1800%2C1200%2C96&returnGeometry=false&f=pjson) reports 8.47 m accuracy and 0.5 m resolution on 17 April 2025. Assume the target ends at the [outer eastern foot](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=31.1253%2C29.97875%2C31.1279%2C29.9811&bboxSR=4326&imageSR=4326&size=1040%2C940&format=jpg&f=json) or farther west. The six centers then clear it by at least 35.7 m east-west. A 20 m westward map shift and 10 m eastward foot shift leave 5.7 m. This deliberately broad example allows for image accuracy, manual mismatch and an uncertain foot. It gives no statistical confidence bound. The sheet frame alone would lose its 28.7 m gap. A target extending farther east needs its own footprint.

<details>
<summary>Repeat the calculation</summary>

Run `python3 locate_shafts.py > placements.json` with `picks.json` beside the script. That file gives the source links, image hashes and pixel conventions. The calculations use only the Python standard library. To remeasure, use the returned image URL from each Esri export and verify the imagery date. Source check 14 December 2026 UTC.

</details>
