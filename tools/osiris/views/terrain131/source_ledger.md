# Where the published Osiris X50 line runs

**The published X50 comparison follows a straight line along the north verge.** A separate photo and plan tie puts the outside entrance near **P145, 21 m south**. From that entrance, two archaeological sources put Shaft A near **P142-P144, 11-12 m south**, about **9-10.5 m south of its position in the author's interactive model**. The shaft estimate depends on identifying the photographed southern entrance in the overhead image. [X50 protocol package](https://www.accadradinuovo.com/Lab/giza_sar/sette_filtri/linea_intera/line_test_3dec_en.zip), [excavation plan and text, pp. 380-381](https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=11), [historical plan, fig. 2](https://tamagawa.repo.nii.ac.jp/record/226/files/5_2017_153-171.pdf#page=4)

The south entrance and the floor opening of Shaft A are different places. P measures position along the X50 line. The signed offset measures distance sideways, with positive north. [Seyfzadeh's X50 figure](https://live.staticflickr.com/65535/55674462159_8f3d9ea5d6_h.jpg), [Nigel Skinner-Simpson's video and captions, June 1998](https://www.towers-online.co.uk/pages/shafted.htm)

| Mark or feature | Latitude N | Longitude E | P | Offset north, m |
|---|---:|---:|---:|---:|
| GCF5 / P0 | 29.97589267 | 31.13380073 | 0 | 0 |
| P120 | 29.97560839 | 31.13500049 | 120 | 0 |
| P143 | 29.97555390 | 31.13523044 | 143 | 0 |
| P148, 1 m steps | 29.97554205 | 31.13528043 | 148 | 0 |
| GCF6 / P148 label | 29.97554280 | 31.13527728 | 147.685 | 0 |
| Candidate south entrance threshold | 29.97536431 | 31.13519356 | 145.1 | -21.2 |
| Shaft A from the old annotated plan | 29.97544908 | 31.13519043 | 142.3 | -12.2 |
| Shaft A from the excavation description | 29.97545592 | 31.13521138 | 144.1 | -11.0 |
| Shaft A in the public 3D model | 29.97554217 | 31.13521130 | 141.6 | -1.7 |

The digits make the calculation reproducible. Allow roughly **3 m** for the candidate threshold and **4 m** for either derived shaft placement. These are practical allowances, without ground control or statistical confidence levels. [Optical tile at the feature](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/19/216349/307487), [1998 south portal photo](https://www.bibliotecapleyades.net/piramides/tumba_osiris/v11.jpg)

<details>
<summary>Publication line, two endpoint readings, and measured terrain</summary>

The author's range-only X50 figure labels the horizontal axis from GCF5/P0 toward GCF6. Its ticks place P0, P120 and P143 at image x267, x979 and x1115. Extrapolating the ticks puts P148 just beyond the graphic's right edge. Canini's 3 December X50 protocol, §4, fixes the native start at azimuth 40,164 and range 14,140. It fixes the end at azimuth 40,359 and range 13,381. The companion `prog/comune.py` interpolates on a straight segment. P148 uses range 13,379 because the code steps 0.315 m beyond the eastern endpoint. Using 148 equal intervals puts GCF6 exactly at P148 and moves P120 and P143 by only 0.255 and 0.304 m along the line. [Author's 1425-pixel-wide figure](https://live.staticflickr.com/65535/55674462159_8f3d9ea5d6_h.jpg), [protocol and code](https://www.accadradinuovo.com/Lab/giza_sar/sette_filtri/linea_intera/line_test_3dec_en.zip), [frozen geometry](https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json)

Goodman and Lehner's GPMP controls agree with the author's map coordinates. The grid tie differs at each end by only 0.06 m east and 0.29 m north. Their ground heights are 60.44 and 46.49 m in the Alexandria datum. The author's heights are 75.855 and 61.905 m above the ellipsoid. The 15.415 m change is almost the 15.457 m local EGM96 geoid separation. Their Fig. 2.29 places GCF6 on a rock shoulder **east of the tunnel**, confirming that the benchmark and entrance are separate. The line's plan bearing is 105.23°. [Goodman and Lehner, figs. 2.28-29 and table 3.1](https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations), [GPS tie to GPMP grid](https://www.aeraweb.org/wp-content/uploads/2019/10/AG19_1.pdf#page=19), [EGM96 grid documentation](https://github.com/OSGeo/PROJ-data/blob/master/us_nga/us_nga_README.txt)

The AERA north edge lies 7.71, 3.51, 2.96 and 2.85 m south of P0, P120, P143 and P148. The south edge lies 17.54, 12.80, 12.33 and 12.24 m south. A line down the middle of the road needs a varying offset of about 8-13 m south. The HD3D slope break near the shaft varies by several metres along the northern edge. It supports a verge location at this scale. It cannot distinguish a ledge from its sloping foot in every metre bin. A geodetic chord and the native straight pixel line agree to within 0.66 azimuth and 0.93 range pixels in the frozen comparison. This checks placement and leaves the author's per-position height reference unverified. [AERA GPMP map, p. 3](https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf#page=3), [public HD3D mesh](https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0), [geodetic comparison code](https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/line_extent.py)

Canini also documents three earlier parallel-range runs 3-11 m north of the author's line. The December X50 package calls out flanks and separate control lines. Seyfzadeh's X33 drawing that says the architecture moved 15 positions west moves the overlay. These sources give no basis for changing the X50 sample path. [Canini, 3 December line comparison](https://www.accadradinuovo.com/Lab/giza_sar_verifica.html), [author's X33 westward overlay drawing](https://www.flickr.com/photos/manu_seyfzadeh/55672882447/)

</details>

<details>
<summary>Independent pin-image and portal checks</summary>

I tied the illustrated pins to Esri imagery using five visible cuts and small structures. Both pins and the entrance were withheld. Fit errors were 0.7-1.4 m and leave-one-out errors were 1.0-2.6 m. The GCF6 pin projects 1.6 m east and 1.6 m north of the written coordinates. The GCF5 pin projects 3.8 m west and 5.0 m north. The latter is a long extrapolation from all five image anchors. The overview is consistent with a route on the north verge. The point of a drawn pin is a weaker locator than the written survey coordinates. [ARF endpoint image](https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris-Shaft-Line-1-1024x599.jpg), [Esri optical tiles](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer)

Skinner-Simpson's video frame looks north from the south trench toward the causeway. It shows the opening below the raised road and a small enclosure behind it. The modern overhead image shows a matching narrow dark trench south of a rectangular feature. I digitized its north end as the candidate entrance threshold. The outer end of the visible trench reaches P146.1 and 25.8 m south. The adjacent rectangular feature centres on P145.0 and 17.6 m south. There is no geodetic record of which edge is the excavation's threshold. The author's independent input point 35355 falls 0.77 m from the optical pick. This supports the location of the trench. It cannot fix which part of the trench corresponds to the 10.30 m architectural measurement. [1998 south entrance, close up](https://www.bibliotecapleyades.net/piramides/tumba_osiris/v11.jpg), [view from the same spot looking east](https://www.bibliotecapleyades.net/piramides/tumba_osiris/v15.jpg), [modern optical tile](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/19/216349/307487)

Hirayama and Moriya's fig. 2 labels the shaft and southern passage entrance separately on Hassan's plan. The plotted separation is about 9.4 m at the figure's scale. Independently, Hawass gives 10.30 m from the south entrance and 0.60 m from the west wall. Castel's scaled plan implies a passage bearing roughly 010° true. I translated both offsets from the same optical threshold. The result is 11-12 m south of the X50 line, near the southern side of the AERA causeway footprint. Moving the entrance pick to the outer trench end moves both estimates about 4.5 m farther south. Abbas et al.'s field layout also marks the known shaft at the causeway. Its overview is schematic and the plotted P-38 section has no surveyed endpoints in the paper. It provides no comparable metre-scale fix. [Hassan plan with modern labels](https://tamagawa.repo.nii.ac.jp/record/226/files/5_2017_153-171.pdf#page=4), [Castel plan and Hawass's distance](https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=11), [Abbas et al. figs. 3a and 11](https://www.jofamericanscience.org/journals/am-sci/am0802/026_8148am0802_168_174.pdf#page=3)

</details>

<details>
<summary>What the model can locate, and the remaining survey gap</summary>

The interactive model supplies exact offsets in its own provisional grid. Its 35355 south floor point is at P145.19, 21.98 m south. Its 35160 north edge point is at P143.24, 0.87 m north. Its passage envelope centre projects to P143.57, 10.61 m south. It places the Shaft A centre at P141.56, 1.74 m south, about 20.6 m from 35355. The architecture-based placements differ by +0.8 to +2.5 along-line positions and 9.2-10.5 m south. That difference concerns the architectural overlay. The X50 sample positions stay fixed. [Author's interactive model and embedded geometry](https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html), [author's side view with point labels](https://www.flickr.com/photos/manu_seyfzadeh/55673968501/)

In the public model, the vertical plane at the X50 chord crosses the upper shaft and first chamber envelopes. The main second- and third-level chamber envelopes start 6.2 m and 3.6 m north of it. Their projections overlap P131-P143 along the line. Thus a profile drawing can superpose positions along the line without a literal plane cut through all three envelopes. This geometric observation concerns the published model. The archaeological tie does not give surveyed room coordinates or explain the signal. [Author's geographically projected drawing](https://www.flickr.com/photos/manu_seyfzadeh/55674403700/), [model's plan and section views](https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html)

A total-station traverse or georeferenced excavation plan would resolve the difference. It should identify both passage thresholds and the Shaft A rim on the same GPMP grid as GCF6. A labelled record for points 35160 and 35355 would also test the model tie. Public Dash survey listings identify control monuments. They did not yield records for either numbered point in this check. The open HTML gives exact model inputs and calls their registration provisional. [Dash survey inventory](https://www.dashfoundation.org/Surveys-at-Giza.htm), [author's model](https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html)

</details>

<details>
<summary>Reproduce the calculation</summary>

Use Python and NumPy in this folder. The optical mosaic uses level 19 tiles with columns 307487-307491 and rows 216348-216350. Pixel coordinates count east and south from column 307487, row 216348. The two additional columns 307485 and 307486 display the western end. Their pixels have negative x in this frame. The source links and manual picks are in the script. The model's embedded geometry is read directly. The JSON retains the source links, point marks, withheld residuals and both coordinate conventions. Work performed 14 December 2026 UTC.

```sh
curl -fL 'https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html' -o osiris-model.html
python measure_placement.py osiris-model.html > placement.json
```

</details>

