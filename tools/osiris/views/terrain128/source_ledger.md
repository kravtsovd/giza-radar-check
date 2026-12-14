# Surface height along the Osiris comparison line

In the P120-P148 interval, the centre track of the public 3D surface runs **0.29-0.86 m below** the frozen straight line. The median difference is **-0.63 m**. Moving the sampled track up to 10 m sideways gives a range of **-1.61 to +0.63 m**. Over the full P0-P148 track, the centre surface falls **up to 4.20 m below** the line. A single vertical correction would miss that change. [ArcGIS surface geometry](https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0), [frozen line coordinates](https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json)

| Span | Centre surface height, EGM96 | Centre surface minus line | Medians at -10, -5, 0, +5, +10 m |
|---|---:|---:|---:|
| P0-P148 | 46.00-59.23 m | -4.20 to -0.29 m | +0.08, -0.63, -2.60, -2.28, -1.82 m |
| P120-P148 | 46.00-48.52 m | -0.86 to -0.29 m | +0.47, +0.21, -0.63, -1.18, -1.33 m |
| P149-P249 extension | 37.61-46.06 m | -0.26 to +0.73 m | +0.76, +0.60, +0.37, -0.33, -0.71 m |

Positive offsets move north. The centre track lies outside the north edge of the mapped causeway. The -10 m track stays within the mapped causeway, where its surface differs from the frozen line by **-0.23 to +0.99 m** across all 250 positions. Where the causeway spans the access passage, the mesh represents the exterior top surface. The passage floor and shaft entrance have separate elevations. [AERA vector survey map, p. 3](https://www.dashfoundation.org/downloads/archaeology/as-published/Aeragram12-2_Alignmments.pdf#page=3), [Hawass's excavation plan, fig. 1](https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=11)

<details>
<summary>Heights, independent controls and their limitations</summary>

**Reference heights.** The frozen line interpolates straight through three-dimensional Earth-centred coordinates. Its endpoints are GCF5 and GCF6 at ellipsoid heights 75.855 and 61.905 m. Station GCF6 falls at P147.685. P148 is already 0.315 nominal metres beyond it. P249 extends the same chord. All 13 stored comparison coordinates match the original calculation exactly. The endpoint difference of 13.950 m is the same as in the Giza survey. [Frozen design](https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json), [Goodman, Giza Reports, table 3.1, p. 101](https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations)

ArcGIS heights use EGM96. The local geoid is **15.4571-15.4578 m above** the WGS84 ellipsoid. Add this number to mesh heights for comparison with the chord. The endpoints convert to **60.397 and 46.448 m** on EGM96. The historical field survey reports **60.44 and 46.49 m** above its Alexandria datum. Those numbers agree within 0.043 m at both endpoints. That agreement concerns height references. It does not establish centimetre accuracy for the surface mesh. [NGA geoid model](https://earth-info.nga.mil/?action=wgs84&dir=wgs84), [PROJ EGM96 grid documentation](https://github.com/OSGeo/PROJ-data/blob/master/us_nga/us_nga_README.txt), [EGM96 grid file](https://cdn.proj.org/us_nga_egm96_15.tif)

**Independent surface gradient.** The 2011 AERA map has 22 consecutive 1 m contour crossings on the -10 m track. Their printed elevations are absent. Between the first and last crossings, P8.50 and P241.11, the map implies a 21 m drop. The mesh gives a **20.94 m** drop. Setting the first crossing to zero leaves differences of **-0.31 to +0.58 m** at the remaining crossings. The comparison tests the change in height, without estimating the absolute zero of the printed contours. The historical 1 m contours came from MHR topographic mapping. The AERA geographic database also used field survey information. [AERA map](https://www.dashfoundation.org/downloads/archaeology/as-published/Aeragram12-2_Alignmments.pdf#page=3), [1 m contour legend, AERA Map 1](https://www.aeraweb.org/wp-content/uploads/2022/09/AERA_Object_Typlogy.pdf#page=6), [contour digitization](https://gizapyramids.org/static/pdf%20library/lehner_sphinx_1992.pdf#page=20)

**Absolute height checks.** At the survey points, mesh minus historical Alexandria height is -1.28 m at GCF5, -0.42 m at GCF6, -0.64 m at GCF2 and -0.59 m at GP10. A nearby quarry point GCF4 gives -1.58 m. Other quarry edges show larger changes across 3 m samples. Datums, point placement and mesh smoothing can contribute to these differences. Allow about **1-2 m** on steady open surfaces as a practical comparison range. The mesh has no published local accuracy, so this is not a statistical uncertainty. Use the separate offset profiles beside abrupt breaks. In P120-P148, the five tracks differ by **1.54-2.08 m** at the same position. The centre triangles there have a median longest horizontal edge of 3.40 m and a maximum of 4.81 m. [Survey station ground descriptions and elevations, figs. 2.24-2.29 and table 3.1](https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations), [ArcGIS item record](https://www.arcgis.com/sharing/rest/content/items/361144e4d2684049bc840117bd5dfdd5?f=pjson)

</details>

<details>
<summary>Map position and surfaces sampled</summary>

The AERA page was tied through the printed GPMP grid and the GPS survey of Khufu's summit. Nine unused survey station symbols match the converted ground positions within **0.49-0.67 m** on paper. This checks the paper map transformation. The exterior mesh has its own horizontal uncertainty. The mesh's sharpest local northward drops at P10-P80 lie **0.29-2.54 m north** of the drawn causeway edge. The drops are weaker within P120-P148, where the selected slope breaks lie **1.01-4.35 m north** of that edge. These are local terrain matches rather than a unique registration. The nearby benchmarks are small disks. Their heads cannot be picked as objects in the mesh. I applied no horizontal shift. [AERA survey map](https://www.dashfoundation.org/downloads/archaeology/as-published/Aeragram12-2_Alignmments.pdf#page=3), [summit GPS, pp. 19-20](https://www.aeraweb.org/wp-content/uploads/2019/10/AG19_1.pdf#page=19)

The mapped north edge sits at offsets **-7.71 m at P0**, **-3.51 m at P120**, **-2.85 m at P148** and **-0.52 m at P249**. The final edge separation is below the local plan uncertainty. A public optical overview also shows the centre trace near the north verge and -10 m on the lighter causeway surface. The simple classification is causeway top, verge and adjacent ground. Small walls, features and vegetation can still affect the uppermost triangle. The elevation of the roofed passage floor cannot be recovered from these samples. [Optical overview and map extent](https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?bbox=31.124%2C29.974%2C31.136%2C29.983&bboxSR=4326&imageSR=4326&size=1600%2C1200&format=jpg&f=json), [Hawass's causeway passage description](https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=12)

</details>

<details>
<summary>Reproduce the measurements</summary>

The ArcGIS item was created in June 2025. Its public item and service metadata do not identify capture date, sensor or source images. The code reads only the needed leaves of the mesh. It projects each triangle into the horizontal plane and interpolates height where the sample falls inside. It selects the highest face where several faces overlap. It does not read basemap elevations or textures. All 1,250 primary samples returned mesh elevations. The extra transverse samples check the location of the slope break. [ArcGIS public service](https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0), [I3S triangle format](https://github.com/Esri/i3s-spec/blob/master/docs/1.10/geometryBuffer.cmn.md)

Run in this directory with Python, NumPy, Pillow, Requests and PyMuPDF. Fetch the author PDF only for the contour comparison. The JSON files retain exact inputs, coordinates, surface classifications and mesh tile hashes. Analysis date was 14 December 2026 UTC. [Author's PDF mirror](https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf)

```sh
PYTHONDONTWRITEBYTECODE=1 python measure_surface.py > profile.json
curl -fL 'https://irp.cdn-website.com/ef20729f/files/uploaded/Aeragram12-2_Alignmments.pdf' -o map.pdf
PYTHONDONTWRITEBYTECODE=1 python compare_aera.py map.pdf > aera.json
```

</details>
