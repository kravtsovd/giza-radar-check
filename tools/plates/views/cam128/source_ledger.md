# Giza SAR - Camelia source check

Checked 14 December 2026 UTC. **The third deposit is [18196992](https://zenodo.org/api/records/18196992/files).** The [registration history](https://api.datacite.org/dois/10.5281/zenodo.18157411/activities) and the removal notice both identify v3. The [second deposit](https://api.datacite.org/dois/10.5281/zenodo.18192407/activities) and [v3](https://api.datacite.org/dois/10.5281/zenodo.18196992/activities) describe code and processed outputs. Zenodo removed all three on 3 May. File lists now return HTTP 410 for [18157412](https://zenodo.org/api/records/18157412/files), [18192407](https://zenodo.org/api/records/18192407/files) and [18196992](https://zenodo.org/api/records/18196992/files). The declarations survive. The files and their contents remain unverified.

## What can be traced

- [Camelia, §§4.1-4.3, Figs 1-4 and Tables 1-2](https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau) describes public renderings and assumes a 1,200 m span. The two 8C views show one product. Their reported pitches differ by 7.9 nominal metres, 60.2 versus 52.3. The text gives no matching input hashes.
- [Spoleto, 27 July 2025](https://www.spoletolistica.com/giza-la-punta-delliceberg/). [Biondi at 1:01:10](https://www.youtube.com/watch?v=JUdocRQ7NyQ&t=3670s) shows the layout described for Fig. 1. The composite carries metre ticks. The horizontal, vertical and oblique panels use pixels. Its identity with the KP25 crops remains open. The [organizer's research link](https://www.spoletolistica.com/wp-content/uploads/2025/04/Evento-Giza_RemoteSensing-v2.pdf) points to the 2022 Khufu paper.
- [March 2025 abstract, p. 6](https://fightingmonarch.com/wp-content/uploads/2025/04/official-khafre-project-press-release.pdf#page=6) embeds an eight-feature image 642 pixels wide. Table 5 spans 904 pixels from −441 to +463. That specific raster cannot supply 4a at native scale. See the [wide slide](https://opusmagnum.org/wp-content/uploads/2025/07/Screen-Shot-2025-04-19-at-7.37.03-PM.png) and [single-feature variants](https://opusmagnum.org/wp-content/uploads/2025/07/Screen-Shot-2025-04-19-at-7.37.29-PM.png). Neither establishes the exact crop.

## What changes a replication

[The indexed paper text](https://www.academia.edu/167376646/Boundary_induced_phase_locking_and_guided_helical_modes_in_SAR_Doppler_tomography_of_the_Giza_Plateau) is readable. No original page image confirmed Eqs. 26, 28 and 29. With the angular factor in §§8.2-8.3, a half-turn at mode 2 gives +1. Eq. 29 in that text gives −1. Eq. 34 and §9.8 repeat the mode choice. Attribute this conflict to the readable text pending a page check.

Section 5.2 makes pitch independent of lateral sampling. Sections 5.4 and 6.3 select the split favouring opposite phases. Repeat that search in every control. Figure 5 describes samples 6-16 without clustering. Appendix B.8 clusters samples 6-10 around an expected eight. Resolve which stage produced the reported centroids.

No accessible matching code, CSV, exact input or page facsimile surfaced in the checks recorded in `evidence.json`. Index coverage is incomplete. Several Common Crawl and OpenAIRE probes failed.
