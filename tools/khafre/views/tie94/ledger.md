# Khafre rendering registrations and modeling inputs

**Keep the casing alignment as the physical baseline.** A new north-edge crossing independently favors a correction of about **4.4–4.8 m west**, close to the tip tie's east-west correction. Its north coordinate comes from matching the visible base edge to the surveyed casing plane. That differs from the tip tie's **4 m south** displacement. The north-edge crossing remains a conditional route identification. A second surveyed surface feature is not identifiable in the rotating video. [Source frames](https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4688s) · [Survey of casing orientation, Table 3b](https://arxiv.org/pdf/1302.5622#page=19)

| Registration | Model yaw, degrees | Translation E, N, U, metres | Middle Zed radius / roof U, metres |
| --- | ---: | ---: | ---: |
| Casing square | −89.94 | 0, 0, 0 | 16.7 / 43.7–45.9 |
| Purple outer tip as lower entrance | −89.94 | −5.2, −4.2 to −3.9, +2.2 to +3.2 | 11.9–12.0 / 46.9–48.2 |
| New north-plane crossing, plan | −89.94 | −4.8 to −4.4, +0.12, 0 | 11.9–12.3 / 43.7–45.9 |
| New north-plane crossing, all coordinates | −89.94 | −4.8 to −4.4, +0.12, +3.6 to +5.5 | 11.9–12.3 / 49.2–49.5 |
| Dark block as Belzoni roof, secondary check | −89.94 | +0.8 to +1.0, +1.0, −0.5 to +1.1 | 17.6–17.7 / 44.8–45.5 |
| North crossing and unconstrained stripe yaw | −86.43 to −85.86 | +2.2 to +2.9, −0.8 to −0.7, +3.6 to +5.5 | 18.8–19.5 / 49.2–49.5 |

The two assumed rises are 137 m and 143.5 m. The rendering uses a 215 m square. E, N and U use true east, true north and height above the surveyed casing base. Yaw rotates local +x counterclockwise from east before translation. At casing yaw, local −x is north and +y is east to within the subdegree casing deviation. Width, apex and pose fits come from the exterior wireframe.

## New control and uncertainty

I picked the center of the thin purple stripe in seven views, away from its painted tip and away from the interior fork. Projected-line fits intersect the vertical plane through the model's north base edge. The survey counterpart is where the known lower passage crosses below that plane. The surveyed slope and present sill place it at **U −3.706 m**. The reconstruction of the missing original sill gives **−3.707 m**. [Maragioglio–Rinaldi, Tav. 8 section](https://giza.fas.harvard.edu/photos/88221/full/) · [Legon, Table II and note 7](https://rombergintegrali.org/pdf/legon/Khaefre.pdf#page=8)

- The casing tie leaves the stripe **4.4–4.8 m east** and **3.6–5.5 m below** this control. The dark block stays about **1.4 m** from Belzoni's plan center. The mouth tie moves the origin **6.5–6.7 m southwest** and worsens the dark-block fit. From the mouth tie to the crossing tie, the origin moves **4.1–4.4 m nearly north** and **1.3–2.3 m up**. These are disagreements between model controls on the same scale. [Belzoni plan, Tav. 10](https://archive.org/details/Maragioglio_5-2)
- Alternative pinhole projections and plane fitting give roughly **3.0–4.8 m west** and **0.8–6.4 m up** for the crossing. Perturbed pixels widen the 10th–90th percentile envelopes across the two rises to **3.3–5.8 m west** and **−0.8 to +8.4 m U**. These are sensitivity ranges, and they omit uncertainty about what the artist intended the stripe to represent.
- The new short interior stripe samples alone fit a slope of **10.6–13.1°**, with route yaw weakly identified. Imposing the survey’s **21°40′** slope and casing heading raises stripe reprojection RMS by only **0.02–0.03 px**. The earlier wider picks gave a nominal ~21°. The new fit supports using the casing survey for yaw, with the route-only fits as stress cases.

## Inputs for modeling

Use **−89.94°** and the five fixed-orientation translations in the JSON. A horizontal shift radius of about **8 m**, with vertical sensitivity **−1 to +9 m**, covers the fixed-yaw cases and their approximate reading uncertainty. For a separate route-only stress test use **±2° and ±4° about the north crossing**. This keeps that crossing fixed. With a pivot about 109 m from the center, a 4° turn changes translation by about **7.6 m**, even before any other offset. Under that ±4° sweep the central roof radius is about **4.6–19.7 m**. The JSON also records the deliberately wider ±8° cases. Such rotations are sensitivity tests against the well-oriented casing.

A physical east-west reflection keeps local −x pointing north while reversing +y from east to west. It reverses the stripe-only yaw correction around the casing yaw and requires about **30 m eastward** to match the lower tip. The west branch then points east and lands near E 27 m. A mirrored screenshot is a different case. Undo the pixel flip before fitting. The projection identity check differs by less than 3 × 10⁻¹³ pixels. The surveyed westward branch fixes the geographical handedness. [West branch, Tav. 9](https://giza.fas.harvard.edu/photos/88222/full/)

The exact pixel selections, per-frame camera positions and rotations, registration rows, pairwise residuals and simulation presets are in the companion JSON files. The calculation uses only geometry from the rendering and published surveys.
