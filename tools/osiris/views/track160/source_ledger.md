# Osiris Shaft - independent map audit

Checked 14 December 2026 UTC. The [fixed test](https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7691699349) and [amendment](https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7691761591) give **no preferred shaft line**. The two primary lines and the secondary line each lost to the center in all eight shallow comparisons. A common depth correction did not change that result. The maps do contain a partial pattern 5 m north. It depends on how the references and levels are combined.

## Frozen comparisons

All 64 reports agree with a separate implementation. This covers 192 three-level evaluations, 14,208 strip sums, 3,072 rival counts and 32 reference overlap reports. The largest numerical differences were 2.28e-13 for sums and 5.56e-17 for scores, rounded up. The secondary comparison was calculated separately. The center passed two broad checks and three local checks out of four. No southern candidate passed the deeper test. Every run-10 score for their two deeper B intervals was zero.

<details open>
<summary>All eight lines and settings</summary>

| Line north of chord | Fixed broad /4 | Fixed local /4 | All broad /8 | All local /8 | B level 1 mean range | B deeper pass /8 |
|---|---:|---:|---:|---:|---:|---:|
| Original chord | 4 | 4 | 8 | 8 | .298-.315 | 0 |
| 0 m | 2 | 3 | 5 | 5 | .118-.266 | 0 |
| -1.74 m | 0 | 0 | 0 | 0 | 0-.165 | 0 |
| -11.5 m | 0 | 0 | 0 | 0 | 0-.034 | 0 |
| -10 m, secondary | 0 | 0 | 0 | 0 | 0-.062 | 0 |
| -5 m | 0 | 0 | 0 | 0 | 0-.201 | 0 |
| +5 m | 0 | 0 | 0 | 0 | 0-.017 | 0 |
| +10 m | 0 | 0 | 0 | 0 | 0 | 0 |

</details>

At 0 m, fixed 66-row references lost to 19 and 9 of 165 disjoint strips. The best strips started at P39 and P48. Both fixed signed-reference settings won at P124. One fixed local test missed by 0.15 m. Its peak was P145 at 12.05 m. The best score inside the window was 75.51% of that peak. With moved 66-row references, both peaks were P146 at 11.95 m. At 11.90 m the score still reached 99.9866% of the peak. The latter two misses are sensitive to the boundary.

B uses P137-143 at 9.4-11.9 m for the shallow comparison. The local peak check uses P139-147. A peak anywhere on the map cannot subtract from the fixed rectangle mean. No B map passed both axes for level 2, level 3 or their equal average. Ties count against the site. At most 11 of 237 horizontal and 1 of 36 vertical rivals may match it. The old three-level B rule passed once on the chord, duplicated under moved references. Level 1 supplied 99.05% of its summed level means.

<details>
<summary>Where the deeper pattern disappears</summary>

Each row below averages the same four reference choices. Entries give mean scores for B levels 2 and 3. The open maps already retain only the best positive fit. The ratio filter can replace that fit with a different window. The next two columns require consecutive positive positions at the same depth.

| Line | Open | Axis ratio above .3 | Run 5 | Run 10 |
|---|---:|---:|---:|---:|
| -1.74 m | .18396 / .06037 | .05758 / .00427 | .01395 / .00082 | 0 / 0 |
| -11.5 m | .10514 / .03301 | .02979 / .00974 | .01007 / .00363 | 0 / 0 |
| -10 m | .11671 / .04904 | .05225 / .01059 | .04498 / .00740 | 0 / 0 |

At run 10, all 24 deeper means on these lines are zero before ranking. At -11.5 and -10 m, both moved-reference maps have zero support across P131-143 at every sampled depth from 0.10 to 50 m. No depth shift can produce a strict shallow win there. At -1.74 m, all four run-10 maps retain some support near 12.65-14.80 m. Three have nothing deeper than 15.55 m on P131-143.

At run 5, remove every horizontal rival that overlaps P131-143. Of 213 remaining, at least 85, 73 and 48 strictly beat the deeper average on the three respective lines. Even demanding that each rival match both levels simultaneously leaves at least 36, 25 and 21. The open maps still have at least 35, 81 and 81 strictly better disjoint deeper averages. A single adjacent maximum cannot explain these losses.

There are individual successes. On -10 m, fixed signed references and run 5 give zero vertical rivals for level 2. Yet 27 horizontal rivals match or beat it. On -1.74 m, moved 66-row references and run 5 give one vertical rival for level 2, but 37 horizontal rivals. At -11.5 m, moved signed references and run 5 give zero vertical rivals for level 3, but 77 horizontal rivals.

</details>

<details>
<summary>Depth origin and uncertainty - separate sensitivity checks</summary>

The [line design](https://github.com/kravtsovd/giza-radar-check/blob/main/tools/osiris/design.json) joins GCF5 and GCF6 in Earth-centered coordinates. Stations use 75.855 and 61.905 m above the ellipsoid. I independently inverted the chord coordinates and checked all 96 saved height markers. The largest discrepancy was below 1e-9 m. The projection records contain 2,297 different image centers. At P143 the center changed from (40353, 13405) to (40353, 13412) in azimuth, range order.

The [mesh metadata](https://tiles.arcgis.com/tiles/hjlmj6DTJ3YhmS5m/arcgis/rest/services/Giza_Plateau_HD3D/SceneServer/layers/0?f=pjson) specifies [EGM96 height](https://epsg.io/5773). The profiles already include [geoid separation](https://cdn.proj.org/us_nga_egm96_15.tif). The exterior top is distinct from the passage floor. Over P137-143, exterior height minus chord ranges from -0.857 to -0.726 m on the center line. The three southern candidates give -0.290 to -0.109, +0.534 to +0.656 and +0.486 to +0.607 m respectively.

The terrain calculation changes sampled image positions. The fit uses the same phase scale at each corresponding chord step. It has no added absolute elevation term. A shift therefore needs a physical assumption. For the same target elevation, downward depth increases when the local origin rises. I used `d_new(P) = d_old + h_local(P) - h_reference(P)`. Each original 5 cm sample was linearly interpolated at its shifted depth. All controls received the same rule.

The [3 December package](https://www.accadradinuovo.com/Lab/giza_sar/sette_filtri/linea_intera/line_test_3dec_en.zip), PROTOCOL_EN.md and sagome.py, distinguishes three sets of boxes. A follows X50 drawings, B follows X33 drawings and C starts at the passage floor. The [public model](https://archaeologicalrescue.org/wp-content/uploads/2026/11/Osiris_Shaft_Interactive_3D.html) assigns 44.799 m to the south floor and labels the height reference approximate. The north point at 46.613 m is explicitly separate from the floor. [Giza Reports, table 3.1, p. 101](https://www.academia.edu/36669448/Giza_Reports_Vol_1_Project_History_Survey_Ceramics_and_the_Main_Street_and_Gallery_III_4_Operations) gives 60.44 and 46.49 m for the survey marks. Both differ from the chord heights by 15.415 m. Assuming that field reference puts the model floor at 60.214 m above the ellipsoid. Assuming EGM96 instead gives about 60.2564 m. Neither tie is a verified floor survey.

At P140 the chord lies 2.4168 m above the first assumed floor. Thus the C interval of 6.97-9.62 m becomes 9.39-12.04 m below the chord. This is close to B already. Adding the full floor offset to B would risk counting it twice.

| Assumed origin | Best -1.74 m margin over center | Wins over center, each southern candidate |
|---|---:|---:|
| B unchanged | -.07556 | 0/8 |
| B chord by P | -.04714 | 0/8 |
| B exterior center by P | -.04426 | 0/8 |
| B chord plane at P140 | -.04344 | 0/8 |
| B center plane at P140 | -.05287 | 0/8 |
| C floor, field tie | -.05167 | 0/8 |
| C floor, EGM96 tie | -.04806 | 0/8 |

I allowed a further common depth shift anywhere from -2 to +2 m. This is a sensitivity range, with no calibrated confidence level. Linear interpolation makes the margins piecewise linear. I checked the interpolation knots and intervals split by every pairwise crossing. No southern candidate beat the center in any setting in the table.

An even more favorable bound lets each position, line and setting choose its own shift within that range. I maximize the candidate and minimize the center separately. For B relative to the chord, -1.74 m could then beat the center in at most seven settings. Fixed signed references at run 10 still miss by at least .04270. At -11.5 and -10 m even this bound allows zero wins. For deeper B relative to the chord and C relative to the field floor, I also expanded each end by four positions. No run-10 candidate map has any level-2 support even within these enlarged bounds. These bounds apply to the existing maps only. A different height in the original projection could select different radar samples.

</details>

<details>
<summary>Independent excavation section and staggered chambers</summary>

[Hawass, p. 381](https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=12) gives 9.62 m for Shaft A and places its entrance in the passage floor. [Castel, figure 2, p. 382](https://www.gizapyramids.org/static/pdf%20library/hawass_fs_oconnor.pdf#page=13) puts zero at the top of the causeway. It marks rock at -5.90 m and M2 at -9.62 m. These labels alone do not resolve how the text and section relate.

As a sensitivity check I used selected room labels in the section. I kept B's horizontal spans and used 7.54-10.50, 21.21-24.30 and 30.60-33.45 m. These are approximate envelopes, excluding the lower trench. I tested local depths, the -10 m road profile and its P140 elevation. The shallow comparison again gave zero wins for all candidates. Allowing a further common shift of up to 2 m yielded at most three wins in eight. A relative to the chord gave two wins for -11.5 m at zero extra shift. None of these exploratory checks replaces B.

The model's rooms also move sideways. I projected the vertex means of chambers A, B and I onto the cross-track direction. Anchoring Shaft A at -1.74 m puts those centers near +3.90, +9.97 and +8.74 m. The closest available lines are +5, +10 and +10 m. On C with the field tie, 6, 0 and 3 of eight scores were positive respectively. Moving the whole plan to -11.5 or -10 m gave three positive means together in only one setting each. Positivity is a necessary condition, far weaker than winning the controls. The nearest lines leave the exact sections and other rooms untested.

</details>

<details>
<summary>The strongest partial result is north of the tested shaft locations</summary>

At +5 m, A passed the old three-level rule with fixed 66-row references and run 5. With fixed signed references and run 5, the deeper average had 7/237 horizontal and 0/31 vertical rivals. The individual levels had 13 and 26 horizontal rivals. Removing overlapping positions still leaves 11 and 19 of 213. The cutoff there would be 10. No setting of A, B or C passes the separate and joint depth rules together, even after this exclusion.

For A at +5 m, the best disjoint deeper average occurs 24 positions farther along the line in all eight settings. Under fixed signed references, its level 2 score is .21170 and level 3 is zero. The site itself gives .11838 and .05719 at run 5. A large single level can therefore outrank a more even pair. In six of eight settings no disjoint rival matches both site levels simultaneously. This statement also holds for the vertical shifts in those six settings.

As an explicit post hoc check I used the geometric mean of levels 2 and 3. It becomes zero if either mean is zero. For A at +5 m, horizontal rival counts were 6, 11, 4, 4, 42, 237, 10, 27 out of 237. Vertical counts were 0, 0, 0, 0, 0, 31, 0, 0 out of 31. Five settings passed both 5% cutoffs. C at +5 m passed twice. No other line and shape combination passed this alternative. I checked all three shapes on all eight lines.

On +5 m, the fixed 24 by 32 pixel center windows overlap reference windows at 21/29 and 20/29 site positions. Maximum shared areas are 64.58% and 82.03%. The moved references have zero such overlaps. The larger 128 by 128 windows still overlap. This shows dependence and leaves its causal contribution unresolved.

**Next test.** Freeze independent survey ties for the passage floor, road and individual chamber polygons before another acquisition is scored. Project the chamber footprints separately. Keep both the shaft-line rule and the new footprint test. Include +5 m and its 24-position rival as explicit controls. Use reference windows outside the target windows and check support before ranking. Retain the individual levels alongside any joint score. Apply the same search to every matched control, then confirm the selected statistic on an independent pass. The present data cannot validate a rule selected from their own results.

</details>

<details>
<summary>Reproduction and limits</summary>

Run `python audit.py MAPS_DIRECTORY terrain_lines.json --output evidence.json` with Python and NumPy. The map directory supplies the nominal result JSON and 30 nominal map archives. The script reads the published numerical design, as transcribed in its constants. It imports no study modules. It checks the terrain hash, the thresholded maps, the run filters, the reported scores and the decisions. I also compared 2,112 translated scores against direct sample interpolation. The maximum difference was below 7e-17. The two source scripts match the [amendment hashes](https://github.com/kravtsovd/giza-radar-check/issues/38#issuecomment-7691761591) after removing local comment prefixes. Input hashes and source URLs are recorded in the JSON.

Trial order is fixed 66-row, fixed signed, moved 66-row, moved signed. Each uses runs 5 then 10. The chord repeats fixed references under the moved label. This gives 60 distinct input and run combinations from one acquisition. Center adjacent strip correlations range from .9942 to .9971. The 5% rule ranks dependent shifts. These fractions cannot support a binomial confidence interval. The audit covers scoring and stored geometry. It does not repeat image formation, fit raw radar data, survey the floor or identify a physical cause.

</details>
