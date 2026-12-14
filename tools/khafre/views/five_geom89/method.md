# Five upper Zeds in the authors' rotating Khafre model

The middle tower stands about **17 model-equivalent metres** from the center of the pyramid base. Two outer towers are **27–29 m** from that center, and two are **48–49 m** away. Seven views of the same rendering support this layout. [Conference video, 4688–4837 s](https://www.youtube.com/watch?v=x8QMW2i-iSA&t=4688s)

| Tower | x, y / radius from base center, m | Eaves x by y, m | Roof / bottom / tower height, m, 137 m rise | Roof / bottom / tower height, m, 143.5 m rise |
| --- | ---: | ---: | ---: | ---: |
| 1, far side, negative x | −25, +40 / 48 | 23 by 18 | 41 / 3 / 38 | 43 / 5 / 39 |
| 2, far side, positive x | +28, +41 / 49 | 20 by 16 | 42 / 7 / 36 | 44 / 8 / 37 |
| 3, room side, negative x | −27, −10 / 29 | 21 by 17 | 43 / 2 / 41 | 45 / 4 / 41 |
| 4, room side, positive x | +26, −10 / 27 | 21 by 17 | 42 / 6 / 36 | 45 / 8 / 37 |
| 5, middle | −1, +17 / 17 | 21 by 17 | 44 / 5 / 39 | 46 / 7 / 39 |

## Reference

Each pixel coordinate uses the 1280 × 720 source frame, starting at the upper left. The model's outline supplies four base corners and a centered apex. A 215 m square base sets the horizontal scale. Separate fits use 137 m and 143.5 m for the rise. The model's edges define the local x/y axes. The side adjacent to both pale rooms is negative y. Along that side, +x points from the larger room toward the smaller. z starts at the square outline below the pyramid. The video does not establish a surveyed compass orientation.

## Checks and limits

- Fit a pinhole pose and focal length separately for each frame. Principal point (460,451) approximates the center of the embedded rendering. The fitted anchors have **1.71 px RMS** residual at 137 m and **1.60 px** at 143.5 m. Focal lengths range from 356 to 655 pixels and 380 to 664 pixels respectively. The apex and square provide limited focal calibration, particularly in the high views.
- The rays from frames 4688 and 4705 approach the model about **79°** apart. Close frame 4837 is only about 4° away from 4705. Roof fits made without the target in a given frame yield about **2.5–6.4 px RMS** in the checked frames.
- Matched roof centers supply triangulation. Bottoms use the same vertical line as their roofs. The visible eave spans provide approximate rectangular footprints. The central roof in 4692 sits under the apex marker and was omitted. Frame 4837 has an obscured fourth base corner and tower 2. These missing features did not enter the fit.
- Camera sensitivity checks moved the principal point by ±8 px and tried common focal lengths of 480, 530, and 580 px. Varying the modeled eave-to-peak drop from 1 to 5 m was a further footprint check. Click sensitivity uses 24 small perturbations per rise. Approximate reading ranges are **2–3 m** for plan centers, **2–5 m** for elevations, and **2–4 m** for plan dimensions. The tower height ranges are widest where bottoms are obscured.
- The results scale the drawn exterior. The model provides no survey tie or independent calibration of its internal shapes. The measurements give no real cavity dimensions, internal open volume, compass position or proof of existence. No muon data enter the fit.

The companion anchor ledger records each input coordinate. The numeric export includes poses, residuals and sensitivity by tower. Run fit.py with NumPy and SciPy. Use ffmpeg with the source time in seconds to recreate the frames.
