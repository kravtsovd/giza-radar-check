# Independent audit of the Khafre arbitrary-shape bounds

At 70% air, three of the four tested alignment and background pairs rule out an improvement over the zero-air fit within the model. The fourth pair, base alignment with a quadratic background, has a feasible air arrangement that improves the fit. The result holds at both angular resolutions tested. It concerns a 20 m box at 270°, with the stated detector position and a 2° Gaussian response. [Test plan](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686657837), [Geometry and reference bearings](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686493038)

| Alignment and background | 5×5 lower bound / example | 9×9 lower bound / example | Combined aperture and cone test, 5×5 / 9×9 lower bounds |
|---|---:|---:|---:|
| Base, scale and north gradient | +177.8405 / +177.8405 | +177.7210 / +177.7210 | +26.671 / +25.252 |
| Base, quadratic variation | −189.1498 / −189.1497 | −189.1816 / −189.1816 | −187.981 / −188.688 |
| Entrance tip, scale and north gradient | +681.3485 / +681.3485 | +680.9051 / +680.9051 | +80.260 / +81.344 |
| Entrance tip, quadratic variation | +310.2807 / +310.2807 | +310.1351 / +310.1351 | +12.191 / +12.666 |

Values are changes in squared, count-weighted error from the no-air fit. A positive lower bound settles the comparison for that model. A negative feasible example settles it in the other direction. The combined test column contains only bounds. The negative entries in that column are inconclusive. [Independent results and input hashes](results.json), [Calculator](check.py)

## How the certificate was checked

I rebuilt the box from the triangulated middle landmark and the two registrations. I intersected its six planes using slant distance and built the angular response from Gaussian bin integrals. The response is applied as a pair of linear maps. The backward map gives each ray's coefficient directly from the saved dual vector. The count arrays are the transcription of the 1970 paper's published figures. [Historical counts, Science pp. 836-837](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=5), [Geometry and input choices](https://github.com/kravtsovd/giza-radar-check/issues/37#issuecomment-7686657837)

Let $B$ be the expected count vector. Divide count differences by $\sqrt{B}$. Remove the chosen background terms from both residuals and signal. Denote the resulting residual by $r$. Let $t=SF$ be the projected model signal for ray excesses $F_i$. The loss difference is $\|t-r\|^2-\|r\|^2$. For any $y$,

$$
\|t-r\|^2 \ge 2y^\mathsf{T}(t-r)-\|y\|^2 .
$$

For a ray with rock path $L_i$, convert excess to air length using $\ell_i=L_i[1-(1+F_i)^{-1/p}]$, where $p=2.1$. An air segment holds the most volume at the far end of its permitted chord. For far distance $H_i$ and solid angle $\Omega_i$, the maximum is

$$
V_i(F_i)=\frac{\Omega_i}{3}\left[H_i^3-(H_i-\ell_i)^3\right].
$$

Its derivative is $\Omega_i(H_i-\ell_i)^2\,d\ell_i/dF_i$. Both factors that depend on $F_i$ decrease over the allowed interval. Thus $V_i$ is concave. Let $R$ be the minimum air in represented rays. The inequality $\sum_i V_i\ge R$ is necessary for the stated fill. Add $\lambda(R-\sum_i V_i)$ with $\lambda\ge0$ to obtain the bound

$$
\max\!\left(0,-2y^\mathsf{T}r-\|y\|^2+\lambda R+
\sum_i\min_{0\le F_i\le F_{i,\max}}\left[2(S^\mathsf{T}y)_iF_i-\lambda V_i(F_i)\right]\right)-\|r\|^2 .
$$

Each scalar objective is convex in $F_i$. I bracketed its minimum and used a lower tangent over the full interval. I constructed a feasible allocation by matching the required volume with outer-end segments. The eight comparisons agree with the saved bounds and feasible losses within $7\times10^{-7}$. The positive margins exceed the numerical differences observed here. [Power-law transfer, Science p. 838](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=7), [Independent implementation](check.py)

## Response checks and interpretation

- **Cone and aperture separately.** At 9×9, assigning zero response to every source ray outside 35° yields bounds of +186.518, −166.533, +573.772 and +270.792 in table order. A separate nine-position average over the tracking square gives +125.635, −206.848, +587.505 and +231.632. For each aperture position the calculation allows a different air arrangement. This enlarges the set of allowed signals relative to a single common shape under that sampled response. [Historical 35° search cone](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=8), [Detector layout, Lynch Fig. 4](https://www.osti.gov/servlets/purl/4426923#page=4), [Results](results.json)
- **Combined test.** I used the nine origins, a centered rectangular trigger approximation and zero signal from source rays outside 35°. In this variant the same stored certificate needs rescaling to give positive entrance-tip bounds. This step multiplies both $y$ and $\lambda$ by one nonnegative $k$. The scalar terms then scale linearly, and the term $-\|y\|^2$ scales quadratically. Maximizing this one-variable parabola gives the last column. It requires no new solver run. The entrance-tip result with a quadratic background retains a much smaller margin, +12.666 at 9×9. [Detector layout, Lynch Fig. 4](https://www.osti.gov/servlets/purl/4426923#page=4), [Results](results.json)
- **What the arbitrary shape means.** Each angular sub-bin may choose its own air length. At each aperture sample the test also allows separate choices. The freedom covers disconnected and data-selected arrangements in the finite model. The favorable base-plus-quadratic examples on the two grids are separately constructed. They establish feasibility in their respective calculations. They provide no common continuous reconstruction.
- **What the bound assumes.** It uses a fixed air-versus-limestone contrast, a fixed box and pose, fixed binned weights, and the stated response and error model. Reprojecting affine background terms within that model differs from allowing arbitrary angular backgrounds or a free multiplicative refit of every signal template. The real detector's full response, exact surveyed reference point, and count covariance are unavailable in these sources. The repeated grids and aperture stress support a conditional comparison. They supply no continuous or statistical exclusion limit. [Science pp. 834-839](https://www.lns.mit.edu/fisherp/AlvarezPyramids.pdf#page=3), [Lynch Note 685](https://alvarezphysicsmemos.lbl.gov/physics_pdfs/APM681-690.pdf#page=49)

The calculator runs in one thread and performs no multivariate optimization. It reads the geometry, entrance registration, count transcription, and two saved certificate files. Their hashes are recorded in the results. Paths can be passed to `check.py` explicitly.
