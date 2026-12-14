# Umbra shaker records - time and displacement signs

Checked 14 December 2026 UTC. **Use a forward FFT from these six complex images.** Read centred azimuth bins in increasing order for tests **2, 4, 5, 8** and decreasing order for **3, 9**.

## Signed observations

Each speed below is the change in slant range per second for an apparent shift of one positive image column. Positive means farther from the sensor. These first-order factors apply at the reference angle. The two times mark the edges of the retained azimuth band at the central range frequency. They are seconds from collection start.

| Test | Look | Time at low bin | Time at high bin | Away, mm/s per pixel | Toward, mm per positive radian |
|---|---|---:|---:|---:|---:|
| 2 | Left | 1.360 | 6.798 | +2.2703 | 2.4561 |
| 3 | Right | 7.436 | 1.462 | −2.0663 | 2.4556 |
| 4 | Left | 4.741 | 20.820 | +0.7659 | 2.4498 |
| 5 | Left | 4.688 | 20.692 | +0.7694 | 2.4497 |
| 8 | Left | 1.770 | 9.758 | +1.5427 | 2.4514 |
| 9 | Right | 8.290 | 1.926 | −1.9448 | 2.4619 |

## What fixes the signs

1. [NGA defines the image-to-frequency sign](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/io/complex/sicd_elements/Grid.py#L157-L160). For −1, [SarPy uses FFT](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/processing/sicd/fft_base.py#L198-L242). [NGA MATLAB](https://github.com/ngageoint/MATLAB_SAR/blob/63f0401726840e82dadb7fdf937c7ec5603e70c5/Processing/IFP/PFA/pfa_inv_mem.m#L43-L87) uses the same sign and `k_az = k_rg tan θ(t)`. Use the full range frequency including its centre. An IFFT with unchanged bin labels reverses this clock. For even lengths, reverse frequency indices modulo N, preserving DC and Nyquist.
2. [NGA's CPHD convention](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/io/phase_history/cphd1_elements/Global.py#L261-L267) uses a separate sign for propagation. All six headers report −1. A positive extra range ΔR delays the echo by 2ΔR/c. Its phase change is −4πfΔR/c. Near the central ray, **positive residual phase means motion toward the sensor** for an isolated, correctly referenced reflector.
3. [NGA's PFA projection](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/geometry/point_projection.py#L198-L216) yields `ΔRdot ≈ SS_col × Δcol × θdot` here. At the reference angle `θdot ≈ −(v_sat · u_col)/R`. A positive column points against flight in the four left looks. [Laika et al., Eq. 9](https://www.isprs.org/proceedings/xxxvi/part7/PDF/084.pdf#page=2) explain why approaching objects appear ahead along flight.
4. [Vattulainen et al., Fig. 1 and Eq. 2](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=3) take azimuth along flight. The minus sign fits increasing range as positive. [Fig. 8c](https://strathprints.strath.ac.uk/95237/7/Vattulainen-etal-IEEE-Access-2026-Assessment-of-spaceborne-SAR-micro-motion-measurement.pdf#page=8) draws the radial arrow toward the sensor. Those drawings alone cannot fix the polarity of the published traces.

## Independent geometry check

[Umbra open data, CC BY 4.0](https://registry.opendata.aws/umbra-open-data/). The [six records](cphd_scene_checks.json) include public URLs, byte offsets, file sizes, ETags, range hashes, timing, frequency bounds and per-vector coordinates. [Signed factors](sign_table.csv) use native row and column directions.

For each record, three pulse metadata rows were sampled at 35%, 60% and 85% of the vector index span. Project the mean transmit and receive position onto the image plane along the focus normal. Compare its [polar angle](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/sarpy/io/complex/sicd_elements/PFA.py#L187-L228) with the stored polynomial at the mean time. All 18 differences were below 5.60 × 10⁻¹⁰ radians. The derivative keeps its sign across each processing interval.

A second check moved the reference point one column either way. Differencing orbital ranges at ±5 and ±50 milliseconds reproduced the signed factors within 0.00000025 mm/s. Agreement checks geometry within related products. This check used no echo samples and does not establish sensor polarity independently of metadata.

The [official registry links](https://github.com/ngageoint/sarpy/blob/19a6ca3b8cc2e268b58ecf2523bd25c327a0a58c/README.md#L30-L45) timed out twice. The cited NGA implementations and the published paper were inspected directly.
