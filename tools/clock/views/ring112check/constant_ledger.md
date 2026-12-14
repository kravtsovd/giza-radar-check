# Constant-reflector bound audit

Both bounds are valid for the specified two-way phase model. The independent calculation reproduces all 32 site, block and radius cases. A constant scene within 10 mm of the pixel requires the following total absolute gain to match the unit injected waveform within 1e-4. [Registered protocol](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689071251).

| Imposed motion | Registered adjacent-pair lower bound | Tighter cap and tested lag lower bound |
|---|---:|---:|
| 1 mm | 378.55 to 2,014.84 | 431.38 to 2,058.86 |
| 10 mm | 4,276.53 to 20,618.49 | 4,326.93 to 20,660.52 |

Each range is across the 16 site-block combinations for the stated motion. Gains are in units of the inserted unit point echo. The tighter calculation is an additional check. It uses lag lengths of 1, 2, 4, 8, 16, 32, 64 and 128 pulses. The experiment supplies no corresponding gain or support bound for the real scene. [Numerical results](constant_result.json).

<details>
<summary>Two bounds on a stationary point</summary>

Let p and q be the two sensor positions for one leg at successive pulses, relative to the reference pixel. Let x be a fixed point with norm at most R. Let d be the distance between p and q. Let l be the smaller of their norms, with l greater than R. Write the rephased path as P(p,x) = |p-x| - |p|.

Taylor expansion in x gives P(p,x) = -p_hat dot x + r(p,x). The Euclidean norm has a positive semidefinite Hessian with operator norm at most 1/(l-R) along the displacement. Thus each remainder lies between zero and R²/[2(l-R)]. The difference of two such remainders is bounded by that same interval width. This gives the first cap

```
|P(q,x) - P(p,x)| <= R |q_hat - p_hat| + R²/[2(l-R)].
```

The second follows by integrating the unit rays along the path from x=0 to the fixed point. For nonzero a and b,

```
|a_hat - b_hat|² = (|a-b|² - (|a|-|b|)²)/(|a| |b|).
```

Apply it at the two shifted sensor endpoints. Both norms are at least l-R. The integrated cap is R d/(l-R). This proof uses endpoint ranges. It requires no lower bound along a hypothetical straight segment connecting the sensors.

Take the smaller valid cap per leg, sum the legs and multiply by k = 2 pi f/c. The phase phasor's chord is at most the phase change in radians. This gives a per-unit-gain chord cap q_i on each pulse interval. For any constant complex amplitudes with sum of magnitudes at most A, the scene chord is at most A q_i. A target known to uniform complex error epsilon therefore implies a gain lower bound of max[(|delta E_i|-2 epsilon)_+/q_i]. The summed variation bound is a q_i-weighted average of these individual ratios.

A time-varying amplitude budget requires A to bound the sum of magnitudes at each pulse. Then the minimum required coefficient variation is at least sum[(|delta E_i|-2 epsilon-A q_i)_+]. A single block-average amplitude budget would not justify this step.

</details>

<details>
<summary>Precision, carrier and positivity checks</summary>

The source uses k times the **two-way** distance change. Its negative propagation sign agrees with the injected waveform. A common conjugation leaves all chord bounds invariant. The frequency is the central CPHD bin, about 9.65 GHz in September and 9.60 GHz in October. It stays fixed within each block. The independent output also evaluates 9.60 GHz shared by both dates.

The code adds 1e-8 m to the sensor step and 1e-12 to the unit-ray chord. It subtracts 1e-7 m from the endpoint range. High-precision checks at the pairs selected by the observed maxima found errors in the adverse direction of at most 8.90e-17 m, 1.04e-16 and 8.71e-11 m respectively. The released numerical margins exceed these spot checks. They handle floating-point geometry and confer no allowance for ephemeris errors, clock drift or a changing calibration phase. Independent gain bounds agree within 6.6e-10 relative. The coefficient variation agrees within 7.8e-10 absolute. An additional 4,096 synthetic support and sensor combinations stayed within both caps.

The registered positive-floor version asks for each tested N at least 9. The constant-reflector script gives full-pulse variation only at N=25 for 1 mm and N=49 for 10 mm. The independent output covers N=9, 17, 25, 33, 41, 49 and 65. Across all sites the smallest observed positive gain is 0.106765 at N=9. Coefficient variation ranges from 543.57 to 3,052.04 at N=9, and from 6,298.38 to 34,226.38 at N=65. A static common floor cancels in every coefficient increment.

The positive coefficients obey exact sums of 1+N/3 and 1+2/3+N/9 for amplitude and amplitude squared. The derivative in angle has squared Euclidean norm m(m+1)/3, by discrete Fourier orthogonality for N=2m+1. Thus its sum of absolute values is at most sqrt[Nm(m+1)/3]. Multiplying by the sampled angular variation gives an upper bound on the coefficient variation. Neither amplitude sum measures received power for a coherent scene. The separate two-adjacent-point comparison and its interpolation error are in the [ring audit](source_ledger.md).

</details>

<details>
<summary>A stronger test for slow gain variation</summary>

The endpoint algebra also gives a tighter first-order cap. Keep the change of the two unit-ray vectors together before taking its norm. For one leg, the Hessian difference has operator norm at most 2d/(l-R)². To see this, split the Hessian into its inverse-range factor and its projection orthogonal to the ray. The reciprocal range changes by at most d/(l-R)². The difference of the two ray projectors has norm at most the unit-ray chord. Integrating the Hessian difference gives a residual cap R²d/(l-R)².

Any two sampled pulse indices give a chord inequality. The coefficient variation over that interval must cover its deficit. Intervals must be disjoint before adding deficits. With R=10 mm, A=100 and epsilon=1e-4, the original 1 mm variation bound is 8.34 to 72.35. The disjoint lag checks give 10.90 to 74.86. For 10 mm the original range is 156.51 to 806.48 and the lag range is 159.25 to 807.55.

Smoothness alone gives little separation. The ring gains are smooth trigonometric functions of the imposed angle. Set a quantitative gain-change limit from independent calibration or a physical scattering model. A uniform sum of gain-derivative magnitudes L implies an extra allowed chord of at most L times the interval duration. Use the same A, R, L and phase-error limits on held-out looks. Independently bound instrumental phase drift before attributing any rejected constant-scene waveform to motion. A rejected constant scene also leaves a time-varying stationary scene viable. [Ring construction and limitations](source_ledger.md).

</details>

## Reproduce

Use Python with NumPy and mpmath. The code uses only public pulse metadata and the archived model settings. No recorded pulse signal is loaded.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python3 check_constant.py \
  --work independent_work --plan independent_plan.json > constant_result.json
```

[Verification code](check_constant.py) and [results](constant_result.json).
