# Fixed-ring waveform check

The uniform bound is valid for the stated two-way, unit-amplitude phase model. A ring with prescribed real gains can approximate a moving point at any angle up to 10 GHz. A common static floor makes both scenes nonnegative while preserving their difference. The result establishes arbitrarily close waveforms within these model classes. [Registered ring check](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7689012203).

| Imposed radius | First tested N below 1e-6 | First tested N below 1e-12 | Worst high-precision sample error at the latter N |
|---|---:|---:|---:|
| 1 mm | 17 | 25 | 6.28e-21 |
| 10 mm | 33 | 49 | 3.23e-21 |

The independent numerical run used 33 pulses per site and block, including both endpoints. It tested low, center and high carrier frequencies and a separate high-precision pulse at each site. Its closest transmitter or receiver range was about 755 km. Independently reconstructed imposed two-way paths agree with the archived paths within 4.67e-10 m. No radar echo samples were read. See [code](check_ring.py) and [results](result.json).

<details>
<summary>Complex distance and interpolation proof</summary>

Take orthonormal real axes in the fixed ring plane. Let the moving complex coordinate be `x(z)=rho(cos(z) u + sin(z) v)`. For `z=theta+i y`, its real and imaginary parts have norms `rho cosh(y)` and `rho |sinh(y)|`. Let `p` be one radar position relative to the ring center. Write `a=p-Re(x)` and `b=Im(x)`. If `|p|>rho exp(h)`, then `|a|>|b|` on the closed strip `|y|<=h`. The bilinear squared distance `Q=(a-i b)·(a-i b)` has positive real part. The principal square root is analytic there and equals the physical distance on the real axis.

By Cauchy-Schwarz, `|Q|<=|a|²+|b|²`. The exact identity `(Im sqrt(Q))²=(|Q|-Re(Q))/2` therefore gives `|Im sqrt(Q)|<=|b|`. Apply that result to both legs. The complex echo is bounded by `M=exp(4 pi |nu| rho sinh(h)/c)`. The proof needs neither a far-field geometry nor an expansion in the ring radius.

Periodicity and a contour shift give `|fhat[n]|<=M exp(-h |n|)`. Sampling at `N=2m+1` nodes folds each Fourier order into its representative in `[-m,m]`. The difference between a Fourier term and its aliased term is at most twice the coefficient magnitude. The two geometric tails give the uniform bound

```
|f - I_N f| <= 4 M exp[-h (m+1)] / (1-exp(-h)).
```

The test separately optimizes the contour with the geometric-series denominator included. It evaluates the upper bound with directed rounding. For 1 mm, the bounds at N=17 and N=25 are 6.651e-11 and 8.911e-18. For 10 mm, the bounds at N=33, N=41 and N=49 are 2.988e-8, 4.560e-12 and 3.211e-16. Ordinary floating-point summation reaches its roundoff floor near 1e-14 in these checks. The high-precision calculation is required to probe smaller errors. [Trefethen and Weideman, §7, p. 409, Eqs. 7.18-7.19](https://people.maths.ox.ac.uk/trefethen/publication/PDF/2014_149.pdf#page=25) and [Chebfun's periodic aliasing derivation](https://www.chebfun.org/docs/guide/guide11.html).

</details>

<details>
<summary>Real and nonnegative weights</summary>

For real angle the Dirichlet weights are real. Discrete Fourier orthogonality gives `sum(w)=1` and `sum(w²)=1`. Their absolute values are at most one because each is an average of N unit complex terms. Negative values implement a field sign change. These are voltage coefficients in the scalar model.

At wrapped distance `d in [-pi,pi]` from a node, the weight is `sin(Nd/2)/(N sin(d/2))`. A negative lobe can only occur when `|d|>=2pi/N`. Its magnitude is therefore at most `1/[N sin(pi/N)]`. For N at least 9, the denominator is at least `9 sin(pi/9)=3.07818>3`. Thus adding one third to every gain makes every fixed node positive.

For that common-floor comparison, write the floor echo as `F=(sum_j f(a_j))/3`. The moving scene is `f(theta)+F`. The fixed scene is `sum_j(w_j+1/3) f(a_j)`. Their difference is exactly the original interpolation error. The floor changes the signal of the moving reference itself. The error stays normalized to the isolated unit echo. Full-scene relative error can be ill-defined near a coherent cancellation. The fixed gains sum to `1+N/3`, and their squares sum to `1+2/3+N/9`. Neither sum gives received power from a coherent superposition. The common floor grows with N.

A separate positive comparison keeps the isolated moving reference. Interpolate linearly between adjacent ring nodes with nonnegative weights summing to one. The interpolation error is bounded by `(2pi/N)² sup|f''|/8`. This holds for a complex waveform by its nonnegative integral remainder kernel. Put `k=2pi|nu|/c` and let `L` be the two-way path. Then `|L'|<=2rho` and `|L''|<=2rho+2rho²/(Rmin-rho)`. Consequently `|f''|<=(2 k rho)²+2 k rho[1+rho/(Rmin-rho)]`. At 10 GHz with Rmin=1 km, the coefficient of `1/N²` is at most 2.936 or 107.392 for 1 or 10 mm. This bound gives 1e-6 accuracy at 1,715 or 10,363 odd nodes. It requires no common floor. At N=65 the largest sampled linear errors were 3.43e-4 and 9.97e-3. Bounds apply to the angular and frequency continuum. Those sampled errors describe the tested finite geometry.

</details>

<details>
<summary>What can be inferred about motion</summary>

The construction excludes a uniform waveform separation between these model classes when arbitrarily fine rings are allowed. At any finite error tolerance, a large enough ring brings at least one fixed-location scene within that tolerance of the moving scene. For finite N the displayed error is generally nonzero. At one pulse, exponentials with distinct two-way paths are linearly independent on a continuum of frequencies. If the moving path differs from every node path, exact equality cannot hold across an open frequency band. Thus the result concerns stability under finite precision and noise.

The signed ring can use harmonic orders up to m of the prescribed angular clock. The gains are coordinated and can switch sign. The positive floor preserves those variations. The convex version transfers gain between neighboring nodes. These are explicit time-varying reflectivities. They do not establish a passive scattering process or a physical energy budget. Constant gains, bandwidth limits, radiometric constraints and polarization can define a smaller class that this construction does not cover.

The shared mathematical construction works for one physical ring plane across different views. It uses the same angular history in both model descriptions and assigns the weights without using the radar positions. The Capella numerical trials use geometry-defined planes and separately imposed angular histories per block. They are four checks of the bound. They do not demonstrate one autonomous physical mechanism across both acquisitions.

The model assumes a scalar coherent sum with a specified angle during a pulse. It uses exact Euclidean phase paths and unit echo amplitudes. Intra-pulse dynamics, target-dependent losses, coupling and other measurements can add information. Closeness of the voltage waveform does not itself bound the derivative of its phase. The inferred velocity depends on the assumed scattering class. The calculation establishes no physical motion or underground object at the site.

The standard point-scatterer micro-Doppler model explains how geometric motion creates phase modulation. SAR studies also allow directional and frequency variation of complex reflectivity. Those models motivate the distinction between observed modulation and its attribution. [Chen et al., IEEE TAES, §II and Eq. 9](https://doi.org/10.1109/TAES.2006.1603402), [Clemente and Soraghan, pp. 3-4](https://cdn.ima.org.uk/wp/wp-content/uploads/2011/10/On-the-Effect-of-Vibrating-Targets-in-Bistatic-SAR-Images.pdf#page=3) and [Borcea et al., X-band direction and frequency dependence](https://arxiv.org/abs/1508.04833).

</details>

## Reproduce

Use Python with NumPy and mpmath. Run with one BLAS thread. The numerical test reads small byte ranges of public pulse-position metadata and the archived synthetic delay arrays. The bound-only run needs no data files. The results contain source URLs and metadata digests.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python3 check_ring.py --work independent_work --plan independent_plan.json > result.json
```
