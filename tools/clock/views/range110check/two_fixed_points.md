# Two unresolved stationary reflectors reproduce the pulse score

Two fixed reflectors separated by 2 cm along ground range match both pulse-score gains for the imposed moving point. Each reflector has a complex coefficient that is constant across frequency within one pulse. Those coefficients can vary between pulses. The example uses the same four pulse blocks and four sites as the 1 mm and 10 mm motion tests. [Pulse plan](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735) and [independent numerical results](results.json).

| Imposed path | Median coefficient magnitude across cases | Worst coefficient magnitude | Full-spectrum RMS residual |
|---|---:|---:|---:|
| 1 mm circular motion | 0.50046 to 0.50052 | 0.55053 | 0.0813% to 0.0918% |
| 10 mm circular motion | 0.50046 to 0.50052 | 1.00004 | 0.0499% to 0.0567% |

Coefficient magnitudes are in units of the moving echo voltage. The fixed points are 1 cm on either side of the candidate pixel. Each reaches a maximum differential two-way path of 12.508 to 14.147 mm, depending on the geometry. These path differences already include transmitter and receiver legs. Both projected gains match +1 within 2.1e-15. Matching the block-averaged energy leaves every calibrated phase call unchanged.

<details>
<summary>Construction and numerical conditioning</summary>

At pulse time `t`, let `L_±(t)` be the relative two-way paths of the fixed points. Their echoes are `P_±(f,t) = exp(-i 2*pi*f*L_±(t)/c)`. Let `E(f,t)` be the imposed moving-point echo, `M=mean_f(E)` and `D=E-M`. At each pulse solve for the two complex coefficients of `Y=w_+ P_+ + w_- P_-` using

```
mean_f(Y) = M
mean_f(conj(D) Y) = mean_f(abs(D)^2).
```

These two equations separately match the pulse average and the delay projection. They imply equality of the two experiment-wide fitted gains after time demeaning. The remaining spectral samples can differ. The full-spectrum RMS residual in the table is relative to the unit moving echo. A direct frequency-bin sum verified five pulses per case against the moment calculation.

The two-by-two condition number peaks at 9.27e7 in the unscaled equations. This occurs near a pulse where the delay residual is almost zero. Normalizing the delay row by the norm of `D` brings the condition number into the 22.0 to 24.1 range. No sampled pulse was singular. The result describes a fitted alternative using the imposed template. It supplies no evidence of this particular scattering process at Khafre.

The tested single-position null remains valid for one fixed echo with arbitrary pulse-to-pulse complex gain. This example enlarges the spatial scene while keeping each reflector frequency-flat. Resolving the two hypotheses would need information beyond the two measured projections. [Registered interpretation limits](https://github.com/kravtsovd/giza-radar-check/issues/33#issuecomment-7688825735).

</details>
