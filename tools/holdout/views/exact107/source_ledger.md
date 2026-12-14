# Fourth Giza field test - exact restricted rank

The exact restricted fraction is **21.6220%**. The registered cutoff was below 5%. The original 19,999-draw fraction was **21.69%**. The test fails the association and absolute-depth rules. The full radar profiles also increase the probability forecast error. [Registered plan](https://github.com/kravtsovd/giza-radar-check/issues/35) and [first score](https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688714199).

| Check | Result |
|---|---:|
| Eligible numerical coverage | 23 shafts, 16 buildings, 3 acquisitions |
| Artificial input recovered within 3 m | 23/23 on each software control |
| Exact fraction as good as the observed assignment | 18,077,651,232 / 83,607,552,000 |
| Spearman rank correlation | +0.13551 |
| Rule's building-weighted error | 11.3172 m at openings / 13.5161 m average shifted |
| Shaft error in meters | 11.5957 m at openings / 2.5293 m other-building median |
| Shaft predictions within 3 m | 7/23 |
| Building-weighted CRPS | 2.5361 m at openings / 2.4255 m prior / 2.4944 m average shifted |

The center beats the mean of the two shifted losses. The south shift alone scores a lower 10.3307 m. The north shift scores 16.7016 m. The two shifts are averaged after computing each absolute error. The comparison is explicitly against their mean. [Registered rule](https://github.com/kravtsovd/giza-radar-check/issues/35).

<details>
<summary>How the exact count was verified</summary>

The three strata contain ten one-shaft, five two-shaft, and one three-shaft buildings. They are all in the same registered pool. Their indexed assignment counts are 3,628,800, 3,840 and 6. Their product is 83,607,552,000. Equal label values retain their multiplicity because the randomization moves indexed labels.

The calculation builds the assignment cost distributions with an integer dynamic program. It independently joins two sets of five buildings for the singleton stratum. It directly enumerates the two smaller strata. Equal building weights give a loss unit of 1/1,920 m. The observed loss is 21,729 units. Distinct integer losses are farther apart than the plan's tie tolerance of 1e-12 m.

| Comparison to observed loss | Indexed assignments |
|---|---:|
| Strictly better | 17,998,804,320 |
| Equal | 78,846,912 |
| Strictly worse | 65,529,900,768 |

The exact fraction includes all ties and the observed assignment. The original add-one convention applies to the sampled comparison. Its result is higher by 0.0006797, or 0.068 percentage points. The sampling standard error is about 0.291 percentage points. The primary decision agrees under the exact comparison. See [verification code](../../exact_rank.py) and [results](../../../../data/evidence/holdout/south/exact.json).

</details>

<details>
<summary>Checks against the first score</summary>

The independent calculation read the score after computing the rank and the forecasts' errors. It verified the link between the key, registered target list, plan and frozen forecast. All 23 opening records matched their forecast groups. All 69 open peaks matched the lower median rule for tied maxima.

The separate score comparison checks 17 aggregate quantities to within 1e-12. The new calculation also reproduces both recovery counts and the denominator reported by the first score. The first-score file matches the digest in its public announcement. [Field seal](https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7685363018), [forecast seal](https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688691287) and [first score](https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688714199).

CRPS is the mean absolute distance to the observed depth, less half the mean distance between two forecast draws. The second check integrates the squared CDF error. The two calculations agree within 5.4e-15 m. The four probability models' stored medians also agree. Radar raises CRPS by 0.1106 m compared with the frozen prior and 0.0417 m compared with the mean shifted score. The prior was used as frozen. Its source training labels were outside this audit.

</details>

<details>
<summary>Scope and limits</summary>

The exact number describes the registered reassignment rule. Its interpretation depends on whether those label swaps are exchangeable. Nearby openings share radar samples. The field register allows 6 m of horizontal map uncertainty. Its closest pair is about 2.21 m apart. Whole-building weighting addresses group size and leaves spatial overlap possible. [Field register](https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7685363018) and [registered limitations](https://github.com/kravtsovd/giza-radar-check/issues/35).

The new targets use the same three acquisitions as the earlier tests. The artificial input was added after tracking. The recovery counts certify the registered downstream software checks. The measured depths span 1.80 to 14.40 m below local rock mouths. This tests the announced algorithm and these shallow local field labels. Estimating deeper structures would require separate evidence. [First score and scope](https://github.com/kravtsovd/giza-radar-check/issues/35#issuecomment-7688714199).

This audit starts with the frozen forecast and the released key. The separate pulse tracking, field eligibility and per-date secondary contrast were outside its scope. The median of other test buildings is an evaluation benchmark that uses test labels. The frozen 7.5 m prior median uses earlier labels. [Registered plan](https://github.com/kravtsovd/giza-radar-check/issues/35).

</details>

## Reproduce

Python 3, standard library only. The measured run took about 0.11 seconds and used about 26 MB peak resident memory.

```sh
python3 tools/holdout/exact_rank.py --plan tools/holdout/south_plan.json --key data/evidence/holdout/J/sealed/key.json \
  --forecast data/signed/holdout/south/forecast.json --official data/signed/holdout/south/score.json > exact.json
```

The comparison flag is optional. The calculation completes before opening the optional score file. The output includes aggregate results and SHA-256 digests. See [results](../../../../data/evidence/holdout/south/exact.json).
