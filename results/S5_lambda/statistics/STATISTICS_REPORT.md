# Statistical Analysis (revised)

- Methods: 13  |  Seeds: 3  |  Family: all C(13,2) = 78 pairwise comparisons
- Correction: Holm-Bonferroni over the full family of 78
- Improvement estimator: ratio-of-means, (mean_a - mean_b)/|mean_b|, used throughout
- Exact two-sided Wilcoxon floor at n=3: 2.500e-01; after Holm over 78: 1.950e+01

## Attainable significance

No Wilcoxon p-value in this design can fall below 1.95e+01 once Holm is applied over 78 comparisons. Reporting `p < 0.001` for the Wilcoxon column is therefore impossible at this family size and must be replaced by the exact value (1.95e+01) or by the t-test column.

## Method ranking

| Rank | Method | Mean | SD | CV | 95% CI |
|---:|---|---:|---:|---:|---|
| 1 | first_fit_decreasing | 2,763 | 119 | 0.0429 | [2,691; 2,899] |
| 2 | greedy_latency | 2,603 | 157 | 0.0601 | [2,483; 2,780] |
| 3 | worst_fit | 2,596 | 141 | 0.0544 | [2,502; 2,759] |
| 4 | random | 2,588 | 123 | 0.0474 | [2,505; 2,729] |
| 5 | round_robin | 2,579 | 136 | 0.0528 | [2,492; 2,736] |
| 6 | first_fit | 2,457 | 158 | 0.0642 | [2,357; 2,639] |
| 7 | best_fit | 2,424 | 133 | 0.0550 | [2,344; 2,578] |
| 8 | twin_full | 19 | 123 | 6.3957 | [-105; 141] |
| 9 | twin_prior_lam8 | -911 | 175 | 0.1922 | [-1,060; -718] |
| 10 | twin_prior_lam4 | -1,162 | 66 | 0.0567 | [-1,231; -1,099] |
| 11 | twin_prior | -1,404 | 297 | 0.2117 | [-1,675; -1,086] |
| 12 | ppo_baseline | -3,078 | 233 | 0.0756 | [-3,249; -2,813] |
| 13 | twin_prior_lam0 | -3,112 | 92 | 0.0296 | [-3,176; -3,007] |

## twin_full versus every other method

| Comparison | Δ mean | 95% CI | Impr. (%) | d | t | p_t (Holm) | p_W (Holm) | Sig. |
|---|---:|---|---:|---:|---:|---:|---:|:--:|
| vs random | -2,568 | [-2,610; -2,508] | -99.26 | -47.88 | -82.92 | 0.01 | 1 | yes |
| vs greedy_latency | -2,584 | [-2,640; -2,525] | -99.26 | -45.09 | -78.10 | 0.0111 | 1 | yes |
| vs worst_fit | -2,577 | [-2,618; -2,507] | -99.26 | -42.00 | -72.74 | 0.0127 | 1 | yes |
| vs first_fit_decreasing | -2,743 | [-2,802; -2,670] | -99.30 | -40.81 | -70.68 | 0.0128 | 1 | yes |
| vs best_fit | -2,405 | [-2,449; -2,328] | -99.21 | -36.13 | -62.59 | 0.0156 | 1 | yes |
| vs round_robin | -2,560 | [-2,614; -2,470] | -99.26 | -32.70 | -56.63 | 0.0183 | 1 | yes |
| vs first_fit | -2,438 | [-2,498; -2,335] | -99.22 | -27.25 | -47.21 | 0.023 | 1 | yes |
| vs twin_prior_lam0 | +3,131 | [+3,028; +3,294] | +100.62 | +21.93 | +37.98 | 0.0326 | 1 | yes |
| vs twin_prior_lam4 | +1,181 | [+1,126; +1,240] | +101.65 | +20.64 | +35.76 | 0.0326 | 1 | yes |
| vs twin_prior_lam8 | +931 | [+859; +978] | +102.11 | +14.79 | +25.61 | 0.0487 | 1 | yes |
| vs ppo_baseline | +3,097 | [+2,835; +3,390] | +100.62 | +11.11 | +19.24 | 0.0746 | 1 | no |
| vs twin_prior | +1,423 | [+1,227; +1,570] | +101.37 | +8.06 | +13.95 | 0.122 | 1 | no |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 78 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs