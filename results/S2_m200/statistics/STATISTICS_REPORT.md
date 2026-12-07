# Statistical Analysis (revised)

- Methods: 9  |  Seeds: 3  |  Family: all C(9,2) = 36 pairwise comparisons
- Correction: Holm-Bonferroni over the full family of 36
- Improvement estimator: ratio-of-means, (mean_a - mean_b)/|mean_b|, used throughout
- Exact two-sided Wilcoxon floor at n=3: 2.500e-01; after Holm over 36: 9.000e+00

## Attainable significance

No Wilcoxon p-value in this design can fall below 9.00e+00 once Holm is applied over 36 comparisons. Reporting `p < 0.001` for the Wilcoxon column is therefore impossible at this family size and must be replaced by the exact value (9.00e+00) or by the t-test column.

## Method ranking

| Rank | Method | Mean | SD | CV | 95% CI |
|---:|---|---:|---:|---:|---|
| 1 | worst_fit | -3,252 | 212 | 0.0653 | [-3,471; -3,046] |
| 2 | first_fit_decreasing | -3,379 | 320 | 0.0947 | [-3,692; -3,053] |
| 3 | greedy_latency | -4,130 | 121 | 0.0294 | [-4,237; -3,998] |
| 4 | round_robin | -5,552 | 265 | 0.0477 | [-5,785; -5,264] |
| 5 | random | -5,710 | 225 | 0.0394 | [-5,957; -5,518] |
| 6 | first_fit | -10,810 | 494 | 0.0457 | [-11,346; -10,371] |
| 7 | best_fit | -12,134 | 878 | 0.0724 | [-13,096; -11,375] |
| 8 | twin_prior_lam4 | -48,998 | 1,200 | 0.0245 | [-49,938; -47,647] |
| 9 | ppo_baseline | -86,672 | 11,733 | 0.1354 | [-98,819; -75,403] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 36 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs