# Statistical Analysis (revised)

- Methods: 10  |  Seeds: 3  |  Family: all C(10,2) = 45 pairwise comparisons
- Correction: Holm-Bonferroni over the full family of 45
- Improvement estimator: ratio-of-means, (mean_a - mean_b)/|mean_b|, used throughout
- Exact two-sided Wilcoxon floor at n=3: 2.500e-01; after Holm over 45: 1.125e+01

## Attainable significance

No Wilcoxon p-value in this design can fall below 1.12e+01 once Holm is applied over 45 comparisons. Reporting `p < 0.001` for the Wilcoxon column is therefore impossible at this family size and must be replaced by the exact value (1.12e+01) or by the t-test column.

## Method ranking

| Rank | Method | Mean | SD | CV | 95% CI |
|---:|---|---:|---:|---:|---|
| 1 | first_fit_decreasing | 3,400 | 281 | 0.0828 | [3,221; 3,724] |
| 2 | random | 3,191 | 227 | 0.0712 | [2,942; 3,386] |
| 3 | worst_fit | 3,184 | 324 | 0.1017 | [2,962; 3,555] |
| 4 | round_robin | 3,175 | 332 | 0.1047 | [2,967; 3,558] |
| 5 | greedy_latency | 3,122 | 379 | 0.1214 | [2,838; 3,552] |
| 6 | first_fit | 3,086 | 360 | 0.1165 | [2,847; 3,500] |
| 7 | best_fit | 3,039 | 344 | 0.1131 | [2,773; 3,427] |
| 8 | prior_oracle_lam4 | -324 | 536 | 1.6533 | [-840; 230] |
| 9 | prior_persistence_lam4 | -351 | 541 | 1.5432 | [-744; 267] |
| 10 | twin_prior_lam4 | -486 | 584 | 1.2013 | [-1,021; 138] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 45 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs