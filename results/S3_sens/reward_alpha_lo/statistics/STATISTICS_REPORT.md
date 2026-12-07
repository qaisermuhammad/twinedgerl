# Statistical Analysis (revised)

- Methods: 1  |  Seeds: 3  |  Family: all C(1,2) = 0 pairwise comparisons
- Correction: Holm-Bonferroni over the full family of 0
- Improvement estimator: ratio-of-means, (mean_a - mean_b)/|mean_b|, used throughout
- Exact two-sided Wilcoxon floor at n=3: 2.500e-01; after Holm over 0: 0.000e+00

## Attainable significance

No Wilcoxon p-value in this design can fall below 0.00e+00 once Holm is applied over 0 comparisons. Reporting `p < 0.001` for the Wilcoxon column is therefore impossible at this family size and must be replaced by the exact value (0.00e+00) or by the t-test column.

## Method ranking

| Rank | Method | Mean | SD | CV | 95% CI |
|---:|---|---:|---:|---:|---|
| 1 | twin_prior_lam4 | -3,267 | 251 | 0.0770 | [-3,476; -2,988] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 0 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs