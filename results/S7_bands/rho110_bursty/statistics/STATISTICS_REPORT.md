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
| 1 | worst_fit | 2,970 | 103 | 0.0347 | [2,855; 3,054] |
| 2 | greedy_latency | 2,937 | 113 | 0.0386 | [2,806; 3,004] |
| 3 | round_robin | 2,905 | 131 | 0.0449 | [2,755; 2,983] |
| 4 | random | 2,840 | 167 | 0.0588 | [2,662; 2,993] |
| 5 | first_fit_decreasing | 2,791 | 121 | 0.0432 | [2,653; 2,880] |
| 6 | first_fit | 2,620 | 167 | 0.0637 | [2,428; 2,730] |
| 7 | best_fit | 2,498 | 101 | 0.0403 | [2,382; 2,565] |
| 8 | prior_persistence_lam4 | -1,598 | 124 | 0.0776 | [-1,715; -1,468] |
| 9 | twin_prior_lam4 | -1,659 | 305 | 0.1837 | [-1,913; -1,321] |
| 10 | ppo_baseline | -4,413 | 397 | 0.0900 | [-4,848; -4,070] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 45 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs