# Statistical Analysis (revised)

- Methods: 14  |  Seeds: 3  |  Family: all C(14,2) = 91 pairwise comparisons
- Correction: Holm-Bonferroni over the full family of 91
- Improvement estimator: ratio-of-means, (mean_a - mean_b)/|mean_b|, used throughout
- Exact two-sided Wilcoxon floor at n=3: 2.500e-01; after Holm over 91: 2.275e+01

## Attainable significance

No Wilcoxon p-value in this design can fall below 2.28e+01 once Holm is applied over 91 comparisons. Reporting `p < 0.001` for the Wilcoxon column is therefore impossible at this family size and must be replaced by the exact value (2.28e+01) or by the t-test column.

## Method ranking

| Rank | Method | Mean | SD | CV | 95% CI |
|---:|---|---:|---:|---:|---|
| 1 | first_fit_decreasing | 2,769 | 332 | 0.1200 | [2,512; 3,145] |
| 2 | worst_fit | 2,602 | 325 | 0.1248 | [2,344; 2,966] |
| 3 | random | 2,577 | 226 | 0.0877 | [2,404; 2,833] |
| 4 | greedy_latency | 2,577 | 348 | 0.1352 | [2,333; 2,976] |
| 5 | round_robin | 2,543 | 332 | 0.1305 | [2,293; 2,920] |
| 6 | first_fit | 2,463 | 367 | 0.1491 | [2,181; 2,878] |
| 7 | best_fit | 2,438 | 348 | 0.1426 | [2,194; 2,836] |
| 8 | prior_persistence_lam4 | -906 | 247 | 0.2729 | [-1,076; -622] |
| 9 | twin_prior_lam4 | -1,049 | 267 | 0.2540 | [-1,206; -742] |
| 10 | td_mpc | -2,968 | 611 | 0.2060 | [-3,461; -2,284] |
| 11 | dqn | -3,322 | 201 | 0.0604 | [-3,506; -3,108] |
| 12 | ppo_baseline | -3,340 | 176 | 0.0528 | [-3,543; -3,233] |
| 13 | dt_dyna | -3,705 | 194 | 0.0524 | [-3,856; -3,486] |
| 14 | a2c | -5,812 | 996 | 0.1713 | [-6,415; -4,662] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 91 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs