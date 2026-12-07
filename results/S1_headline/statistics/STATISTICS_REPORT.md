# Statistical Analysis (revised)

- Methods: 14  |  Seeds: 15  |  Family: all C(14,2) = 91 pairwise comparisons
- Correction: Holm-Bonferroni over the full family of 91
- Improvement estimator: ratio-of-means, (mean_a - mean_b)/|mean_b|, used throughout
- Exact two-sided Wilcoxon floor at n=15: 6.104e-05; after Holm over 91: 5.554e-03

## Attainable significance

No Wilcoxon p-value in this design can fall below 5.55e-03 once Holm is applied over 91 comparisons. Reporting `p < 0.001` for the Wilcoxon column is therefore impossible at this family size and must be replaced by the exact value (5.55e-03) or by the t-test column.

## Method ranking

| Rank | Method | Mean | SD | CV | 95% CI |
|---:|---|---:|---:|---:|---|
| 1 | first_fit_decreasing | 2,726 | 96 | 0.0352 | [2,681; 2,773] |
| 2 | greedy_latency | 2,576 | 112 | 0.0436 | [2,522; 2,631] |
| 3 | worst_fit | 2,572 | 105 | 0.0409 | [2,522; 2,621] |
| 4 | random | 2,565 | 118 | 0.0461 | [2,507; 2,624] |
| 5 | round_robin | 2,548 | 108 | 0.0423 | [2,497; 2,600] |
| 6 | first_fit | 2,415 | 109 | 0.0452 | [2,363; 2,469] |
| 7 | best_fit | 2,387 | 102 | 0.0427 | [2,339; 2,439] |
| 8 | prior_persistence_lam4 | -1,088 | 126 | 0.1161 | [-1,148; -1,024] |
| 9 | twin_prior_lam4 | -1,151 | 119 | 0.1036 | [-1,206; -1,089] |
| 10 | dqn | -1,211 | 179 | 0.1482 | [-1,294; -1,119] |
| 11 | td_mpc | -1,807 | 564 | 0.3122 | [-2,090; -1,539] |
| 12 | ppo_baseline | -3,221 | 334 | 0.1038 | [-3,387; -3,062] |
| 13 | dt_dyna | -3,303 | 293 | 0.0888 | [-3,441; -3,157] |
| 14 | a2c | -6,254 | 1,111 | 0.1777 | [-6,791; -5,694] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 91 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs