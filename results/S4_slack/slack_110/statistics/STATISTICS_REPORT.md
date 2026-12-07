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
| 1 | first_fit_decreasing | 2,571 | 366 | 0.1423 | [2,304; 2,988] |
| 2 | worst_fit | 2,411 | 357 | 0.1481 | [2,147; 2,818] |
| 3 | random | 2,397 | 249 | 0.1037 | [2,200; 2,677] |
| 4 | greedy_latency | 2,395 | 390 | 0.1628 | [2,153; 2,845] |
| 5 | round_robin | 2,360 | 363 | 0.1537 | [2,107; 2,776] |
| 6 | first_fit | 2,273 | 403 | 0.1772 | [1,991; 2,735] |
| 7 | best_fit | 2,243 | 384 | 0.1710 | [1,992; 2,685] |
| 8 | prior_persistence_lam4 | -1,183 | 291 | 0.2457 | [-1,373; -848] |
| 9 | twin_prior_lam4 | -1,280 | 254 | 0.1986 | [-1,448; -987] |
| 10 | td_mpc | -3,364 | 491 | 0.1459 | [-3,906; -2,948] |
| 11 | dqn | -4,004 | 433 | 0.1081 | [-4,266; -3,504] |
| 12 | ppo_baseline | -4,405 | 241 | 0.0547 | [-4,583; -4,131] |
| 13 | dt_dyna | -4,596 | 403 | 0.0877 | [-4,862; -4,132] |
| 14 | a2c | -6,849 | 980 | 0.1431 | [-7,562; -5,731] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 91 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs