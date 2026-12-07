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
| 1 | first_fit_decreasing | 2,945 | 307 | 0.1041 | [2,705; 3,290] |
| 2 | worst_fit | 2,769 | 304 | 0.1098 | [2,528; 3,110] |
| 3 | random | 2,765 | 193 | 0.0698 | [2,616; 2,983] |
| 4 | greedy_latency | 2,751 | 315 | 0.1147 | [2,535; 3,113] |
| 5 | round_robin | 2,725 | 305 | 0.1119 | [2,497; 3,071] |
| 6 | first_fit | 2,650 | 338 | 0.1276 | [2,390; 3,033] |
| 7 | best_fit | 2,634 | 330 | 0.1254 | [2,410; 3,013] |
| 8 | twin_prior_lam4 | -684 | 359 | 0.5255 | [-930; -271] |
| 9 | prior_persistence_lam4 | -698 | 297 | 0.4248 | [-950; -371] |
| 10 | td_mpc | -1,723 | 561 | 0.3253 | [-2,197; -1,104] |
| 11 | dt_dyna | -2,600 | 399 | 0.1536 | [-2,832; -2,139] |
| 12 | dqn | -2,840 | 473 | 0.1666 | [-3,369; -2,458] |
| 13 | ppo_baseline | -2,951 | 315 | 0.1067 | [-3,242; -2,616] |
| 14 | a2c | -4,842 | 1,039 | 0.2145 | [-6,026; -4,082] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 91 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs