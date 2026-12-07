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
| 1 | first_fit_decreasing | 3,553 | 153 | 0.0431 | [3,438; 3,727] |
| 2 | greedy_latency | 3,423 | 156 | 0.0455 | [3,288; 3,594] |
| 3 | round_robin | 3,414 | 178 | 0.0521 | [3,280; 3,616] |
| 4 | worst_fit | 3,407 | 154 | 0.0451 | [3,278; 3,577] |
| 5 | random | 3,404 | 133 | 0.0391 | [3,316; 3,557] |
| 6 | best_fit | 3,388 | 170 | 0.0501 | [3,259; 3,580] |
| 7 | first_fit | 3,384 | 172 | 0.0508 | [3,259; 3,580] |
| 8 | prior_persistence_lam4 | 219 | 166 | 0.7546 | [106; 409] |
| 9 | twin_prior_lam4 | 200 | 237 | 1.1852 | [9; 466] |
| 10 | ppo_baseline | -2,241 | 94 | 0.0418 | [-2,339; -2,152] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 45 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs