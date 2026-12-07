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
| 1 | first_fit_decreasing | 1,378 | 127 | 0.0918 | [1,249; 1,502] |
| 2 | greedy_latency | 1,162 | 169 | 0.1457 | [1,058; 1,357] |
| 3 | worst_fit | 1,140 | 225 | 0.1976 | [929; 1,377] |
| 4 | random | 1,117 | 248 | 0.2223 | [907; 1,391] |
| 5 | round_robin | 946 | 163 | 0.1724 | [794; 1,118] |
| 6 | first_fit | 343 | 277 | 0.8082 | [84; 636] |
| 7 | best_fit | 94 | 288 | 3.0643 | [-192; 384] |
| 8 | twin_prior_lam4 | -7,870 | 538 | 0.0684 | [-8,233; -7,251] |
| 9 | ppo_baseline | -14,575 | 693 | 0.0476 | [-15,372; -14,114] |
| 10 | a2c | -20,261 | 254 | 0.0125 | [-20,409; -19,968] |

## Files

- `stats_seed_matrix.csv` — the seed x method reward matrix
- `stats_pairwise_full.csv` — all 45 comparisons with exact statistics
- `stats_method_summary.csv` — per-method means, SD, CV, bootstrap CIs