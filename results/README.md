# Results

Outputs of the 25 runs behind every number in the paper (24,060 evaluated episodes). All runs use offered load 1.10, episodes of 400 control intervals and one PPO update per episode. The exact command for each run is in its `stage.json`.

| Folder | Content |
|---|---|
| `S1_headline/` | 14 methods, M = 20, 15 seeds × 60 episodes |
| `S2_m200/`, `S6_m50/` | cluster size 200 and 50, 3 seeds × 30 episodes |
| `S3_sens/<perturbation>/` | TwinEdgeRL with one scorer weight (×0.5, ×1.5) or one reward coefficient changed; `control/` is unperturbed |
| `S4_slack/slack_110,125,150/` | deadline slack 1.10, 1.25, 1.50 |
| `S5_lambda/` | prior strength λ = 0, 1, 4, 8 and the override coupling, 3 seeds × 60 episodes |
| `S7_bands/rho110_quiescent,rho110_bursty/` | episodes drawn from the least / most bursty quarter of trace windows |
| `S8_laminf/` | planner alone (λ = 10⁴) |
| `S9_oracle/` | learned, persistence and oracle forecasts at λ = 4, 3 seeds × 10 episodes |

Files in each run folder:

| File | Content |
|---|---|
| `scientific_all_seeds_raw.json` | per seed and method: per-episode rewards and metrics (goodput, failures, migrations, reward terms, arrival partition), PPO diagnostics, twin losses |
| `revised_seed_level_metrics.csv` | one row per (seed, method): episode means of every metric |
| `scientific_seed_level_metrics.csv` | the same rows in the layout `src/statistics_suite.py` reads (`mean_reward`) |
| `statistics/stats_seed_matrix.csv` | seed × method matrix of mean episode return |
| `statistics/stats_pairwise_full.csv` | every pairwise comparison: paired t, exact Wilcoxon, Cohen's d, bootstrap CI, Holm-adjusted p over the full family |
| `statistics/stats_method_summary.csv` | per-method mean, SD, CV and bootstrap CI |
| `statistics/STATISTICS_REPORT.md` | readable summary of the above |
| `invariants_report.json` | output of `tools/check_invariants.py` (0 failures in every run) |
| `stage.json` | stage, command, expected (seed, method) cells, reward-weight overrides, source commit |

Improvement between methods is reported as the ratio of means, 100 × (mean_a − mean_b) / |mean_b|. In S7 the seed-level CSV sits at the stage root, and the raw logs and statistics sit in the two band subfolders.
