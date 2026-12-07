# Reproducing the results

All commands are run from the repository root after installation and data preparation (see the main README).

## Common settings

Every reported run uses:

- configuration `configs/sweep/config_250k_sweep_c.yaml`;
- offered load `--loads 1.10`;
- `--episode-length 400`;
- `--update-every 1` (one PPO update per episode).

The seven heuristics run alongside the learned arms unless `--skip-heuristics` is given. `--resume` lets an interrupted run continue: the driver checkpoints after every (seed, method) cell.

The scripts `scripts/reproduce.ps1` and `scripts/reproduce.sh` contain the 25 commands below verbatim, with `--output` pointing to `runs/` instead of `results/`. After each run they call `tools/check_invariants.py`.

## Stages

| Stage | Output | Arms (besides heuristics) | M | Seeds × episodes | Extra flags |
|---|---|---|---:|---|---|
| S1 | `S1_headline` | ppo_baseline, dqn, a2c, dt_dyna, td_mpc, prior_persistence_lam4, twin_prior_lam4 | 20 | 15 × 60 | |
| S2 | `S2_m200` | ppo_baseline, twin_prior_lam4 | 200 | 3 × 30 | |
| S3 | `S3_sens/<name>` | twin_prior_lam4 only | 20 | 3 × 30 | `--skip-heuristics` plus one of `--reward-weights alpha=40.0 / alpha=2.5 / delta=16.0 / delta=4.0` or `--score-weights active=1.5/0.5, balance=0.75/0.25, overload=6.0/2.0, queue=4.5/1.5, util=0.75/0.25`; `control` has none |
| S4 | `S4_slack/slack_110,125,150` | as S1 | 20 | 3 × 30 | `--slack 1.10 / 1.25 / 1.50` |
| S5 | `S5_lambda` | ppo_baseline, twin_prior_lam0, twin_prior, twin_prior_lam4, twin_prior_lam8, twin_full | 20 | 3 × 60 | |
| S6 | `S6_m50` | ppo_baseline, twin_prior_lam4, a2c | 50 | 3 × 30 | |
| S7 | `S7_bands` | ppo_baseline, twin_prior_lam4, prior_persistence_lam4 | 20 | 3 × 30 | `--bands "quiescent:0,0.25;bursty:0.75,1.0"` |
| S8 | `S8_laminf` | twin_prior_laminf | 20 | 3 × 60 | `--skip-heuristics` |
| S9 | `S9_oracle` | prior_oracle_lam4, twin_prior_lam4, prior_persistence_lam4 | 20 | 3 × 10 | `--oracle-seeds 7,11,13 --oracle-episodes 10` |

Seeds are `7,11,13,17,19,23,29,31,37,41,43,47,53,59,61` for S1 and `7,11,13` elsewhere.

Example (S1, as run):

```bash
python -u run_revised_study.py --loads 1.10 --update-every 1 --episode-length 400 \
  --nodes 20 --episodes 60 --seeds 7,11,13,17,19,23,29,31,37,41,43,47,53,59,61 \
  --arms ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4 \
  --output runs/S1_headline --resume
python tools/check_invariants.py runs/S1_headline
```

## Runtime

These are summed per-cell wall-clock times on one RTX 3090:

| Run | Time |
|---|---:|
| S1 | 18.6 h |
| S2 | 17.0 h |
| each S3 run | 0.4 h |
| each S4 run | 1.6 h |
| S5 | 4.4 h |
| S6 | 1.8 h |
| S7 | 1.8 h |
| S8 | 0.7 h |
| S9 | 0.5 h |

Heuristics take seconds per cell. At M = 200, TwinEdgeRL is about 10× slower than PPO; most of that cost is the LSTM twin.

## Determinism

Each episode resets the environment with `seed + episode`, and each cell seeds Python, NumPy and PyTorch. On the same hardware and library versions, repeated cells give identical values; for example, the twin_prior_lam4 cells for seeds 7, 11 and 13 are identical in S1 and S5. Different GPUs, CUDA or library versions can change floating-point results.

## Statistics on other metrics

The shipped `statistics/` folders use mean episode return. The same analysis on goodput (the paper's primary metric) or any other column of `scientific_seed_level_metrics.csv`:

```python
from pathlib import Path
from src.statistics_suite import load_seed_matrix, pairwise_ladder, method_summary

run = Path("results/S1_headline")
mat = load_seed_matrix(run, metric="goodput")      # seed x method
print(method_summary(mat)[["method", "mean", "sd", "ci_low", "ci_high"]])
ladder = pairwise_ladder(mat)                      # all C(k,2) pairs, one Holm ladder
print(ladder.query("method_a == 'twin_prior_lam4' or method_b == 'twin_prior_lam4'"))
```
