# TwinEdgeRL

Code, configuration, result matrices and integrity checks for

> **On-Policy Planner Priors for Reinforcement-Learning Edge Scheduling: A Corrected Benchmark and a Negative Result Against Bin-Packing**
> Qaiser Muhammad Abdur Rehman, Mingchu Li, Muhammad Khalid, Rubina Riaz, Irfan Haider.
> *Computer Networks* (Elsevier), 2026.

TwinEdgeRL couples a PPO scheduler to a counterfactual planner. The planner scores every feasible scheduling branch, and its standardised scores are added to the policy's logits as a prior of strength λ. The executed action is sampled from that shaped distribution, so the update stays on-policy. The study runs on a corrected, load-controlled cluster simulator driven by the Alibaba cluster-trace-v2018. It compares TwinEdgeRL against seven placement heuristics (first-fit decreasing, random placement and others) and five learned baselines (PPO, DQN, A2C, Dyna-style twin-assisted RL and TD-MPC).

## Main findings

At M = 20 machines, offered load 1.10, 15 seeds × 60 episodes (goodput = fraction of arrived tasks completed by their deadline):

| Method | Goodput |
|---|---:|
| First-fit decreasing (best heuristic) | 0.769 |
| Random placement | 0.752 |
| **TwinEdgeRL** (λ = 4) | **0.651** |
| PPO | 0.565 |
| DQN | 0.564 |
| DT-Dyna | 0.548 |
| TD-MPC | 0.471 |
| A2C | 0.269 |

- The planner prior is on-policy in practice: importance ratio 1.000 and relative effective sample size 0.986, against 0.236 and 0.257 when the planner overrides the action.
- **Negative result:** every learned scheduler trails first-fit decreasing; TwinEdgeRL does so by 15.4%. Random placement beats all of them. The deficit widens with cluster size (24.6% at M = 50, 45.7% at M = 200).
- TwinEdgeRL beats PPO by 15.1% at M = 20, but that gain comes from the planner's scorer: the planner alone (λ → ∞) reaches the same goodput with about 2.8× fewer migrations.

All 24,060 evaluated episodes pass the accounting checks in [`tools/check_invariants.py`](tools/check_invariants.py).

## Repository layout

```
run_revised_study.py           multi-seed study driver (all arms, statistics)
configs/sweep/
  config_250k_sweep_c.yaml     configuration used for every reported run
src/
  simulator.py                 corrected edge-cluster simulator (Gymnasium env)
  action_space.py              factored action space |A| = 2M+2, analytic effect model, scorer
  digital_twin.py              LSTM twin, persistence/oracle forecasts, counterfactual planner
  rl_policy.py                 PPO (masked, macro-transition GAE, planner prior)
  runner_revised.py            per-seed runner for PPO / TwinEdgeRL arms and heuristics
  baselines.py                 seven bin-packing heuristics
  baselines_rl.py              DQN and A2C
  baselines_modelbased.py      DT-Dyna and TD-MPC
  statistics_suite.py          pairwise tests with one Holm ladder over the whole family
  data_loader.py               Alibaba v2018 loader and preprocessing
  semantic_gnn.py, utils.py    GNN state encoder (optional arm) and helpers
tools/check_invariants.py      per-episode accounting and identical-arm checks
scripts/
  download_alibaba_v2018.ps1/.sh   fetch and verify the two trace files needed
  prepare_data.py                  build data/processed/*.npy and verify them
  reproduce.ps1/.sh                re-run any or all stages S1-S9
results/                       outputs of all 25 reported runs (see results/README.md)
data/                          trace files and derived arrays go here (not tracked)
docs/REPRODUCE.md              stage-by-stage commands, runtimes and output format
```

## Installation

Tested with Python 3.14 on Windows with an NVIDIA RTX 3090 (CUDA 12.8). A CUDA GPU is strongly recommended; the code falls back to CPU.

```bash
git clone https://github.com/qaisermuhammad/twinedgerl.git
cd twinedgerl
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # pick the wheel for your platform
pip install -r requirements.txt
```

## Dataset: Alibaba cluster-trace-v2018

The trace is not redistributed here. The full trace is about 48 GB compressed (280 GB extracted), but this study needs only two of its six tables:

| File | Size (compressed) | Used for |
|---|---:|---|
| `batch_task.tar.gz` → `batch_task.csv` | ~125 MB | task CPU, memory and duration (first 250,000 rows) |
| `machine_meta.tar.gz` → `machine_meta.csv` | ~92 KB | per-machine CPU and memory capacity |

Official documentation, schema and checksums: <https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md>.
Files are served from `http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/` (the URL used by Alibaba's own `fetchData.sh`). Alibaba asks users to fill in a short survey linked from the documentation page.

**1. Download and verify** (checks the SHA-256 published by Alibaba, then extracts):

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\download_alibaba_v2018.ps1
```

```bash
# Linux / macOS
bash scripts/download_alibaba_v2018.sh
```

Or manually:

```bash
mkdir -p data/alibaba_traces && cd data/alibaba_traces
curl -LO http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/batch_task.tar.gz
curl -LO http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/machine_meta.tar.gz
tar -xzf batch_task.tar.gz && tar -xzf machine_meta.tar.gz
cd ../..
```

**2. Build the simulator inputs** (needs only numpy, pandas and PyYAML):

```bash
python scripts/prepare_data.py
```

This writes `data/processed/trace_workload.npy` (245,774 tasks × [CPU cores, memory MB, duration s]) and `data/processed/machine_topology.npy` (4,034 machines × [CPU cores, memory MB]), and prints `MATCH` when both are identical to the arrays used in the paper.

Expected layout:

```
data/
├── alibaba_traces/
│   ├── batch_task.csv
│   └── machine_meta.csv
└── processed/
    ├── trace_workload.npy
    └── machine_topology.npy
```

## Quick check (a few minutes)

Run all commands from the repository root.

```bash
python run_revised_study.py --loads 1.10 --nodes 20 --episodes 1 --episode-length 40 --seeds 7,11,13 --arms ppo_baseline,twin_prior_lam4 --output runs/smoke
python tools/check_invariants.py runs/smoke
```

## Reproducing the paper

Every reported number comes from 25 runs, grouped into stages S1-S9. Each run's exact command is stored in `results/<stage>/stage.json`. To re-run them (outputs go to `runs/`, so the shipped `results/` stay untouched):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1               # all stages
powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 -Stages S1,S5  # selected stages
```

```bash
bash scripts/reproduce.sh            # all stages
bash scripts/reproduce.sh S1 S5      # selected stages
```

| Stage | What it measures | Runs | GPU time* |
|---|---|---:|---:|
| S1 | headline comparison, 14 methods, M = 20, 15 seeds × 60 episodes | 1 | 18.6 h |
| S2 | scale, M = 200 | 1 | 17.0 h |
| S3 | sensitivity to the five scorer weights and two reward coefficients | 15 | 6.0 h |
| S4 | deadline slack 1.10 / 1.25 / 1.50 | 3 | 4.8 h |
| S5 | prior strength λ ∈ {0, 1, 4, 8} and the override coupling | 1 | 4.4 h |
| S6 | scale, M = 50 | 1 | 1.8 h |
| S7 | quiescent vs bursty trace windows | 1 | 1.8 h |
| S8 | planner alone (λ → ∞) | 1 | 0.7 h |
| S9 | learned vs persistence vs oracle forecast | 1 | 0.5 h |

\*Summed wall-clock time recorded on one RTX 3090; about 56 h in total. Runs are deterministic for a given seed on the same hardware and library versions. Bit-identical results on other GPUs or library versions are not guaranteed. Details: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Checking the shipped results

The checks need only the Python standard library:

```bash
python tools/check_invariants.py results/S1_headline
```

For every episode this verifies that:

- the logged return equals the reward recomputed term by term;
- every migration and every deadline failure was charged;
- arrivals split exactly into on time + failed + unresolved;
- no two learned arms produced identical episode logs.

Statistics (`results/**/statistics/`) are recomputed from the seed-level CSVs by `src/statistics_suite.py`.

## Method names used in the code and results

| Code name | Meaning |
|---|---|
| `twin_prior_lam4` | **TwinEdgeRL**: LSTM twin + planner prior, λ = 4 |
| `prior_persistence_lam4` | same, with a persistence forecast instead of the learned twin |
| `prior_oracle_lam4` | same, with the true future (oracle) |
| `twin_prior_lam0`, `twin_prior`, `twin_prior_lam8` | prior strength λ = 0, 1, 8 |
| `twin_prior_laminf` | λ = 10⁴: the planner alone decides |
| `twin_full` | planner overrides the policy's action (override coupling) |
| `ppo_baseline`, `dqn`, `a2c` | model-free RL baselines |
| `dt_dyna`, `td_mpc` | model-based baselines (twin-generated transitions; TD-MPC with discrete actions) |
| `first_fit`, `first_fit_decreasing`, `best_fit`, `worst_fit`, `random`, `round_robin`, `greedy_latency` | heuristics |

## Known limitations

- **The forecast has no effect at this load.** The planner's score is linear in the forecast, so the forecast cancels from the standardised prior. Learned, persistence and oracle forecasts therefore give the same prior.
- **Seeds share trace windows.** Episode *e* of seed *s* replays the window drawn from `RandomState(s + e)`, so seed-level means are positively correlated. Comparisons between methods are still paired on identical windows.
- **The A2C baseline has a credit-assignment defect.** Each micro-action is credited with the whole interval reward. A2C diverges on every seed and is not used as evidence.

## Provenance

The reported results were produced from an internal snapshot of this code, commit `0f7d7e1`, which every `stage.json` records. Relative to that snapshot, the released code differs only in comments, docstrings, command-line help text and log messages. Every file was checked to be logic-identical with Python's `ast` module. Output paths in `stage.json` have been adapted to this repository's layout.

## Citation

```bibtex
@article{twinedgerl2026,
  title   = {On-Policy Planner Priors for Reinforcement-Learning Edge Scheduling: A Corrected Benchmark and a Negative Result Against Bin-Packing},
  author  = {{Qaiser Muhammad Abdur Rehman} and Li, Mingchu and Khalid, Muhammad and Riaz, Rubina and Haider, Irfan},
  journal = {Computer Networks},
  publisher = {Elsevier},
  year    = {2026}
}
```

## License and acknowledgements

Code and results are released under the [MIT License](LICENSE). The Alibaba cluster-trace-v2018 belongs to Alibaba and is used under its own terms (research and study use). This work was supported by the National Natural Science Foundation of China (Grant No. 62466025).
