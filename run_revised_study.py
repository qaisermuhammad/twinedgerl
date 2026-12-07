#!/usr/bin/env python3
"""Multi-seed study driver for TwinEdgeRL on the corrected benchmark.

Runs the selected experimental arms at one or more offered loads, and hands the
results to src.statistics_suite.

Arms
----
  heuristics          random, first_fit, first_fit_decreasing, best_fit,
                      worst_fit, greedy_latency, round_robin
  ppo_baseline        bare PPO, no twin, no planner
  abl_no_planning     twin present, planner disabled
  abl_with_gnn        twin + planner + GNN state features
  twin_full           twin + planner, override coupling
  twin_prior_lam*     twin + planner prior with strength lambda (the reported
                          TwinEdgeRL operating point is twin_prior_lam4)
  abl_persistence     planner kept, twin replaced by s-hat = s_k
  prior_persistence_lam4  persistence forecast at the lambda = 4 prior
  abl_oracle / prior_oracle_lam4  planner fed the true future (costly; fewer seeds)
  abl_naive_onpolicy  overridden actions treated as on-policy, to quantify the
                          bias the off-policy correction removes
  dt_dyna             digital-twin-assisted RL that GENERATES synthetic
                          transitions (the DTDRLMO / EcoEdgeTwin mechanism)
  td_mpc              TD-MPC adapted to discrete actions, planning over
                          sampled action sequences
  dqn, a2c            model-free deep RL baselines

Examples
--------
  # headline study
  python run_revised_study.py --loads 0.90 --episodes 30 \
      --seeds 7,11,13,17,19,23,29,31,37,41,43,47,53,59,61 --output results/revised

  # load sweep
  python run_revised_study.py --loads 0.55,0.70,0.90,1.10 --episodes 20 \
      --seeds 7,11,13,17,19 --output results/load_sweep

  # scale sweep
  python run_revised_study.py --nodes 200 --loads 0.90 --episodes 20 \
      --seeds 7,11,13,17,19 --output results/scale_200
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

HEURISTICS = ["random", "first_fit", "first_fit_decreasing", "best_fit",
              "worst_fit", "greedy_latency", "round_robin"]

RL_ARMS = {
    "ppo_baseline":       dict(use_twin=False, use_planning=False, use_gnn=False),
    "abl_no_planning":    dict(use_twin=True, use_planning=False, use_gnn=False),
    "abl_with_gnn":       dict(use_twin=True, use_planning=True, use_gnn=True),
    "twin_full":          dict(use_twin=True, use_planning=True, use_gnn=False),
    "abl_persistence":    dict(use_twin=True, use_planning=True, use_gnn=False,
                               twin_kind="persistence"),
    "abl_naive_onpolicy": dict(use_twin=True, use_planning=True, use_gnn=False,
                               override_mode="naive"),
    # Probe: exclude planner-overridden transitions from the ACTOR loss
    # entirely (critic still sees them). With mu==1 for overrides the "is" path
    # degenerates to advantage-weighted behaviour cloning toward the planner,
    # so this is the principled control.
    "abl_mask_override":  dict(use_twin=True, use_planning=True, use_gnn=False,
                               override_mode="mask"),

    # Planner prior: the planner shapes the action distribution instead of
    # replacing the action, so the policy is actually in the loop and behaviour
    # is on-policy. lambda is the only new knob; 0 reduces to "twin in the
    # observation, planner inert", large lambda reproduces the always-override
    # system. Sweeping lambda gives a continuous dial rather than a binary
    # present/absent ablation.
    "twin_prior_lam0":    dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=0.0),
    "twin_prior_lam05":   dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=0.5),
    "twin_prior":         dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=1.0),
    "twin_prior_lam2":    dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=2.0),
    "twin_prior_lam4":    dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=4.0),
    "prior_persistence":  dict(use_twin=True, use_planning=True, use_gnn=False,
                               twin_kind="persistence",
                               planner_mode="prior", planner_prior_coef=1.0),
    "abl_oracle":         dict(use_twin=True, use_planning=True, use_gnn=False,
                               twin_kind="oracle"),

    # The forecast ablations must hold the coupling fixed at the reported
    # operating point. prior_persistence above runs at lambda = 1 and
    # abl_oracle under the override coupling, while the reported TwinEdgeRL
    # is lambda = 4, so neither isolates the forecast. These two do.
    "prior_persistence_lam4": dict(use_twin=True, use_planning=True, use_gnn=False,
                                   twin_kind="persistence",
                                   planner_mode="prior", planner_prior_coef=4.0),
    "prior_oracle_lam4":  dict(use_twin=True, use_planning=True, use_gnn=False,
                               twin_kind="oracle",
                               planner_mode="prior", planner_prior_coef=4.0),
    # One larger value on the prior-strength curve.
    "twin_prior_lam8":    dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=8.0),
    # The lambda -> infinity limit of the prior coupling. At 1e4 the
    # standardised prior exceeds any logit gap by orders of magnitude, so the
    # executed action is the scorer's argmax and the policy cannot change it.
    "twin_prior_laminf":  dict(use_twin=True, use_planning=True, use_gnn=False,
                               planner_mode="prior", planner_prior_coef=1.0e4),
}

# Model-based baselines live in their own module and take different
# constructors, so they are dispatched separately from the RL_ARMS table.
MODEL_BASED = {"dt_dyna", "td_mpc"}

# Model-free deep RL baselines.
MODEL_FREE = {"dqn", "a2c"}

# The oracle rolls a deep copy of the environment forward at every decision, so
# it is run on a reduced budget and excluded unless asked for.
EXPENSIVE = {"abl_oracle", "prior_oracle_lam4"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sweep/config_250k_sweep_c.yaml")
    ap.add_argument("--seeds", default="7,11,13,17,19,23,29,31,37,41,43,47,53,59,61")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--loads", default="0.90")
    ap.add_argument("--bands", default=None,
                    help="Burstiness strata, 'name:lo,hi' separated by ';', "
                         "e.g. 'quiescent:0,0.25;bursty:0.75,1.0'. Episode windows "
                         "are drawn from that percentile band of window burstiness. "
                         "Omit for the unstratified default.")
    ap.add_argument("--nodes", type=int, default=None)
    ap.add_argument("--episode-length", type=int, default=None)
    ap.add_argument("--action-budget", type=int, default=None,
                    help="Override the per-interval action budget. By default it "
                         "is derived from the arrival rate, so it grows with "
                         "cluster size (15 at M=20, 36 at M=50), which changes "
                         "how many micro-actions share one broadcast advantage.")
    ap.add_argument("--policy-lr", type=float, default=None,
                    help="Override rl_policy.learning_rate. Every hyperparameter "
                         "in the configs was chosen at M=20; this exists to test "
                         "whether the larger-cluster collapse is a tuning "
                         "artefact rather than a property of scale.")
    ap.add_argument("--update-every", type=int, default=1,
                    help="PPO updates every N episodes (default 1). A cadence of 5 "
                         "gives only six updates across a 30-episode run.")
    ap.add_argument("--output", default="results/revised")
    ap.add_argument("--arms", default=None,
                    help="Comma-separated subset; default is everything except the oracle")
    ap.add_argument("--include-oracle", action="store_true")
    ap.add_argument("--oracle-seeds", default="7,11,13")
    ap.add_argument("--oracle-episodes", type=int, default=10)
    ap.add_argument("--score-weights", default=None,
                    help="Override planner scorer weights, 'k=v' comma separated "
                         "(keys: queue, active, util, overload, balance). Omitted "
                         "keys keep their defaults, so a sweep varies one constant "
                         "at a time.")
    ap.add_argument("--reward-weights", default=None,
                    help="Override the reward coefficients, 'k=v' comma separated "
                         "(keys: alpha, beta, gamma_r, delta), to test the "
                         "utilisation-SLA trade-off.")
    ap.add_argument("--slack", type=float, default=None,
                    help="Deadline slack multiple: deadline = "
                         "arrival + max(min_slack, slack * duration). Default 1.25.")
    ap.add_argument("--skip-heuristics", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="Reuse whatever is already finished in --output "
                         "and run only the missing (load, band, seed, arm) "
                         "cells. The runner checkpoints after every arm, so "
                         "an interrupted study resumes exactly where it "
                         "stopped instead of starting again from zero.")
    args = ap.parse_args()

    root = Path(".").resolve()
    import sys
    sys.path.insert(0, str(root))
    from src.runner_revised import run_baseline, run_rl
    from src.baselines_modelbased import run_dt_dyna, run_td_mpc
    from src.baselines_rl import run_a2c, run_dqn
    from src.statistics_suite import (load_seed_matrix, method_summary,
                                      pairwise_ladder, write_report)
    import pandas as pd

    config = yaml.safe_load(open(args.config))
    if args.nodes:
        config['environment']['num_edge_nodes'] = args.nodes
    if args.episode_length:
        config['simulation']['episode_length'] = args.episode_length
    config.setdefault('digital_twin', {}).setdefault('seq_len', 10)
    if args.policy_lr is not None:
        config.setdefault('rl_policy', {})['learning_rate'] = args.policy_lr
        print(f"[override] rl_policy.learning_rate = {args.policy_lr}")
    if args.action_budget is not None:
        print(f"[override] action_budget = {args.action_budget}")

    seeds = [int(s) for s in args.seeds.split(",")]
    loads = [float(x) for x in args.loads.split(",")]
    if args.bands:
        bands = []
        for spec in args.bands.split(";"):
            name, _, rng_ = spec.partition(":")
            lo, hi = (float(v) for v in rng_.split(","))
            bands.append((name.strip(), (lo, hi)))
    else:
        bands = [(None, None)]
    wl = np.load("data/processed/trace_workload.npy")
    mt = np.load("data/processed/machine_topology.npy")

    chosen = ([a.strip() for a in args.arms.split(",")] if args.arms
              else [a for a in RL_ARMS if a not in EXPENSIVE or args.include_oracle])
    known = set(RL_ARMS) | MODEL_BASED | MODEL_FREE
    unknown = [a for a in chosen if a not in known]
    if unknown:
        raise SystemExit(f"[FAIL] unknown arm(s): {unknown}. Known: {sorted(known)}")
    if args.include_oracle and "abl_oracle" not in chosen:
        chosen.append("abl_oracle")

    def _kv(spec):
        if not spec:
            return None
        out = {}
        for part in spec.split(","):
            k, _, v = part.partition("=")
            if not _:
                raise SystemExit(f"[FAIL] bad weight override {part!r}, expected k=v")
            out[k.strip()] = float(v)
        return out

    score_weights = _kv(args.score_weights)
    reward_weights = _kv(args.reward_weights)
    if reward_weights:
        # _make_env reads config['reward'], so overriding it here reaches the
        # simulator without threading another argument through every call site
        config["reward"] = {**config.get("reward", {}), **reward_weights}
        print(f"[override] reward weights -> {config['reward']}")
    if score_weights:
        print(f"[override] planner score weights -> {score_weights}")
    if args.slack is not None:
        # _make_env passes config['slo'] to the simulator, which merges it over
        # DEFAULT_SLO, so only the slack multiple changes
        config["slo"] = {**config.get("slo", {}), "slack_factor": float(args.slack)}
        print(f"[override] SLO -> {config['slo']}")

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"Config {args.config} | M={config['environment']['num_edge_nodes']} "
          f"| episodes={args.episodes} | seeds={len(seeds)} | loads={loads}")
    print(f"Arms: {'(heuristics) ' if not args.skip_heuristics else ''}{', '.join(chosen)}")

    rows: List[Dict] = []
    raw: Dict[str, Dict] = {}
    done: set = set()
    if args.resume:
        rows, done = _resume_load(out_root)
        if done:
            print(f"[resume] {len(done)} cell(s) already finished in {out_root}; "
                  f"they will be skipped")
        else:
            print(f"[resume] nothing to reuse in {out_root}; starting fresh")
    t_start = time.time()

    for rho, (band_name, band) in [(r, b) for r in loads for b in bands]:
        tag = f"rho{rho:.2f}".replace(".", "")
        if band_name:
            tag = f"{tag}_{band_name}"
        out = out_root / tag if (len(loads) > 1 or band_name) else out_root
        out.mkdir(parents=True, exist_ok=True)
        raw[tag] = _resume_raw(out) if args.resume else {}

        def checkpoint():
            """Persist after EVERY method, not every seed.

            A concurrent-CUDA fault killed a 60-episode run mid-seed and lost the
            whole seed. An arm can cost 20+ minutes, so the checkpoint granularity
            is now one arm.
            """
            (out / "scientific_all_seeds_raw.json").write_text(
                json.dumps(raw[tag], default=str))
            pd.DataFrame(rows).to_csv(
                out_root / "revised_seed_level_metrics.csv", index=False)

        for seed in seeds:
            raw[tag].setdefault(str(seed), {})

            def _done(method: str) -> bool:
                return (round(float(rho), 4), band_name, int(seed), method) in done

            if not args.skip_heuristics:
                for m in HEURISTICS:
                    if _done(m):
                        continue
                    r = run_baseline(config, m, args.episodes, seed, wl, mt, rho,
                                     window_band=band)
                    raw[tag][str(seed)][m] = r
                    rows.append(_row(rho, seed, m, r, band_name))
                    print(f"  rho={rho:.2f} seed={seed:<3} {m:<22} "
                          f"reward {np.mean(r['episode_rewards']):>10,.0f}  "
                          f"{r['execution_time']:>6.1f}s")
                    checkpoint()

            for arm in chosen:
                if _done(arm):
                    continue
                if arm in EXPENSIVE:
                    if seed not in [int(s) for s in args.oracle_seeds.split(",")]:
                        continue
                    eps = args.oracle_episodes
                else:
                    eps = args.episodes
                if arm in MODEL_BASED or arm in MODEL_FREE:
                    fn = {"dt_dyna": run_dt_dyna, "td_mpc": run_td_mpc,
                          "dqn": run_dqn, "a2c": run_a2c}[arm]
                    r = fn(config, eps, seed, wl, mt, target_load=rho, label=arm,
                           update_every=args.update_every)
                    # Model-based and model-free baselines build their own env; band is not
                    # plumbed through them yet, so a banded run must exclude them.
                else:
                    kw = dict(RL_ARMS[arm])
                    if score_weights:
                        kw["score_weights"] = score_weights
                    r = run_rl(config, eps, seed, wl, mt, target_load=rho, label=arm,
                               update_every=args.update_every, window_band=band,
                               action_budget=args.action_budget, **kw)
                raw[tag][str(seed)][arm] = r
                rows.append(_row(rho, seed, arm, r, band_name))
                print(f"  rho={rho:.2f} seed={seed:<3} {arm:<22} "
                      f"reward {np.mean(r['episode_rewards']):>10,.0f}  "
                      f"{r['execution_time']:>6.1f}s")
                checkpoint()

        # per-load statistics, in the layout statistics_suite expects
        df = pd.DataFrame([r for r in rows
                           if r["offered_load"] == rho and r["band"] == band_name])
        df.rename(columns={"reward": "mean_reward"}).to_csv(
            out / "scientific_seed_level_metrics.csv", index=False)
        mat = load_seed_matrix(out)
        ladder = pairwise_ladder(mat)
        summary = method_summary(mat)
        stats_dir = out / "statistics"
        stats_dir.mkdir(parents=True, exist_ok=True)
        mat.to_csv(stats_dir / "stats_seed_matrix.csv")
        ladder.to_csv(stats_dir / "stats_pairwise_full.csv", index=False)
        summary.to_csv(stats_dir / "stats_method_summary.csv", index=False)
        write_report(mat, ladder, summary, stats_dir, focus="twin_full")
        print(f"\n[rho={rho:.2f}{'' if not band_name else ' band=' + band_name}] "
              f"{len(mat.columns)} methods, "
              f"{len(ladder)} comparisons -> {stats_dir}")
        print(summary[["method", "mean", "sd", "cv"]].to_string(index=False))

    pd.DataFrame(rows).to_csv(out_root / "revised_seed_level_metrics.csv", index=False)
    print(f"\n[OK] {len(rows)} runs in {(time.time()-t_start)/60:.1f} min -> {out_root}")
    return 0


def _resume_load(out_root: Path):
    """Return (rows, done) recovered from a previous, interrupted run.

    `done` is keyed on the same fields `_row` writes, so a cell counts as
    finished only if its row was actually persisted -- which the per-arm
    checkpoint guarantees.
    """
    import pandas as pd          # imported locally: the runner imports pandas
                                 # inside main(), not at module scope
    rows, done = [], set()
    csv = out_root / "revised_seed_level_metrics.csv"
    if not csv.exists():
        return rows, done
    df = pd.read_csv(csv)
    for rec in df.to_dict("records"):
        band = rec.get("band")
        if isinstance(band, float) and pd.isna(band):
            band = None
        rows.append(rec)
        done.add((round(float(rec["offered_load"]), 4), band,
                  int(rec["seed"]), str(rec["method"])))
    return rows, done


def _resume_raw(out: Path) -> Dict:
    """Recover one load/band's raw per-episode records, if they were written."""
    f = out / "scientific_all_seeds_raw.json"
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text())
    except (ValueError, OSError):
        return {}


def _row(rho: float, seed: int, method: str, r: Dict,
         band: Optional[str] = None) -> Dict:
    rw = np.asarray(r["episode_rewards"], dtype=float)
    em = r.get("episode_metrics", [])
    last = em[-1] if em else {}
    mean_of = lambda k: float(np.mean([e[k] for e in em])) if em and k in em[0] else np.nan
    return {
        "offered_load": rho, "band": band, "seed": seed, "method": method,
        "reward": float(rw.mean()), "std_reward": float(rw.std()),
        "min_reward": float(rw.min()), "max_reward": float(rw.max()),
        "num_episodes": len(rw), "execution_time": r.get("execution_time", np.nan),
        "deadline_miss_rate": mean_of("deadline_miss_rate"),
        "rejection_rate": mean_of("rejection_rate"),
        "goodput": mean_of("goodput"),
        "migrations": mean_of("migrations"),
        "cpu_utilization": mean_of("cpu_utilization"),
        "memory_utilization": mean_of("memory_utilization"),
        "prediction_error": mean_of("prediction_error"),
        "planner_usage_rate": mean_of("planner_usage_rate"),
        # arrivals, the arrival partition and the reward term by term
        "tasks_arrived": mean_of("tasks_arrived"),
        "failed_rate": mean_of("failed_rate"),
        "unresolved_rate": mean_of("unresolved_rate"),
        "term_sla_bonus_steps": mean_of("ep_sla_bonus_steps"),
        "term_v_sum": mean_of("ep_v_sum"),
        "term_mig_sum": mean_of("ep_mig_sum"),
        "term_util_sum": mean_of("ep_util_sum"),
        "partition_ok_frac": mean_of("partition_ok"),
        "action_budget": r.get("ablation_flags", {}).get("action_budget", np.nan),
    }


if __name__ == "__main__":
    raise SystemExit(main())
