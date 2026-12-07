#!/usr/bin/env bash
# Re-run the study exactly as reported (commands taken from results/*/stage.json).
# Outputs go to runs/ so the shipped results/ are never overwritten.
#
#   bash scripts/reproduce.sh            # all stages (about 56 GPU-hours on one RTX 3090)
#   bash scripts/reproduce.sh S1 S5      # selected stages only
#
# Run from anywhere; the script changes to the repository root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=(S1 S2 S3 S4 S5 S6 S7 S8 S9)
want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }
run() {  # run <stage> <output> <args...>
  local stage="$1" out="$2"; shift 2
  want "$stage" || return 0
  echo "=== $stage -> $out"
  mkdir -p "$out"
  # stage.json records the run (and any reward-weight override the integrity check needs)
  cp "results/${out#runs/}/stage.json" "$out/stage.json"
  "$PY" -u run_revised_study.py "$@"
  "$PY" tools/check_invariants.py "$out"
}

# S1
run S1 runs/S1_headline --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 60 --seeds 7,11,13,17,19,23,29,31,37,41,43,47,53,59,61 --arms ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4 --output runs/S1_headline --resume
# S2
run S2 runs/S2_m200 --loads 1.10 --update-every 1 --episode-length 400 --nodes 200 --episodes 30 --seeds 7,11,13 --arms ppo_baseline,twin_prior_lam4 --output runs/S2_m200 --resume
# S3
run S3 runs/S3_sens/control --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/control --resume --skip-heuristics
run S3 runs/S3_sens/reward_alpha_hi --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --reward-weights alpha=40.0 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/reward_alpha_hi --resume --skip-heuristics
run S3 runs/S3_sens/reward_alpha_lo --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --reward-weights alpha=2.5 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/reward_alpha_lo --resume --skip-heuristics
run S3 runs/S3_sens/reward_delta_16 --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --reward-weights delta=16.0 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/reward_delta_16 --resume --skip-heuristics
run S3 runs/S3_sens/reward_delta_4 --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --reward-weights delta=4.0 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/reward_delta_4 --resume --skip-heuristics
run S3 runs/S3_sens/score_active_hi --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights active=1.5 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_active_hi --resume --skip-heuristics
run S3 runs/S3_sens/score_active_lo --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights active=0.5 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_active_lo --resume --skip-heuristics
run S3 runs/S3_sens/score_balance_hi --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights balance=0.75 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_balance_hi --resume --skip-heuristics
run S3 runs/S3_sens/score_balance_lo --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights balance=0.25 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_balance_lo --resume --skip-heuristics
run S3 runs/S3_sens/score_overload_hi --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights overload=6.0 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_overload_hi --resume --skip-heuristics
run S3 runs/S3_sens/score_overload_lo --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights overload=2.0 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_overload_lo --resume --skip-heuristics
run S3 runs/S3_sens/score_queue_hi --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights queue=4.5 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_queue_hi --resume --skip-heuristics
run S3 runs/S3_sens/score_queue_lo --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights queue=1.5 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_queue_lo --resume --skip-heuristics
run S3 runs/S3_sens/score_util_hi --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights util=0.75 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_util_hi --resume --skip-heuristics
run S3 runs/S3_sens/score_util_lo --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --score-weights util=0.25 --seeds 7,11,13 --arms twin_prior_lam4 --output runs/S3_sens/score_util_lo --resume --skip-heuristics
# S4
run S4 runs/S4_slack/slack_110 --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --slack 1.10 --seeds 7,11,13 --arms ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4 --output runs/S4_slack/slack_110 --resume
run S4 runs/S4_slack/slack_125 --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --slack 1.25 --seeds 7,11,13 --arms ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4 --output runs/S4_slack/slack_125 --resume
run S4 runs/S4_slack/slack_150 --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --slack 1.50 --seeds 7,11,13 --arms ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4 --output runs/S4_slack/slack_150 --resume
# S5
run S5 runs/S5_lambda --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 60 --seeds 7,11,13 --arms ppo_baseline,twin_prior_lam0,twin_prior,twin_prior_lam4,twin_prior_lam8,twin_full --output runs/S5_lambda --resume
# S6
run S6 runs/S6_m50 --loads 1.10 --update-every 1 --episode-length 400 --nodes 50 --episodes 30 --seeds 7,11,13 --arms ppo_baseline,twin_prior_lam4,a2c --output runs/S6_m50 --resume
# S7
run S7 runs/S7_bands --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 30 --bands 'quiescent:0,0.25;bursty:0.75,1.0' --seeds 7,11,13 --arms ppo_baseline,twin_prior_lam4,prior_persistence_lam4 --output runs/S7_bands --resume
# S8
run S8 runs/S8_laminf --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 60 --seeds 7,11,13 --arms twin_prior_laminf --output runs/S8_laminf --resume --skip-heuristics
# S9
run S9 runs/S9_oracle --loads 1.10 --update-every 1 --episode-length 400 --nodes 20 --episodes 10 --oracle-seeds 7,11,13 --oracle-episodes 10 --seeds 7,11,13 --arms prior_oracle_lam4,twin_prior_lam4,prior_persistence_lam4 --output runs/S9_oracle --resume
echo "[OK] done"
