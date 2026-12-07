# Re-run the study exactly as reported (commands taken from results\*\stage.json).
# Outputs go to runs\ so the shipped results\ are never overwritten.
#
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1               # all stages (about 56 GPU-hours on one RTX 3090)
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 -Stages S1,S5  # selected stages only
param([string[]]$Stages = @("S1","S2","S3","S4","S5","S6","S7","S8","S9"), [string]$Python = "python")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
function Invoke-Run([string]$Stage, [string]$Out, [string[]]$RunArgs) {
    if ($Stages -notcontains $Stage) { return }
    Write-Host "=== $Stage -> $Out"
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    # stage.json records the run (and any reward-weight override the integrity check needs)
    Copy-Item -Force (Join-Path "results" ($Out -replace '^runs/', '') | Join-Path -ChildPath "stage.json") (Join-Path $Out "stage.json")
    & $Python -u run_revised_study.py @RunArgs
    if ($LASTEXITCODE -ne 0) { throw "$Stage failed: $Out" }
    & $Python tools/check_invariants.py $Out
    if ($LASTEXITCODE -ne 0) { throw "Integrity check failed: $Out" }
}

# S1
Invoke-Run "S1" "runs/S1_headline" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "60", "--seeds", "7,11,13,17,19,23,29,31,37,41,43,47,53,59,61", "--arms", "ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4", "--output", "runs/S1_headline", "--resume")
# S2
Invoke-Run "S2" "runs/S2_m200" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "200", "--episodes", "30", "--seeds", "7,11,13", "--arms", "ppo_baseline,twin_prior_lam4", "--output", "runs/S2_m200", "--resume")
# S3
Invoke-Run "S3" "runs/S3_sens/control" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/control", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/reward_alpha_hi" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--reward-weights", "alpha=40.0", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/reward_alpha_hi", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/reward_alpha_lo" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--reward-weights", "alpha=2.5", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/reward_alpha_lo", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/reward_delta_16" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--reward-weights", "delta=16.0", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/reward_delta_16", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/reward_delta_4" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--reward-weights", "delta=4.0", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/reward_delta_4", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_active_hi" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "active=1.5", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_active_hi", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_active_lo" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "active=0.5", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_active_lo", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_balance_hi" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "balance=0.75", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_balance_hi", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_balance_lo" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "balance=0.25", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_balance_lo", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_overload_hi" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "overload=6.0", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_overload_hi", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_overload_lo" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "overload=2.0", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_overload_lo", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_queue_hi" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "queue=4.5", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_queue_hi", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_queue_lo" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "queue=1.5", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_queue_lo", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_util_hi" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "util=0.75", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_util_hi", "--resume", "--skip-heuristics")
Invoke-Run "S3" "runs/S3_sens/score_util_lo" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--score-weights", "util=0.25", "--seeds", "7,11,13", "--arms", "twin_prior_lam4", "--output", "runs/S3_sens/score_util_lo", "--resume", "--skip-heuristics")
# S4
Invoke-Run "S4" "runs/S4_slack/slack_110" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--slack", "1.10", "--seeds", "7,11,13", "--arms", "ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4", "--output", "runs/S4_slack/slack_110", "--resume")
Invoke-Run "S4" "runs/S4_slack/slack_125" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--slack", "1.25", "--seeds", "7,11,13", "--arms", "ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4", "--output", "runs/S4_slack/slack_125", "--resume")
Invoke-Run "S4" "runs/S4_slack/slack_150" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--slack", "1.50", "--seeds", "7,11,13", "--arms", "ppo_baseline,dqn,a2c,dt_dyna,td_mpc,prior_persistence_lam4,twin_prior_lam4", "--output", "runs/S4_slack/slack_150", "--resume")
# S5
Invoke-Run "S5" "runs/S5_lambda" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "60", "--seeds", "7,11,13", "--arms", "ppo_baseline,twin_prior_lam0,twin_prior,twin_prior_lam4,twin_prior_lam8,twin_full", "--output", "runs/S5_lambda", "--resume")
# S6
Invoke-Run "S6" "runs/S6_m50" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "50", "--episodes", "30", "--seeds", "7,11,13", "--arms", "ppo_baseline,twin_prior_lam4,a2c", "--output", "runs/S6_m50", "--resume")
# S7
Invoke-Run "S7" "runs/S7_bands" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "30", "--bands", "quiescent:0,0.25;bursty:0.75,1.0", "--seeds", "7,11,13", "--arms", "ppo_baseline,twin_prior_lam4,prior_persistence_lam4", "--output", "runs/S7_bands", "--resume")
# S8
Invoke-Run "S8" "runs/S8_laminf" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "60", "--seeds", "7,11,13", "--arms", "twin_prior_laminf", "--output", "runs/S8_laminf", "--resume", "--skip-heuristics")
# S9
Invoke-Run "S9" "runs/S9_oracle" @("--loads", "1.10", "--update-every", "1", "--episode-length", "400", "--nodes", "20", "--episodes", "10", "--oracle-seeds", "7,11,13", "--oracle-episodes", "10", "--seeds", "7,11,13", "--arms", "prior_oracle_lam4,twin_prior_lam4,prior_persistence_lam4", "--output", "runs/S9_oracle", "--resume")
Write-Host "[OK] done"
