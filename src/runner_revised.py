"""
Per-seed experiment runner for TwinEdgeRL on the corrected benchmark.

Design notes:

  Action space  The policy acts over the full factored action space
      (|A| = 2M + 2) with a feasibility mask, and the planner ranks those
      branches. An earlier prototype used a 4-way action and took the machine
      index from a hard-coded best-fit call.
  Twin training  The twin is trained on real multi-step targets - head h
      against s_{k+h}, not s_{k+1} tiled - over a window of `seq_len` states.
  Off-policy correction  Planner-overridden transitions (override coupling
      only) are stored with the behaviour-policy log-probability and corrected
      for in the PPO ratio.
  Offered load  Offered load is a first-class experiment parameter.
  Credit assignment  A control interval is one macro-transition: GAE runs at
      interval level and its advantage is broadcast to every micro-action inside
      it. Crediting only the last micro-action made training destructive - see
      `PPOPolicy.store_step` and `PPOPolicy.compute_gae` in src/rl_policy.py.
  Action budget parity  Heuristics place every pending task each timestep; a
      policy emitting a single action per timestep would, at ~8 tasks/step,
      carry a structural handicap rather than a policy difference. The policy
      therefore acts until it chooses no-op or exhausts a budget, and each
      micro-action is stored as its own decision point.
  Forecast ablations  `twin_kind` selects the learned twin, a persistence
      forecast, or an oracle, so the twin's contribution can be separated from
      the planner's.
"""
from __future__ import annotations

import copy
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.action_space import ClusterActionSpace
from src.digital_twin import DigitalTwin, OracleTwin, PersistenceTwin, PlanningModule
from src.rl_policy import (PPOPolicy, logprob_from_logits, sample_from_logits,
                           softmax_np)
from src.simulator import EdgeClusterEnvironment
from src.utils import MetricsTracker

ENCODED_DIM = 64


# ── state encoding ─────────────────────────────────────────────────────────
def encode_observation(obs: np.ndarray, num_nodes: int,
                       use_gnn: bool = False) -> np.ndarray:
    """Encode a raw simulator observation into a fixed ENCODED_DIM vector.

    The first five slots are the KPI scalars the planner scores
    (mean/max/spread of utilisation, queue, active), matching
    `action_space.KPI_NAMES` so a twin forecast and an analytic action delta are
    directly comparable.
    """
    vec = np.asarray(obs, dtype=np.float32).flatten()
    node_block = num_nodes * 3

    if len(vec) >= node_block + 3:
        util = vec[:node_block:3]
        queue_norm = float(vec[node_block])
        active_norm = float(vec[node_block + 1])
        time_norm = float(vec[node_block + 2])
        kpi = np.array([
            float(np.mean(util)), float(np.max(util)), float(np.std(util)),
            queue_norm, active_norm, time_norm,
        ], dtype=np.float32)
        if use_gnn and len(util) >= 2:
            us = np.sort(util)
            graph = np.array([float(np.max(util) - np.mean(util)),
                              float(np.mean(np.abs(np.diff(us)))),
                              float(np.mean(util ** 2))], dtype=np.float32)
        else:
            graph = np.zeros(3, dtype=np.float32)
        kpi = np.concatenate([kpi, graph])
    else:
        kpi = np.zeros(9, dtype=np.float32)

    stats = np.array([
        float(np.mean(vec)), float(np.std(vec) + 1e-6), float(np.min(vec)),
        float(np.max(vec)), float(np.median(vec)),
        float(np.percentile(vec, 25)), float(np.percentile(vec, 75)),
        float(np.percentile(vec, 90)),
    ], dtype=np.float32)

    n_raw = max(min(len(vec), ENCODED_DIM - len(stats) - len(kpi)), 0)
    head = vec[:n_raw] if n_raw else np.array([], dtype=np.float32)
    out = np.concatenate([kpi, stats, head])
    if len(out) < ENCODED_DIM:
        out = np.concatenate([out, np.zeros(ENCODED_DIM - len(out), dtype=np.float32)])
    return out[:ENCODED_DIM].astype(np.float32)


def _window(buf: deque, seq_len: int) -> np.ndarray:
    """Left-pad the state history to `seq_len` and shape it [1, L, D] for the twin."""
    xs = list(buf)[-seq_len:]
    if not xs:
        xs = [np.zeros(ENCODED_DIM, dtype=np.float32)]
    while len(xs) < seq_len:
        xs.insert(0, xs[0])
    return np.asarray(xs, dtype=np.float32)[None, :, :]


# ── multi-step twin training ──────────────────────────────────────────
def train_twin_multistep(twin, episode_states: List[np.ndarray],
                         seq_len: int, horizon: int,
                         batch_size: int = 32, epochs: int = 5) -> float:
    """Train the twin so head h predicts s_{k+h}.

    Building targets with
        np.tile(next_state[:, None, :], (1, horizon, 1))
    would regress every head onto s_{k+1}; horizon-spread uncertainty is then ~0
    by construction and the confidence gate almost never closes.
    """
    S = np.asarray(episode_states, dtype=np.float32)
    n = len(S)
    if n < seq_len + horizon + 1:
        return 0.0

    idx = np.arange(seq_len - 1, n - horizon)
    windows = np.stack([S[i - seq_len + 1:i + 1] for i in idx])           # [N, L, D]
    targets = np.stack([np.stack([S[i + h] for h in range(1, horizon + 1)])
                        for i in idx])                                     # [N, H, D]

    total, nb = 0.0, 0
    for _ in range(epochs):
        order = np.random.permutation(len(idx))
        for i in range(0, len(order) - batch_size + 1, batch_size):
            b = order[i:i + batch_size]
            loss = twin.train_on_batch(
                torch.from_numpy(windows[b]).float(),
                torch.from_numpy(targets[b]).float())
            total += loss
            nb += 1
    return total / max(nb, 1)


def _oracle_future(env, num_nodes: int, horizon: int,
                   use_gnn: bool) -> np.ndarray:
    """True exogenous evolution over the horizon, by rolling a copy forward on no-ops.

    Used only by the oracle ablation. Costly - one deep copy and H steps per
    decision - so the oracle is run on a reduced seed/episode budget.
    """
    clone = copy.deepcopy(env)
    noop = np.array([0, 0, 3], dtype=np.int64)
    out = []
    for _ in range(horizon):
        obs, _, done, _, _ = clone.step(noop)
        out.append(encode_observation(obs, num_nodes, use_gnn))
        if done:
            break
    while len(out) < horizon:
        out.append(out[-1] if out else np.zeros(ENCODED_DIM, dtype=np.float32))
    return np.asarray(out, dtype=np.float32)


# ── experiments ────────────────────────────────────────────────────────────
def run_baseline(config: Dict, method: str, num_episodes: int, seed: int,
                 trace_workload, machine_topology,
                 target_load: Optional[float] = None,
                 window_band: Optional[Tuple[float, float]] = None) -> Dict:
    """Heuristic scheduler under the corrected simulator."""
    _seed_everything(seed)
    env = _make_env(config, method, trace_workload, machine_topology, target_load,
                    window_band=window_band)

    rewards, per_ep = [], []
    noop = np.array([0, 0, 3], dtype=np.int64)
    t0 = time.time()
    for ep in range(num_episodes):
        env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            _, r, done, _, _ = env.step(noop)
            total += r
        rewards.append(total)
        per_ep.append(_episode_record(ep, total, env))
    return _result(method, rewards, per_ep, time.time() - t0, num_episodes, seed,
                   {"target_load": target_load, "window_band": window_band})


def run_rl(config: Dict, num_episodes: int, seed: int,
           trace_workload, machine_topology, *,
           use_twin: bool = True,
           twin_kind: str = "learned",          # learned | persistence | oracle
           use_planning: bool = True,
           planner_mode: str = "override",        # override | prior
           planner_prior_coef: float = 1.0,       # lambda, only used by "prior"
           use_gnn: bool = False,
           override_mode: str = "is",
           target_load: Optional[float] = None,
           window_band: Optional[Tuple[float, float]] = None,
           action_budget: Optional[int] = None,
           score_weights: Optional[Dict[str, float]] = None,   # planner scorer weights
           update_every: int = 1,
           device: Optional[str] = None,
           label: Optional[str] = None) -> Dict:
    """PPO, optionally with a twin and counterfactual planner, over the full action space."""
    _seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env = _make_env(config, "none", trace_workload, machine_topology, target_load,
                    window_band=window_band)
    num_nodes = int(config['environment']['num_edge_nodes'])
    A = ClusterActionSpace(num_nodes)

    twin_cfg = config.get('digital_twin', {})
    horizon = int(twin_cfg.get('prediction_horizon', 5))
    seq_len = int(twin_cfg.get('seq_len', 10))

    twin = None
    if use_twin:
        if twin_kind == "persistence":
            twin = PersistenceTwin(prediction_horizon=horizon)
            seq_len = 1
        elif twin_kind == "oracle":
            twin = OracleTwin(prediction_horizon=horizon)
            seq_len = 1
        else:
            twin = DigitalTwin(
                model_type=twin_cfg.get('model_type', 'lstm'),
                input_dim=ENCODED_DIM, hidden_dim=int(twin_cfg.get('hidden_dim', 192)),
                output_dim=ENCODED_DIM, prediction_horizon=horizon,
                num_layers=int(twin_cfg.get('num_layers', 3)),
                seq_len=seq_len,
                learning_rate=float(twin_cfg.get('learning_rate', 5e-4)),
                weight_decay=float(twin_cfg.get('weight_decay', 1e-5)),
                max_grad_norm=float(twin_cfg.get('max_grad_norm', 1.0)),
                device=device)

    planner = (PlanningModule(twin, action_space=A, score_weights=score_weights)
               if (use_twin and use_planning and twin is not None) else None)

    ppo_cfg = config.get('rl_policy', {})
    ppo = PPOPolicy(
        state_dim=ENCODED_DIM, action_dim=A.n,                 # 2M + 2 (42 at M=20)
        hidden_dim=int(ppo_cfg.get('hidden_dim', 128)),
        learning_rate=float(ppo_cfg.get('learning_rate', 2e-4)),
        gamma=float(ppo_cfg.get('gamma', 0.995)),
        gae_lambda=float(ppo_cfg.get('gae_lambda', 0.95)),
        clip_range=float(ppo_cfg.get('clip_range', 0.2)),
        max_grad_norm=float(ppo_cfg.get('max_grad_norm', 0.5)),
        entropy_coef=float(ppo_cfg.get('entropy_coef', 0.01)),
        override_mode=override_mode,
        device=device)

    budget = (action_budget if action_budget is not None
              else EdgeClusterEnvironment.default_action_budget(env.arrival_rate))

    planning_cfg = config.get('planning', {})
    err_gate = float(planning_cfg.get('prediction_error_threshold', 0.30))
    unc_gate = float(planning_cfg.get('uncertainty_threshold', 0.20))

    rewards, per_ep = [], []
    pred_errs_ep, uncert_ep, usage_ep, twin_losses, diagnostics = [], [], [], [], []

    t0 = time.time()
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        hist = deque(maxlen=max(seq_len, 1))
        s = encode_observation(obs, num_nodes, use_gnn)
        hist.append(s)
        episode_states = [s]

        total, done = 0.0, False
        ep_err, ep_unc, used, steps = [], [], 0, 0

        while not done:
            # Act up to `budget` times within this timestep, stopping early
            # on no-op, so the policy has the same opportunity to drain the queue
            # that the heuristic baselines have.
            # One macro-transition per control interval. V(s) is taken at
            # the interval's first decision and shared by all of them.
            pending: List[Tuple] = []
            step_value: Optional[float] = None
            for _ in range(budget):
                mask = A.feasibility_mask(env)
                # One actor + one critic pass; the sampled action, the executed
                # action's log-probability and the value all come from these.
                logits, value = ppo.evaluate_state(s, action_mask=mask)
                policy_action = sample_from_logits(logits)
                action, overridden = policy_action, False

                prior = None
                if planner is not None:
                    if twin_kind == "oracle":
                        twin.set_future(_oracle_future(env, num_nodes, horizon, use_gnn))
                    pred = np.asarray(twin.predict(_window(hist, seq_len)), dtype=np.float32)
                    unc = (float(np.mean(np.std(pred, axis=0)))
                           if pred.ndim == 2 and len(pred) > 1 else 0.0)
                    ep_unc.append(unc)
                    err_ma = float(np.mean(ep_err[-10:])) if ep_err else 0.0
                    unc_ma = float(np.mean(ep_unc[-10:])) if ep_unc else 0.0
                    # The confidence gate belongs to the override coupling only.
                    # Under the prior, lambda is the sole coupling parameter, so
                    # the prior is always applied.
                    if planner_mode == "prior" or (err_ma < err_gate and unc_ma < unc_gate):
                        feasible = list(np.flatnonzero(mask))
                        if planner_mode == "prior":
                            # Planner prior. The planner shapes the action DISTRIBUTION instead
                            # of replacing the action. Scores over feasible branches
                            # are standardised (so lambda is scale-free) and added to
                            # the masked actor logits; the executed action is sampled
                            # from that combination, which therefore IS the behaviour
                            # policy. Ratio == 1 at collection, so no off-policy correction is needed.
                            # lambda = 0 reduces exactly to ppo_baseline; large lambda
                            # reproduces the old always-override behaviour.
                            ranked = planner.rank_actions(
                                env, _window(hist, seq_len), feasible)
                            prior = np.zeros_like(logits, dtype=np.float32)
                            if ranked:
                                acts = np.array([a for a, _ in ranked], dtype=np.int64)
                                sc = np.array([v for _, v in ranked], dtype=np.float32)
                                sd = float(sc.std())
                                z = (sc - float(sc.mean())) / (sd if sd > 1e-8 else 1.0)
                                prior[acts] = planner_prior_coef * z
                            combined = logits + prior
                            combined[~mask.astype(bool)] = -np.inf
                            action = sample_from_logits(combined)
                            overridden = False          # on-policy by construction
                            # Planner influence = total-variation distance between the
                            # unshaped and shaped action distributions. Comparing two
                            # SAMPLES would mostly measure resampling noise (at
                            # lambda=0 two independent draws already differ ~40% of
                            # the time); TV is deterministic, is exactly 0 at
                            # lambda=0, and rises to 1 as the prior takes over.
                            p0, p1 = softmax_np(logits), softmax_np(combined)
                            used += 0.5 * float(np.abs(p1 - p0).sum())
                        else:
                            action = planner.select_best_action(
                                env, _window(hist, seq_len), feasible)
                            overridden = action != policy_action
                            used += 1

                # Log mu of the executed action.
                #
                # `override_mode` must change what is stored here, not only the
                # loss masking; otherwise "is" and "naive" record identical data
                # and abl_naive_onpolicy duplicates twin_full.
                #
                # "naive": pretend the planner's action came from pi (the
                #   treatment this ablation is supposed to isolate), so the
                #   ratio is pi_new/pi_old and starts at ~1.
                # "is"/"mask": the planner is a deterministic point mass, so
                #   log mu = 0. Note this makes the ratio pi(a|s) itself, which is
                #   bounded above by 1 and sits near 0.2 at |A|=102 -- importance
                #   sampling between a deterministic behaviour policy and a
                #   stochastic target is degenerate, and PPO's trust region does
                #   not mean what it usually means. Measured in a pilot run:
                #   mean ratio 0.20-0.25, clip fraction 0.88, relative ESS
                #   0.22-0.28, flat across all 60 updates.
                if prior is not None:
                    # Planner prior: behaviour density is the combined distribution.
                    b_logp = logprob_from_logits(logits + prior, action)
                elif overridden and override_mode == "naive":
                    b_logp = logprob_from_logits(logits, action)
                else:
                    b_logp = 0.0 if overridden else logprob_from_logits(logits, action)
                if step_value is None:
                    step_value = value
                pending.append((s.copy(), action, mask.copy(), overridden, b_logp,
                                prior))
                steps += 1

                if action == A.NOOP:
                    break
                env.apply_action(A.to_env_action(action, env))
                s = encode_observation(env._get_observation(), num_nodes, use_gnn)

            # advance the clock once; the step's reward covers every action above
            next_obs, reward, done, _, _ = env.step(A.to_env_action(A.NOOP, env))
            s_next = encode_observation(next_obs, num_nodes, use_gnn)

            if twin is not None:
                one_step = np.asarray(twin.predict(_window(hist, seq_len)))[0]
                ep_err.append(float(np.mean(np.abs(one_step - s_next))))

            # The interval's reward belongs to the interval, not to whichever
            # decision happened to end it. Every micro-action shares the advantage.
            ppo.store_step(pending, reward, step_value if step_value is not None else 0.0,
                           done)

            total += reward
            s = s_next
            hist.append(s)
            episode_states.append(s)

        # Update every `update_every` episodes. A cadence of 5 gives only six
        # gradient updates across a 30-episode run, far too few for PPO to
        # converge, so the default is every episode.
        if (ep + 1) % max(1, update_every) == 0:
            ppo.update(batch_size=int(ppo_cfg.get('batch_size', 64)),
                       n_epochs=int(ppo_cfg.get('n_epochs', 10)))
            if ppo.last_update_diagnostics:
                diagnostics.append(dict(ppo.last_update_diagnostics, episode=ep + 1))
            if isinstance(twin, DigitalTwin):
                twin_losses.append(train_twin_multistep(
                    twin, episode_states, seq_len, horizon,
                    batch_size=32, epochs=5))

        ppo.checkpoint_if_best(total)
        rewards.append(total)
        per_ep.append(_episode_record(
            ep, total, env,
            prediction_error=float(np.mean(ep_err)) if ep_err else 0.0,
            prediction_uncertainty=float(np.mean(ep_unc)) if ep_unc else 0.0,
            planner_usage_rate=used / max(steps, 1)))
        pred_errs_ep.append(per_ep[-1]['prediction_error'])
        uncert_ep.append(per_ep[-1]['prediction_uncertainty'])
        usage_ep.append(per_ep[-1]['planner_usage_rate'])

    ppo.restore_best()
    name = label or ("twin_full" if (use_twin and use_planning) else "ppo_baseline")
    return _result(name, rewards, per_ep, time.time() - t0, num_episodes, seed, {
        "use_twin": use_twin, "twin_kind": twin_kind if use_twin else None,
        "use_planning": use_planning, "use_gnn": use_gnn,
        "override_mode": override_mode, "planner_mode": planner_mode,
        "planner_prior_coef": planner_prior_coef, "target_load": target_load,
        "window_band": window_band,
        "action_space_size": A.n, "action_budget": budget,
        "update_every": update_every,
    }, prediction_errors=pred_errs_ep, prediction_uncertainties=uncert_ep,
       planner_usage_rates=usage_ep, twin_losses=twin_losses,
       ppo_diagnostics=diagnostics)


# ── helpers ────────────────────────────────────────────────────────────────
def _seed_everything(seed: Optional[int]) -> None:
    if seed is None:
        return
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_env(config, strategy, trace_workload, machine_topology, target_load,
              window_band=None):
    return EdgeClusterEnvironment(
        num_nodes=int(config['environment']['num_edge_nodes']),
        episode_length=int(config['simulation']['episode_length']),
        arrival_rate=config['simulation'].get('arrival_rate', 0.5),
        auto_place_strategy=strategy,
        config=config.get('environment', {}),
        trace_workload=trace_workload,
        machine_topology=machine_topology,
        target_load=target_load,
        window_band=window_band,                               # burstiness stratum
        reward_weights=config.get('reward', None),
        slo=config.get('slo', None))


def _episode_record(ep: int, total: float, env, **extra) -> Dict:
    m = env.get_metrics()
    rec = {
        'episode': ep + 1,
        'reward': float(total),
        'sla_violations': float(m['sla_violations']),
        'deadline_miss_rate': float(m['deadline_miss_rate_per_admitted']),
        'rejection_rate': float(m['rejection_rate']),
        'goodput': float(m['goodput']),
        'tasks_arrived': float(m['tasks_arrived']),
        'tasks_completed': float(m['tasks_completed']),
        'migrations': float(m['migrations']),
        'avg_utilization': float(m['avg_utilization']),
        'cpu_utilization': float(m['cpu_utilization']),
        'memory_utilization': float(m['memory_utilization']),
    }
    # Arrival partition and per-term reward sums, logged per episode
    for k in ('tasks_completed_on_time', 'tasks_completed_late',
              'tasks_missed_unfinished', 'tasks_rejected', 'tasks_failed',
              'tasks_unresolved', 'failed_rate', 'unresolved_rate',
              'ep_sla_bonus_steps', 'ep_v_sum', 'ep_mig_sum', 'ep_util_sum'):
        if k in m:
            rec[k] = float(m[k])
    if 'partition_ok' in m:
        rec['partition_ok'] = bool(m['partition_ok'])
    rec['total_reward_env'] = float(m.get('total_reward', np.nan))
    rec.update(extra)
    return rec


def _result(method, rewards, per_ep, elapsed, num_episodes, seed, flags, **extra) -> Dict:
    out = {
        'method': method,
        'episode_rewards': rewards,
        'episode_metrics': per_ep,
        'execution_time': elapsed,
        'num_episodes': num_episodes,
        'seed': seed,
        'ablation_flags': flags,
    }
    out.update(extra)
    return out
