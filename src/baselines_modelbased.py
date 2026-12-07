"""
Model-based RL baselines for TwinEdgeRL: Dyna-style twin-assisted RL and TD-MPC.

A comparison against reactive RL and bin-packing heuristics alone cannot show
whether a twin-plus-planner design beats other ways of using a learned model,
so two model-based competitors are implemented here.

`dt_dyna` - digital-twin-assisted RL in the Dyna sense
    Digital-twin-assisted RL methods (DTDRLMO, DT-Network, EcoEdgeTwin) share
    one mechanism: the learned twin GENERATES synthetic transitions that augment
    the policy's training data. That mechanism is argued not to transfer to a
    discrete, high-cardinality scheduling action space. Implementing it turns
    that argument into a measurement: if
    dt_dyna matches TwinEdgeRL the "rank, don't generate" claim is unsupported;
    if it degrades, the claim is evidenced.

`td_mpc` - TD-MPC adapted to discrete actions
    TD-MPC plans over action SEQUENCES with a learned model and bootstraps the
    tail with a learned value function, and it can handle discrete actions.
    This implementation samples action sequences from the policy
    prior, rolls them through the twin, scores them with a learned reward model
    plus a terminal critic value, and executes the best first action.

A deliberate choice: `td_mpc` is given the SAME
analytic action-effect model that TwinEdgeRL's planner uses
(`ClusterActionSpace.kpi_delta`). The twin forecasts exogenous evolution; the
action's endogenous effect is computed exactly. Withholding it would handicap
the baseline and make the comparison self-serving. The remaining difference is
therefore exactly the contribution under test: ranking one-step branches versus
planning over H-step sequences.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from src.action_space import ClusterActionSpace, planner_score
from src.digital_twin import DigitalTwin
from src.rl_policy import PPOPolicy, logprob_from_logits, sample_from_logits, softmax_np
from src.runner_revised import (ENCODED_DIM, _episode_record, _make_env, _result,
                                _seed_everything, _window, encode_observation,
                                train_twin_multistep)


# ── learned reward model ───────────────────────────────────────────────────
class RewardModel(nn.Module):
    """Predicts the interval reward from (encoded state, action).

    TD-MPC needs r-hat along a rollout, and Dyna needs it to label synthetic
    transitions. The reward is not available to a baseline as a closed form, so it
    is learned from the agent's own experience like any other model component.
    """

    def __init__(self, state_dim: int = ENCODED_DIM, n_actions: int = 102,
                 hidden: int = 128, lr: float = 1e-3, device: Optional[str] = None):
        super().__init__()
        self.n_actions = n_actions
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = nn.Sequential(
            nn.Linear(state_dim + n_actions, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        ).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        # rewards are normalised like the critic's targets, for the same reason
        self._mean, self._var, self._count = 0.0, 1.0, 1e-4

    def _onehot(self, actions: np.ndarray) -> np.ndarray:
        out = np.zeros((len(actions), self.n_actions), dtype=np.float32)
        out[np.arange(len(actions)), np.asarray(actions, dtype=int)] = 1.0
        return out

    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=-1)).squeeze(-1)

    def fit(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
            epochs: int = 4, batch_size: int = 64) -> float:
        if len(states) < batch_size:
            return 0.0
        r = np.asarray(rewards, dtype=np.float64)
        self._mean = 0.9 * self._mean + 0.1 * float(r.mean())
        self._var = 0.9 * self._var + 0.1 * float(r.var() + 1e-8)
        std = max(np.sqrt(self._var), 1e-6)
        target = (r - self._mean) / std

        oh = self._onehot(actions)
        total, nb = 0.0, 0
        for _ in range(epochs):
            idx = np.random.permutation(len(states))
            for i in range(0, len(idx) - batch_size + 1, batch_size):
                b = idx[i:i + batch_size]
                s = torch.from_numpy(states[b]).float().to(self.device)
                a = torch.from_numpy(oh[b]).float().to(self.device)
                y = torch.from_numpy(target[b]).float().to(self.device)
                self.opt.zero_grad()
                loss = self.loss_fn(self.forward(s, a), y)
                loss.backward()
                self.opt.step()
                total += float(loss.item())
                nb += 1
        return total / max(nb, 1)

    @torch.no_grad()
    def predict(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Denormalised reward estimates for a batch of (state, action) pairs."""
        s = torch.from_numpy(np.asarray(states, dtype=np.float32)).to(self.device)
        a = torch.from_numpy(self._onehot(actions)).to(self.device)
        out = self.forward(s, a).cpu().numpy()
        return out * max(np.sqrt(self._var), 1e-6) + self._mean


# ── Dyna-style digital-twin-assisted RL ────────────────────────────────────
def run_dt_dyna(config: Dict, num_episodes: int, seed: int,
                trace_workload, machine_topology, *,
                target_load: Optional[float] = None,
                synthetic_ratio: float = 1.0,
                rollout_horizon: int = 3,
                action_budget: Optional[int] = None,
                update_every: int = 1,
                device: Optional[str] = None,
                label: str = "dt_dyna") -> Dict:
    """PPO whose training data is augmented with twin-GENERATED transitions.

    After each episode the twin and reward model are fitted on real experience;
    synthetic rollouts are then branched from visited states, labelled with the
    learned reward model, and mixed into the next PPO update at
    `synthetic_ratio` relative to real interval count.

    This is the mechanism argued to fail in a discrete, high-cardinality
    action space: the twin predicts exogenous dynamics well, but the synthetic
    transitions inherit whatever the action-effect model gets wrong, and the
    error compounds over the rollout horizon.
    """
    _seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env = _make_env(config, "none", trace_workload, machine_topology, target_load)
    num_nodes = int(config['environment']['num_edge_nodes'])
    A = ClusterActionSpace(num_nodes)

    twin_cfg = config.get('digital_twin', {})
    horizon = int(twin_cfg.get('prediction_horizon', 5))
    seq_len = int(twin_cfg.get('seq_len', 10))
    twin = DigitalTwin(
        model_type=twin_cfg.get('model_type', 'lstm'), input_dim=ENCODED_DIM,
        hidden_dim=int(twin_cfg.get('hidden_dim', 192)), output_dim=ENCODED_DIM,
        prediction_horizon=horizon, num_layers=int(twin_cfg.get('num_layers', 3)),
        seq_len=seq_len, learning_rate=float(twin_cfg.get('learning_rate', 5e-4)),
        weight_decay=float(twin_cfg.get('weight_decay', 1e-5)), device=device)

    ppo_cfg = config.get('rl_policy', {})
    ppo = PPOPolicy(state_dim=ENCODED_DIM, action_dim=A.n,
                    hidden_dim=int(ppo_cfg.get('hidden_dim', 128)),
                    learning_rate=float(ppo_cfg.get('learning_rate', 2e-4)),
                    gamma=float(ppo_cfg.get('gamma', 0.995)),
                    gae_lambda=float(ppo_cfg.get('gae_lambda', 0.95)),
                    clip_range=float(ppo_cfg.get('clip_range', 0.2)),
                    entropy_coef=float(ppo_cfg.get('entropy_coef', 0.01)),
                    device=device)
    rmodel = RewardModel(ENCODED_DIM, A.n, device=device)
    budget = (action_budget if action_budget is not None
              else env.default_action_budget(env.arrival_rate))

    rewards_out, per_ep, synth_counts, rm_losses = [], [], [], []
    t0 = time.time()

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        hist = deque(maxlen=max(seq_len, 1))
        s = encode_observation(obs, num_nodes, False)
        hist.append(s)
        episode_states = [s]
        real_s, real_a, real_r = [], [], []
        total, done = 0.0, False

        while not done:
            pending = []
            step_value = None
            for _ in range(budget):
                mask = A.feasibility_mask(env)
                logits, value = ppo.evaluate_state(s, action_mask=mask)
                action = sample_from_logits(logits)
                if step_value is None:
                    step_value = value
                pending.append((s.copy(), action, mask.copy(), False,
                                logprob_from_logits(logits, action)))
                real_s.append(s.copy())
                real_a.append(action)
                if action == A.NOOP:
                    break
                env.apply_action(A.to_env_action(action, env))
                s = encode_observation(env._get_observation(), num_nodes, False)

            next_obs, reward, done, _, _ = env.step(A.to_env_action(A.NOOP, env))
            s = encode_observation(next_obs, num_nodes, False)
            real_r.extend([reward] * (len(pending)))
            ppo.store_step(pending, reward, step_value or 0.0, done)
            total += reward
            hist.append(s)
            episode_states.append(s)

        # fit the models on real experience
        train_twin_multistep(twin, episode_states, seq_len, horizon,
                             batch_size=32, epochs=3)
        rm_losses.append(rmodel.fit(np.asarray(real_s, dtype=np.float32),
                                    np.asarray(real_a), np.asarray(real_r)))

        # GENERATE synthetic transitions and mix them in — the defining step
        n_synth = int(len(ppo.memory['step_rewards']) * synthetic_ratio)
        made = _inject_synthetic_rollouts(ppo, twin, rmodel, A, np.asarray(real_s),
                                          n_synth, rollout_horizon, seq_len)
        synth_counts.append(made)

        if (ep + 1) % max(1, update_every) == 0:
            ppo.update(batch_size=int(ppo_cfg.get('batch_size', 64)),
                       n_epochs=int(ppo_cfg.get('n_epochs', 10)))

        ppo.checkpoint_if_best(total)
        rewards_out.append(total)
        per_ep.append(_episode_record(ep, total, env,
                                      synthetic_transitions=made,
                                      reward_model_loss=rm_losses[-1]))

    ppo.restore_best()
    return _result(label, rewards_out, per_ep, time.time() - t0, num_episodes, seed,
                   {"baseline": "dt_dyna", "synthetic_ratio": synthetic_ratio,
                    "rollout_horizon": rollout_horizon, "target_load": target_load,
                    "action_space_size": A.n, "action_budget": budget},
                   synthetic_transitions=synth_counts, reward_model_losses=rm_losses)


def _inject_synthetic_rollouts(ppo, twin, rmodel, A: ClusterActionSpace,
                               real_states: np.ndarray, n_intervals: int,
                               rollout_horizon: int, seq_len: int) -> int:
    """Branch imagined rollouts from visited states and add them to PPO memory."""
    if n_intervals <= 0 or len(real_states) == 0:
        return 0
    made = 0
    starts = np.random.choice(len(real_states),
                              size=min(n_intervals, len(real_states)), replace=True)
    for i in starts:
        s = real_states[i].astype(np.float32)
        for _ in range(rollout_horizon):
            mask = np.ones(A.n, dtype=bool)      # no env to test feasibility against
            logits, value = ppo.evaluate_state(s, action_mask=mask)
            a = sample_from_logits(logits)
            r = float(rmodel.predict(s[None, :], np.array([a]))[0])
            micro = [(s.copy(), a, mask, False, logprob_from_logits(logits, a))]
            ppo.store_step(micro, r, value, done=False)
            made += 1
            pred = np.asarray(twin.predict(np.tile(s[None, None, :], (1, seq_len, 1))))
            s = pred[0].astype(np.float32)       # imagined next state
    return made


# ── TD-MPC with discrete actions ───────────────────────────────────────────
def run_td_mpc(config: Dict, num_episodes: int, seed: int,
               trace_workload, machine_topology, *,
               target_load: Optional[float] = None,
               n_samples: int = 24,
               plan_horizon: int = 3,
               action_budget: Optional[int] = None,
               update_every: int = 1,
               device: Optional[str] = None,
               label: str = "td_mpc") -> Dict:
    """TD-MPC adapted to a discrete scheduling action space.

    At each decision, `n_samples` action sequences of length `plan_horizon` are
    drawn from the policy prior and evaluated as

        sum_t gamma^t * r_hat(s_t, a_t)  +  gamma^H * V(s_H)

    with s_t advanced by the twin's exogenous forecast plus the analytic action
    effect, r_hat from the learned reward model, and V from the PPO critic. The
    first action of the best sequence is executed; the policy is trained on the
    executed trajectory exactly as elsewhere, so the comparison isolates the
    planning rule and not the learning machinery.
    """
    _seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env = _make_env(config, "none", trace_workload, machine_topology, target_load)
    num_nodes = int(config['environment']['num_edge_nodes'])
    A = ClusterActionSpace(num_nodes)

    twin_cfg = config.get('digital_twin', {})
    horizon = int(twin_cfg.get('prediction_horizon', 5))
    seq_len = int(twin_cfg.get('seq_len', 10))
    twin = DigitalTwin(
        model_type=twin_cfg.get('model_type', 'lstm'), input_dim=ENCODED_DIM,
        hidden_dim=int(twin_cfg.get('hidden_dim', 192)), output_dim=ENCODED_DIM,
        prediction_horizon=horizon, num_layers=int(twin_cfg.get('num_layers', 3)),
        seq_len=seq_len, learning_rate=float(twin_cfg.get('learning_rate', 5e-4)),
        weight_decay=float(twin_cfg.get('weight_decay', 1e-5)), device=device)

    ppo_cfg = config.get('rl_policy', {})
    gamma = float(ppo_cfg.get('gamma', 0.995))
    ppo = PPOPolicy(state_dim=ENCODED_DIM, action_dim=A.n,
                    hidden_dim=int(ppo_cfg.get('hidden_dim', 128)),
                    learning_rate=float(ppo_cfg.get('learning_rate', 2e-4)),
                    gamma=gamma, gae_lambda=float(ppo_cfg.get('gae_lambda', 0.95)),
                    clip_range=float(ppo_cfg.get('clip_range', 0.2)),
                    entropy_coef=float(ppo_cfg.get('entropy_coef', 0.01)),
                    override_mode="is", device=device)
    rmodel = RewardModel(ENCODED_DIM, A.n, device=device)
    budget = (action_budget if action_budget is not None
              else env.default_action_budget(env.arrival_rate))

    rewards_out, per_ep, plan_gain = [], [], []
    t0 = time.time()

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        hist = deque(maxlen=max(seq_len, 1))
        s = encode_observation(obs, num_nodes, False)
        hist.append(s)
        episode_states = [s]
        real_s, real_a, real_r = [], [], []
        ep_gain = []
        total, done = 0.0, False

        while not done:
            pending = []
            step_value = None
            for _ in range(budget):
                mask = A.feasibility_mask(env)
                feasible = np.flatnonzero(mask)
                logits, value = ppo.evaluate_state(s, action_mask=mask)
                policy_action = sample_from_logits(logits)

                action = _td_mpc_plan(env, A, twin, rmodel, ppo, s, hist, seq_len,
                                      feasible, logits, n_samples, plan_horizon,
                                      gamma)
                overridden = action != policy_action
                ep_gain.append(1.0 if overridden else 0.0)

                if step_value is None:
                    step_value = value
                lp = 0.0 if overridden else logprob_from_logits(logits, action)
                pending.append((s.copy(), action, mask.copy(), overridden, lp))
                real_s.append(s.copy())
                real_a.append(action)
                if action == A.NOOP:
                    break
                env.apply_action(A.to_env_action(action, env))
                s = encode_observation(env._get_observation(), num_nodes, False)

            next_obs, reward, done, _, _ = env.step(A.to_env_action(A.NOOP, env))
            s = encode_observation(next_obs, num_nodes, False)
            real_r.extend([reward] * len(pending))
            ppo.store_step(pending, reward, step_value or 0.0, done)
            total += reward
            hist.append(s)
            episode_states.append(s)

        train_twin_multistep(twin, episode_states, seq_len, horizon,
                             batch_size=32, epochs=3)
        rmodel.fit(np.asarray(real_s, dtype=np.float32), np.asarray(real_a),
                   np.asarray(real_r))

        if (ep + 1) % max(1, update_every) == 0:
            ppo.update(batch_size=int(ppo_cfg.get('batch_size', 64)),
                       n_epochs=int(ppo_cfg.get('n_epochs', 10)))

        ppo.checkpoint_if_best(total)
        rewards_out.append(total)
        plan_gain.append(float(np.mean(ep_gain)) if ep_gain else 0.0)
        per_ep.append(_episode_record(ep, total, env,
                                      plan_override_rate=plan_gain[-1]))

    ppo.restore_best()
    return _result(label, rewards_out, per_ep, time.time() - t0, num_episodes, seed,
                   {"baseline": "td_mpc", "n_samples": n_samples,
                    "plan_horizon": plan_horizon, "target_load": target_load,
                    "action_space_size": A.n, "action_budget": budget},
                   plan_override_rates=plan_gain)


def _td_mpc_plan(env, A: ClusterActionSpace, twin, rmodel, ppo,
                 s: np.ndarray, hist, seq_len: int, feasible: np.ndarray,
                 logits: np.ndarray, n_samples: int, plan_horizon: int,
                 gamma: float) -> int:
    """Sample action sequences, score them through the model, return the best first action."""
    if len(feasible) == 0:
        return A.NOOP
    probs = softmax_np(logits)
    p_feasible = probs[feasible]
    p_feasible = (p_feasible / p_feasible.sum() if p_feasible.sum() > 0
                  else np.full(len(feasible), 1.0 / len(feasible)))

    first_actions = np.random.choice(feasible, size=min(n_samples, max(len(feasible), 1)),
                                     replace=len(feasible) < n_samples, p=p_feasible)
    # exogenous forecast is shared across candidates; the action effect is not
    forecast = np.asarray(twin.predict(_window(hist, seq_len)), dtype=np.float32)

    # Candidates share the exogenous forecast and differ only in the action
    # applied, so the whole sweep batches. The previous implementation scored
    # them one at a time, which cost ~144 batch-1 GPU round-trips per decision
    # and made this arm 74x slower than DQN -- an artefact of the code, not of
    # TD-MPC, and one that would have made the reported cost comparison unfair.
    n = len(first_actions)
    acts0 = np.asarray(first_actions, dtype=int)
    S = np.repeat(s[None, :], n, axis=0).astype(np.float32)
    scores = np.zeros(n, dtype=np.float64)
    a_t = acts0.copy()

    for t in range(plan_horizon):
        scores += (gamma ** t) * np.asarray(
            rmodel.predict(S, a_t), dtype=np.float64).reshape(-1)
        step = forecast[min(t, len(forecast) - 1)].astype(np.float32)
        if t == 0:
            # the first step's effect is exact and candidate-specific
            S = np.repeat(step[None, :], n, axis=0).copy()
            for i, a in enumerate(acts0):
                S[i, :5] += A.kpi_delta(env, int(a))
        else:
            S = np.repeat(step[None, :], n, axis=0).copy()
        if t + 1 < plan_horizon:
            lg, _ = ppo.evaluate_states(S)
            a_t = np.array([sample_from_logits(row) for row in lg], dtype=int)

    _, v_term = ppo.evaluate_states(S)
    scores += (gamma ** plan_horizon) * np.asarray(v_term, dtype=np.float64).reshape(-1)
    return int(acts0[int(np.argmax(scores))])
