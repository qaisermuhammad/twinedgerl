"""
Model-free deep RL baselines for TwinEdgeRL: DQN and A2C.

Both act over the same factored scheduling action space (|A| = 2M + 2) with the
same per-step feasibility mask and the same action budget per control interval
as TwinEdgeRL, and both are trained on the same interval reward.
The comparison therefore isolates the learning rule, which is the only thing it
should isolate. Neither uses the twin or the planner - that is the point.

DQN   double DQN with a target network, a uniform replay buffer and
      epsilon-greedy exploration restricted to feasible branches. Infeasible
      branches are masked to -inf before the argmax and before the target's
      max, so the bootstrap never leaks value through actions the environment
      would reject.

A2C   synchronous advantage actor-critic with n-step returns and an entropy
      bonus. Shares the value-normalisation fix in src/rl_policy.py because it faces the
      same problem: with gamma = 0.995 and interval rewards near +10, returns
      sit near 2,000 and a critic initialised near zero cannot fit them.
"""
from __future__ import annotations

import random
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.action_space import ClusterActionSpace
from src.runner_revised import (ENCODED_DIM, _episode_record, _make_env, _result,
                                _seed_everything, encode_observation)


def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inp, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out),
    )


def _masked(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    out[~np.asarray(mask, dtype=bool)] = -np.inf
    if not np.isfinite(out).any():
        return np.asarray(values, dtype=np.float64)
    return out


# ── DQN ────────────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buf: deque = deque(maxlen=capacity)

    def add(self, s, a, r, s2, done, mask2):
        self.buf.append((s, a, r, s2, done, mask2))

    def sample(self, n: int):
        batch = random.sample(self.buf, n)
        s, a, r, s2, d, m2 = zip(*batch)
        return (np.asarray(s, dtype=np.float32), np.asarray(a, dtype=np.int64),
                np.asarray(r, dtype=np.float32), np.asarray(s2, dtype=np.float32),
                np.asarray(d, dtype=np.float32), np.asarray(m2, dtype=bool))

    def __len__(self):
        return len(self.buf)


def run_dqn(config: Dict, num_episodes: int, seed: int,
            trace_workload, machine_topology, *,
            target_load: Optional[float] = None,
            action_budget: Optional[int] = None,
            buffer_size: int = 100_000,
            batch_size: int = 64,
            target_sync: int = 500,
            eps_start: float = 1.0,
            eps_end: float = 0.05,
            eps_decay_episodes: int = 30,
            device: Optional[str] = None,
            label: str = "dqn",
            **_ignored) -> Dict:
    """Double DQN with masked action selection and masked bootstrap targets."""
    _seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env = _make_env(config, "none", trace_workload, machine_topology, target_load)
    num_nodes = int(config['environment']['num_edge_nodes'])
    A = ClusterActionSpace(num_nodes)

    cfg = config.get('rl_policy', {})
    gamma = float(cfg.get('gamma', 0.995))
    hidden = int(cfg.get('hidden_dim', 128))
    lr = float(cfg.get('learning_rate', 2e-4))

    q = _mlp(ENCODED_DIM, hidden, A.n).to(device)
    q_target = _mlp(ENCODED_DIM, hidden, A.n).to(device)
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    loss_fn = nn.SmoothL1Loss()

    buf = ReplayBuffer(buffer_size)
    budget = (action_budget if action_budget is not None
              else env.default_action_budget(env.arrival_rate))

    # same return normalisation as PPOPolicy, for the same reason
    ret_mean, ret_var, ret_n = 0.0, 1.0, 1e-4

    rewards_out, per_ep, losses = [], [], []
    steps_done = 0
    t0 = time.time()

    for ep in range(num_episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / max(eps_decay_episodes, 1))
        obs, _ = env.reset(seed=seed + ep)
        s = encode_observation(obs, num_nodes, False)
        total, done = 0.0, False
        ep_loss = []

        while not done:
            transitions = []
            for _ in range(budget):
                mask = A.feasibility_mask(env)
                feasible = np.flatnonzero(mask)
                if random.random() < eps:
                    a = int(np.random.choice(feasible))
                else:
                    with torch.no_grad():
                        qs = q(torch.from_numpy(s).float().unsqueeze(0).to(device))
                    a = int(np.argmax(_masked(qs.squeeze(0).cpu().numpy(), mask)))
                transitions.append((s.copy(), a))
                if a == A.NOOP:
                    break
                env.apply_action(A.to_env_action(a, env))
                s = encode_observation(env._get_observation(), num_nodes, False)

            next_obs, reward, done, _, _ = env.step(A.to_env_action(A.NOOP, env))
            s2 = encode_observation(next_obs, num_nodes, False)
            mask2 = A.feasibility_mask(env)

            # the interval's reward is shared by every decision inside it
            for (st, a) in transitions:
                buf.add(st, a, reward, s2, float(done), mask2)
            total += reward
            s = s2
            steps_done += 1

            if len(buf) >= max(batch_size * 4, 512):
                bs, ba, br, bs2, bd, bm2 = buf.sample(batch_size)
                ret_mean = 0.99 * ret_mean + 0.01 * float(br.mean())
                ret_var = 0.99 * ret_var + 0.01 * float(br.var() + 1e-8)
                std = max(np.sqrt(ret_var), 1e-6)

                ts = torch.from_numpy(bs).to(device)
                ts2 = torch.from_numpy(bs2).to(device)
                ta = torch.from_numpy(ba).to(device)
                tr = torch.from_numpy((br - ret_mean) / std).to(device)
                td = torch.from_numpy(bd).to(device)

                with torch.no_grad():
                    # double DQN: online net picks, target net evaluates; both masked
                    q_online_next = q(ts2).cpu().numpy()
                    q_online_next[~bm2] = -np.inf
                    best = np.argmax(q_online_next, axis=1)
                    q_tgt_next = q_target(ts2).gather(
                        1, torch.from_numpy(best).long().unsqueeze(1).to(device)).squeeze(1)
                    target = tr + gamma * (1 - td) * q_tgt_next

                pred = q(ts).gather(1, ta.unsqueeze(1)).squeeze(1)
                opt.zero_grad()
                loss = loss_fn(pred, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q.parameters(), 0.5)
                opt.step()
                ep_loss.append(float(loss.item()))

                if steps_done % target_sync == 0:
                    q_target.load_state_dict(q.state_dict())

        rewards_out.append(total)
        losses.append(float(np.mean(ep_loss)) if ep_loss else 0.0)
        per_ep.append(_episode_record(ep, total, env, epsilon=eps, td_loss=losses[-1]))

    return _result(label, rewards_out, per_ep, time.time() - t0, num_episodes, seed,
                   {"baseline": "dqn", "target_load": target_load,
                    "action_space_size": A.n, "action_budget": budget,
                    "eps_end": eps_end}, td_losses=losses)


# ── A2C ────────────────────────────────────────────────────────────────────
def run_a2c(config: Dict, num_episodes: int, seed: int,
            trace_workload, machine_topology, *,
            target_load: Optional[float] = None,
            action_budget: Optional[int] = None,
            n_step: int = 20,
            value_coef: float = 0.5,
            device: Optional[str] = None,
            label: str = "a2c",
            **_ignored) -> Dict:
    """Advantage actor-critic with n-step returns and masked action sampling."""
    _seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    env = _make_env(config, "none", trace_workload, machine_topology, target_load)
    num_nodes = int(config['environment']['num_edge_nodes'])
    A = ClusterActionSpace(num_nodes)

    cfg = config.get('rl_policy', {})
    gamma = float(cfg.get('gamma', 0.995))
    hidden = int(cfg.get('hidden_dim', 128))
    lr = float(cfg.get('learning_rate', 2e-4))
    ent_coef = float(cfg.get('entropy_coef', 0.01))

    actor = _mlp(ENCODED_DIM, hidden, A.n).to(device)
    critic = _mlp(ENCODED_DIM, hidden, 1).to(device)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr)

    budget = (action_budget if action_budget is not None
              else env.default_action_budget(env.arrival_rate))
    ret_mean, ret_var = 0.0, 1.0

    rewards_out, per_ep = [], []
    t0 = time.time()

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = encode_observation(obs, num_nodes, False)
        total, done = 0.0, False
        traj: List[Tuple] = []

        while not done:
            transitions = []
            for _ in range(budget):
                mask = A.feasibility_mask(env)
                with torch.no_grad():
                    logits = actor(torch.from_numpy(s).float().unsqueeze(0).to(device))
                ml = _masked(logits.squeeze(0).cpu().numpy(), mask)
                p = np.exp(ml - np.max(ml[np.isfinite(ml)]))
                p[~np.isfinite(ml)] = 0.0
                p = p / p.sum() if p.sum() > 0 else np.full(A.n, 1.0 / A.n)
                a = int(np.random.choice(A.n, p=p))
                transitions.append((s.copy(), a, mask.copy()))
                if a == A.NOOP:
                    break
                env.apply_action(A.to_env_action(a, env))
                s = encode_observation(env._get_observation(), num_nodes, False)

            next_obs, reward, done, _, _ = env.step(A.to_env_action(A.NOOP, env))
            s = encode_observation(next_obs, num_nodes, False)
            for (st, a, mk) in transitions:
                traj.append((st, a, mk, reward, done))
            total += reward

            if len(traj) >= n_step or done:
                _a2c_update(actor, critic, opt, traj, s, gamma, ent_coef,
                            value_coef, device, A.n,
                            ret_mean, ret_var)
                r_all = np.asarray([t[3] for t in traj], dtype=np.float64)
                ret_mean = 0.99 * ret_mean + 0.01 * float(r_all.mean())
                ret_var = 0.99 * ret_var + 0.01 * float(r_all.var() + 1e-8)
                traj = []

        rewards_out.append(total)
        per_ep.append(_episode_record(ep, total, env))

    return _result(label, rewards_out, per_ep, time.time() - t0, num_episodes, seed,
                   {"baseline": "a2c", "target_load": target_load,
                    "action_space_size": A.n, "action_budget": budget,
                    "n_step": n_step})


def _a2c_update(actor, critic, opt, traj, last_state, gamma, ent_coef,
                value_coef, device, n_actions, ret_mean, ret_var) -> None:
    states = torch.from_numpy(np.asarray([t[0] for t in traj], dtype=np.float32)).to(device)
    actions = torch.from_numpy(np.asarray([t[1] for t in traj], dtype=np.int64)).to(device)
    masks = torch.from_numpy(np.asarray([t[2] for t in traj], dtype=bool)).to(device)
    rewards = np.asarray([t[3] for t in traj], dtype=np.float32)
    dones = np.asarray([t[4] for t in traj], dtype=np.float32)

    std = max(np.sqrt(ret_var), 1e-6)
    with torch.no_grad():
        boot = float(critic(torch.from_numpy(last_state).float().unsqueeze(0).to(device)).item())
    returns = np.zeros(len(traj), dtype=np.float32)
    running = boot
    for i in reversed(range(len(traj))):
        running = (rewards[i] - ret_mean) / std + gamma * running * (1 - dones[i])
        returns[i] = running
    treturns = torch.from_numpy(returns).to(device)

    logits = actor(states)
    logits = logits.masked_fill(~masks, float("-inf"))
    dist = torch.distributions.Categorical(logits=logits)
    values = critic(states).squeeze(-1)
    advantage = (treturns - values).detach()

    policy_loss = -(dist.log_prob(actions) * advantage).mean()
    value_loss = ((treturns - values) ** 2).mean()
    entropy = dist.entropy().mean()

    opt.zero_grad()
    (policy_loss + value_coef * value_loss - ent_coef * entropy).backward()
    torch.nn.utils.clip_grad_norm_(
        list(actor.parameters()) + list(critic.parameters()), 0.5)
    opt.step()
