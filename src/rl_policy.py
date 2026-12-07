"""
RL policies for edge orchestration (PPO and TD3).

Action space  PPO acts over the full factored scheduling action space
    (|A| = 2M + 2, e.g. 102 for M = 50) defined in src/action_space.py, with a
    per-step feasibility mask, so the policy chooses a machine and not only an
    action *type*.

Off-policy correction (override coupling)  Planner-overridden transitions are
    not treated as on-policy. The executed behaviour policy is the composite

        mu(.|s) = (1 - g(s)) * pi(.|s) + g(s) * delta_{planner(s)}

    where g(s) is the confidence gate. The PPO ratio is pi_new(a|s)/mu(a|s)
    rather than pi_new(a|s)/pi_old(a|s), so the clipped surrogate is again a
    bound on improvement. `override_mode` selects the treatment:
      "is"    - importance ratio against mu, with PPO clipping (default)
      "mask"  - overridden steps update the critic but not the actor
      "naive" - treat overrides as on-policy; retained for the ablation that
                quantifies the bias this correction removes.
    `last_update_diagnostics` reports the override fraction, mean importance
    ratio, clip fraction and effective sample size, so the bias is measured
    rather than asserted.

Planner prior  With `planner_mode="prior"` (see src/runner_revised.py) the
    planner's standardised scores are added to the actor logits instead of
    replacing the action, so the behaviour policy is the policy itself and the
    ratio starts at exactly 1.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, Optional, List
from collections import deque


class PolicyNetwork(nn.Module):
    """Policy network for RL agents."""
    
    def __init__(self, 
                 input_dim: int,
                 hidden_dim: int,
                 output_dim: int,
                 num_layers: int = 3):
        """
        Initialize policy network.
        
        Args:
            input_dim: State dimension
            hidden_dim: Hidden layer dimension
            output_dim: Action dimension
            num_layers: Number of layers
        """
        super().__init__()
        
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
        
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(state)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Stable softmax over a 1-D logit vector, tolerating -inf entries."""
    x = np.asarray(logits, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        return np.full(x.shape, 1.0 / x.size)
    x = np.where(finite, x, -np.inf)
    x = x - x[finite].max()
    e = np.where(finite, np.exp(x), 0.0)
    total = e.sum()
    return (e / total) if total > 0 else np.full(x.shape, 1.0 / x.size)


def sample_from_logits(logits: np.ndarray) -> int:
    """Sample an action index from masked logits (companion to evaluate_state)."""
    p = softmax_np(logits)
    return int(np.random.choice(len(p), p=p))


def logprob_from_logits(logits: np.ndarray, action: int) -> float:
    """log pi(action) from masked logits, matching Categorical(logits=...)."""
    p = softmax_np(logits)
    return float(np.log(max(p[int(action)], 1e-300)))


class PPOPolicy:
    """Proximal Policy Optimization for edge orchestration."""
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 128,
                 learning_rate: float = 3e-4,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_range: float = 0.2,
                 max_grad_norm: float = 0.5,
                 entropy_coef: float = 0.01,
                 total_updates: int = 0,
                 override_mode: str = "is",
                 device: Optional[str] = None):
        """
        Initialize PPO policy.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension
            hidden_dim: Hidden layer dimension
            learning_rate: Learning rate
            gamma: Discount factor
            gae_lambda: GAE lambda
            clip_range: PPO clip range
            max_grad_norm: Maximum gradient norm for clipping
            entropy_coef: Entropy bonus coefficient
            total_updates: Total expected PPO updates (for LR scheduling, 0=no scheduling)
            device: Device (cpu/cuda)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.max_grad_norm = max_grad_norm
        self.entropy_coef = entropy_coef
        if override_mode not in ("is", "mask", "naive"):
            raise ValueError(f"override_mode must be is|mask|naive, got {override_mode}")
        self.override_mode = override_mode
        self.last_update_diagnostics: Dict[str, float] = {}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Networks
        self.actor = PolicyNetwork(state_dim, hidden_dim, action_dim).to(self.device)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        
        # LR schedulers (cosine annealing to 10% of initial LR)
        self._actor_scheduler = None
        self._critic_scheduler = None
        if total_updates > 0:
            self._actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.actor_optimizer, T_max=total_updates, eta_min=learning_rate * 0.1
            )
            self._critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.critic_optimizer, T_max=total_updates, eta_min=learning_rate * 0.1
            )
        
        # Running return statistics for value normalisation
        self._ret_mean = 0.0
        self._ret_var = 1.0
        self._ret_count = 1e-4

        # Best-policy checkpointing
        self._best_reward = -float('inf')
        self._best_actor_state = None
        self._best_critic_state = None
        
        # Memory
        self.memory = {
            'states': [],
            'actions': [],
            'rewards': [],
            'values': [],
            'log_probs': [],          # log mu(a|s): behaviour policy
            'dones': [],
            'masks': [],              # per-step feasibility mask
            'overridden': [],         # was this step chosen by the planner?
            'priors': [],             # planner prior added to the logits
            'groups': [],             # index of the control interval
            'step_rewards': [],       # one reward per control interval
            'step_values': [],        # V(s) at the interval's first micro-action
            'step_dones': [],         # terminal flag per interval
        }
    
    def _update_return_stats(self, returns: np.ndarray) -> None:
        """Welford-style running update of the return mean and variance."""
        batch_mean = float(np.mean(returns))
        batch_var = float(np.var(returns))
        n = float(len(returns))
        delta = batch_mean - self._ret_mean
        tot = self._ret_count + n
        self._ret_mean += delta * n / tot
        m_a = self._ret_var * self._ret_count
        m_b = batch_var * n
        self._ret_var = (m_a + m_b + delta ** 2 * self._ret_count * n / tot) / tot
        self._ret_count = tot

    @property
    def _ret_std(self) -> float:
        return float(max(np.sqrt(self._ret_var), 1e-6))

    def _denorm_value(self, v):
        """Map the critic's normalised output back to reward units."""
        return v * self._ret_std + self._ret_mean

    def _masked_logits(self, logits: torch.Tensor,
                       mask: Optional[torch.Tensor]) -> torch.Tensor:
        """Set infeasible branches to -inf so they receive no probability."""
        if mask is None:
            return logits
        if mask.dtype != torch.bool:
            mask = mask.bool()
        safe = mask.any(dim=-1, keepdim=True)
        mask = torch.where(safe, mask, torch.ones_like(mask))   # never mask everything
        return logits.masked_fill(~mask, float("-inf"))

    def evaluate_state(self, state: np.ndarray,
                       action_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
        """One actor pass and one critic pass on `state`; returns (masked logits, value).

        PERFORMANCE NOTE. The runner previously called select_action, get_value and
        behaviour_log_prob separately for every decision - three batch-1 round-trips
        to the GPU on the same state. At ~5,000 micro-actions per episode that is
        ~15,000 round-trips per episode, and the loop is latency-bound rather than
        compute-bound. Callers now take the logits and value once and derive the
        sampled action and its log-probability from them in NumPy, which is
        arithmetically identical and roughly three times faster.
        """
        st = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        mk = (torch.from_numpy(np.asarray(action_mask)).bool().unsqueeze(0).to(self.device)
              if action_mask is not None else None)
        with torch.no_grad():
            logits = self._masked_logits(self.actor(st), mk)
            value = self.critic(st)
        return logits.squeeze(0).cpu().numpy(), float(self._denorm_value(value.item()))

    def evaluate_states(self, states: np.ndarray,
                        action_masks: Optional[np.ndarray] = None
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """Batched `evaluate_state`: one actor pass and one critic pass for N states.

        PERFORMANCE NOTE. TD-MPC scores `n_samples` candidate sequences over a
        `plan_horizon`, and the first implementation called the batch-1
        `evaluate_state` once per candidate per step -- about 144 GPU
        round-trips per decision, which made the arm 74x slower than DQN on the
        same hardware. That is an artefact of the implementation, not of TD-MPC,
        and reporting it as a cost of the algorithm would be an unfair
        comparison. Candidates share a forecast and differ only in the action
        applied, so they batch exactly.
        """
        st = torch.from_numpy(np.asarray(states, dtype=np.float32)).float().to(self.device)
        mk = (torch.from_numpy(np.asarray(action_masks)).bool().to(self.device)
              if action_masks is not None else None)
        with torch.no_grad():
            logits = self._masked_logits(self.actor(st), mk)
            values = self.critic(st).squeeze(-1)
        v = values.cpu().numpy().reshape(-1)
        return logits.cpu().numpy(), np.array([self._denorm_value(float(x)) for x in v])

    def select_action(self, state: np.ndarray,
                      action_mask: Optional[np.ndarray] = None) -> Tuple[int, float]:
        """
        Sample an action from the policy, restricted to feasible branches.

        Args:
            state: Current encoded state
            action_mask: Boolean array of length action_dim; False = infeasible

        Returns:
            (action, log_prob under pi)
        """
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        mask_tensor = (torch.from_numpy(np.asarray(action_mask)).bool()
                       .unsqueeze(0).to(self.device)) if action_mask is not None else None

        with torch.no_grad():
            logits = self._masked_logits(self.actor(state_tensor), mask_tensor)

        action_dist = torch.distributions.Categorical(logits=logits)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action)

        return action.item(), log_prob.item()
    
    def store_transition(self,
                        state: np.ndarray,
                        action: int,
                        reward: float,
                        value: float,
                        log_prob: float,
                        done: bool,
                        action_mask: Optional[np.ndarray] = None,
                        overridden: bool = False) -> None:
        """Store a transition.

        `log_prob` must be the log-probability of the executed action under the
        BEHAVIOUR policy mu, not under pi. For a planner override mu is a point
        mass, so the caller passes 0.0 (see the module docstring).
        """
        self.memory['states'].append(state)
        self.memory['actions'].append(action)
        self.memory['rewards'].append(reward)
        self.memory['values'].append(value)
        self.memory['log_probs'].append(log_prob)
        self.memory['dones'].append(done)
        self.memory['masks'].append(
            np.ones(self.action_dim, dtype=bool) if action_mask is None
            else np.asarray(action_mask, dtype=bool))
        self.memory['overridden'].append(bool(overridden))
    
    def store_step(self, micro: List[Tuple], reward: float, value: float,
                   done: bool) -> None:
        """Store one control interval as a macro-transition.

        Args:
            micro: the interval's decisions, each
                   (state, action, action_mask, overridden, behaviour_log_prob,
                    planner_prior)  -- the prior is the standardised planner score
                   vector already folded into the behaviour logits; it is
                   stored so `update` can reconstruct the same distribution.
            reward: the interval's reward
            value: V(s) at the interval's first micro-action
            done: whether the episode ended on this interval
        """
        g = len(self.memory['step_rewards'])
        for item in micro:
            st, act, mask, ov, lp = item[:5]
            prior = item[5] if len(item) > 5 else None
            self.memory['states'].append(st)
            self.memory['actions'].append(act)
            self.memory['log_probs'].append(lp)
            self.memory['priors'].append(
                np.zeros(self.action_dim, dtype=np.float32) if prior is None
                else np.asarray(prior, dtype=np.float32))
            self.memory['masks'].append(
                np.ones(self.action_dim, dtype=bool) if mask is None
                else np.asarray(mask, dtype=bool))
            self.memory['overridden'].append(bool(ov))
            self.memory['groups'].append(g)
            # kept parallel for any caller reading them; GAE uses the step_* lists
            self.memory['rewards'].append(0.0)
            self.memory['values'].append(value)
            self.memory['dones'].append(False)
        self.memory['step_rewards'].append(float(reward))
        self.memory['step_values'].append(float(value))
        self.memory['step_dones'].append(bool(done))

    def compute_gae(self, next_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """GAE over control intervals, broadcast to the micro-actions within each.

        When `store_step` was used the advantage is computed once per interval
        and shared by every decision taken inside it. Falling back to the
        flat per-transition path keeps `store_transition` callers working.
        """
        if self.memory['step_rewards']:
            rewards = np.asarray(self.memory['step_rewards'], dtype=float)
            values = np.asarray(self.memory['step_values'] + [next_value], dtype=float)
            dones = np.asarray(self.memory['step_dones'], dtype=float)

            adv = np.zeros_like(rewards)
            gae = 0.0
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
                gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
                adv[t] = gae
            ret = adv + values[:-1]

            groups = np.asarray(self.memory['groups'], dtype=int)
            return adv[groups], ret[groups]

        rewards = np.array(self.memory['rewards'])
        values = np.array(self.memory['values'] + [next_value])
        dones = np.array(self.memory['dones'])
        
        advantages = np.zeros_like(rewards)
        gae = 0.0
        
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
        
        returns = advantages + values[:-1]
        
        return advantages, returns
    
    def update(self, batch_size: int = 64, n_epochs: int = 10) -> float:
        """
        Update policy using collected experience.
        
        Args:
            batch_size: Batch size
            n_epochs: Number of epochs
        
        Returns:
            Average loss
        """
        advantages, returns = self.compute_gae()

        # Fold this batch's returns into the running statistics, then hand
        # the critic normalised targets. GAE above already used denormalised
        # values, so the advantages are in reward units.
        self._update_return_stats(returns)
        returns = (returns - self._ret_mean) / self._ret_std

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        total_loss = 0.0
        num_updates = 0
        diag_ratio, diag_clip, diag_ess = [], [], []
        
        for epoch in range(n_epochs):
            indices = np.random.permutation(len(self.memory['states']))
            
            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i + batch_size]
                
                states_batch = np.array([self.memory['states'][j] for j in batch_indices])
                actions_batch = np.array([self.memory['actions'][j] for j in batch_indices])
                old_log_probs = np.array([self.memory['log_probs'][j] for j in batch_indices])
                masks_batch = np.array([self.memory['masks'][j] for j in batch_indices])
                over_batch = np.array([self.memory['overridden'][j] for j in batch_indices])
                priors_batch = np.array([self.memory['priors'][j] for j in batch_indices])
                advantages_batch = advantages[batch_indices]
                returns_batch = returns[batch_indices]
                
                # Convert to tensors
                states_tensor = torch.from_numpy(states_batch).float().to(self.device)
                actions_tensor = torch.from_numpy(actions_batch).long().to(self.device)
                old_log_probs_tensor = torch.from_numpy(old_log_probs).float().to(self.device)
                masks_tensor = torch.from_numpy(masks_batch).bool().to(self.device)
                over_tensor = torch.from_numpy(over_batch).bool().to(self.device)
                priors_tensor = torch.from_numpy(priors_batch).float().to(self.device)
                advantages_tensor = torch.from_numpy(advantages_batch).float().to(self.device)
                returns_tensor = torch.from_numpy(returns_batch).float().to(self.device)
                
                # Actor update
                # Planner prior: the policy IS actor + planner prior. Adding the stored
                # prior back here makes pi_new the same family the behaviour
                # samples came from, so the ratio starts at exactly 1 and PPO's
                # trust region means what it normally means.
                logits = (self._masked_logits(self.actor(states_tensor), masks_tensor)
                          + priors_tensor)
                logits = self._masked_logits(logits, masks_tensor)
                action_dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = action_dist.log_prob(actions_tensor)
                
                # Ratio is pi_new / mu, where mu is the behaviour policy.
                # old_log_probs already holds log mu (0 for planner overrides).
                ratio = torch.exp(
                    torch.clamp(new_log_probs - old_log_probs_tensor, min=-20.0, max=20.0))
                # `naive` can produce ratios of 1e9 when the policy assigns a
                # planner action near-zero probability; with a negative advantage
                # PPO's min() then selects the UNCLIPPED branch and the gradient is
                # unbounded. Pilot 5 died with NaN actor weights exactly here.
                ratio = torch.clamp(ratio, max=1e4)
                surr1 = ratio * advantages_tensor
                surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * advantages_tensor
                per_sample = -torch.min(surr1, surr2)

                if self.override_mode == "mask" and bool(over_tensor.any()):
                    keep = (~over_tensor).float()
                    denom = keep.sum().clamp(min=1.0)
                    policy_loss = (per_sample * keep).sum() / denom
                else:
                    policy_loss = per_sample.mean()

                # Entropy bonus for exploration
                entropy = action_dist.entropy().mean()
                actor_loss = policy_loss - self.entropy_coef * entropy
                if not torch.isfinite(actor_loss):
                    self._nonfinite_updates = getattr(self, '_nonfinite_updates', 0) + 1
                    continue

                with torch.no_grad():
                    diag_ratio.append(float(ratio.mean()))
                    diag_clip.append(float(((ratio < 1 - self.clip_range) |
                                            (ratio > 1 + self.clip_range)).float().mean()))
                    w = ratio / ratio.sum().clamp(min=1e-8)
                    diag_ess.append(float(1.0 / (w.pow(2).sum().clamp(min=1e-12) *
                                                 max(len(batch_indices), 1))))
                
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                
                # Critic update against NORMALISED returns. The targets
                # were normalised once, before the epoch loop, using statistics
                # updated from this batch of returns.
                values = self.critic(states_tensor).squeeze()
                critic_loss = ((values - returns_tensor) ** 2).mean()
                
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
                
                total_loss += (actor_loss.item() + critic_loss.item())
                num_updates += 1
        
        # Step LR schedulers
        if self._actor_scheduler is not None:
            self._actor_scheduler.step()
        if self._critic_scheduler is not None:
            self._critic_scheduler.step()
        
        # Diagnostics: quantify the off-policy correction rather than assert it
        n_steps = max(len(self.memory['overridden']), 1)
        self.last_update_diagnostics = {
            'override_fraction': float(np.mean(self.memory['overridden'])) if n_steps else 0.0,
            'mean_importance_ratio': float(np.mean(diag_ratio)) if diag_ratio else float('nan'),
            'clip_fraction': float(np.mean(diag_clip)) if diag_clip else float('nan'),
            'relative_ess': float(np.mean(diag_ess)) if diag_ess else float('nan'),
            'override_mode': self.override_mode,
            'return_mean': float(self._ret_mean),
            'return_std': float(self._ret_std),
        }

        # Clear memory
        self.memory = {key: [] for key in self.memory}
        
        return total_loss / max(num_updates, 1)
    
    def checkpoint_if_best(self, cumulative_reward: float) -> None:
        """Save current weights if cumulative_reward is the best so far."""
        if cumulative_reward > self._best_reward:
            self._best_reward = cumulative_reward
            self._best_actor_state = {k: v.clone() for k, v in self.actor.state_dict().items()}
            self._best_critic_state = {k: v.clone() for k, v in self.critic.state_dict().items()}
    
    def restore_best(self) -> bool:
        """Restore the best-performing policy checkpoint. Returns True if restored."""
        if self._best_actor_state is not None:
            self.actor.load_state_dict(self._best_actor_state)
            self.critic.load_state_dict(self._best_critic_state)
            return True
        return False
    
    def get_value(self, state: np.ndarray) -> float:
        """Get value estimate for state."""
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            value = self.critic(state_tensor)
        
        return float(self._denorm_value(value.item()))

    def get_log_prob(self, state: np.ndarray, action: int,
                     action_mask: Optional[np.ndarray] = None) -> float:
        """log pi(action | state) under the current policy, respecting the mask."""
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        action_tensor = torch.tensor([action], dtype=torch.long, device=self.device)
        mask_tensor = (torch.from_numpy(np.asarray(action_mask)).bool()
                       .unsqueeze(0).to(self.device)) if action_mask is not None else None

        with torch.no_grad():
            logits = self._masked_logits(self.actor(state_tensor), mask_tensor)
            action_dist = torch.distributions.Categorical(logits=logits)
            log_prob = action_dist.log_prob(action_tensor)

        return log_prob.item()

    def behaviour_log_prob(self, state: np.ndarray, action: int,
                           overridden: bool,
                           action_mask: Optional[np.ndarray] = None) -> float:
        """log mu(action | state) for the composite behaviour policy.

        When the planner overrides, mu is a point mass on the chosen branch, so
        log mu = 0. Otherwise the action was sampled from pi and mu = pi.
        """
        if overridden:
            return 0.0
        return self.get_log_prob(state, action, action_mask)


class TD3Policy:
    """Twin Delayed DDPG for continuous control edge orchestration."""
    
    def __init__(self,
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 256,
                 learning_rate: float = 1e-3,
                 gamma: float = 0.99,
                 tau: float = 0.005,
                 device: Optional[str] = None):
        """
        Initialize TD3 policy.
        
        Args:
            state_dim: State dimension
            action_dim: Action dimension (CPU, memory allocation)
            hidden_dim: Hidden layer dimension
            learning_rate: Learning rate
            gamma: Discount factor
            tau: Soft update coefficient
            device: Device (cpu/cuda)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Actor networks
        self.actor = PolicyNetwork(state_dim, hidden_dim, action_dim).to(self.device)
        self.actor_target = PolicyNetwork(state_dim, hidden_dim, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # Critic networks (Q1 and Q2)
        self.critic1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)
        
        self.critic1_target = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        
        self.critic2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)
        
        self.critic2_target = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        ).to(self.device)
        self.critic2_target.load_state_dict(self.critic2.state_dict())
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic1_optimizer = torch.optim.Adam(self.critic1.parameters(), lr=learning_rate)
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=100000)
        self.update_counter = 0
    
    def select_action(self, state: np.ndarray, noise: float = 0.1) -> np.ndarray:
        """Select action with exploration noise."""
        state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).squeeze().cpu().numpy()
        
        # Add noise for exploration
        action = action + np.random.normal(0, noise, size=action.shape)
        action = np.clip(action, 0, 1)  # Clip to valid range
        
        return action
    
    def store_transition(self,
                        state: np.ndarray,
                        action: np.ndarray,
                        reward: float,
                        next_state: np.ndarray,
                        done: bool) -> None:
        """Store transition in replay buffer."""
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def update(self, batch_size: int = 256) -> float:
        """Update policy from replay buffer."""
        if len(self.replay_buffer) < batch_size:
            return 0.0
        
        # Sample batch
        indices = np.random.choice(len(self.replay_buffer), size=batch_size, replace=False)
        batch = [self.replay_buffer[i] for i in indices]
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.from_numpy(np.array(states)).float().to(self.device)
        actions = torch.from_numpy(np.array(actions)).float().to(self.device)
        rewards = torch.from_numpy(np.array(rewards)).float().unsqueeze(1).to(self.device)
        next_states = torch.from_numpy(np.array(next_states)).float().to(self.device)
        dones = torch.from_numpy(np.array(dones, dtype=np.float32)).unsqueeze(1).to(self.device)
        
        # Critic update
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q1 = self.critic1_target(torch.cat([next_states, next_actions], dim=1))
            target_q2 = self.critic2_target(torch.cat([next_states, next_actions], dim=1))
            target_q = torch.min(target_q1, target_q2)
            target_q = rewards + (1 - dones) * self.gamma * target_q
        
        q1 = self.critic1(torch.cat([states, actions], dim=1))
        q2 = self.critic2(torch.cat([states, actions], dim=1))
        
        critic1_loss = ((q1 - target_q) ** 2).mean()
        critic2_loss = ((q2 - target_q) ** 2).mean()
        
        self.critic1_optimizer.zero_grad()
        critic1_loss.backward()
        self.critic1_optimizer.step()
        
        self.critic2_optimizer.zero_grad()
        critic2_loss.backward()
        self.critic2_optimizer.step()
        
        # Actor update (delayed)
        if self.update_counter % 2 == 0:
            actor_actions = self.actor(states)
            actor_loss = -self.critic1(torch.cat([states, actor_actions], dim=1)).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()
        
        # Soft update targets
        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic1, self.critic1_target)
        self._soft_update(self.critic2, self.critic2_target)
        
        self.update_counter += 1
        
        return (critic1_loss.item() + critic2_loss.item()) / 2
    
    def _soft_update(self, source: nn.Module, target: nn.Module) -> None:
        """Soft update target network."""
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1.0 - self.tau) * target_param.data
            )
