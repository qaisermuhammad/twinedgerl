"""
Cluster simulator environment for edge orchestration (corrected benchmark).

This simulator corrects several defects of the original TwinEdgeRL simulator.
`legacy_mode=True` restores the original behaviour exactly, so the effect of
each correction can be isolated.

  Task lifecycle  Departure times are set at placement from the trace
      duration and resources are released on completion. (Originally
      `Container.departure_time` was declared but never assigned, so nothing
      ever completed and the cluster only accumulated work.)

  SLA accounting  A deadline miss is counted exactly once per task, and queued
      tasks are counted equally with running ones. (Originally violations were
      counted once per overdue *placed* task *per step*, which made the metric
      a duration measure rather than a miss count, and a task left in the queue
      past its deadline was never counted - so declining to place work
      maximised the score.)

  Offered load  The arrival rate is derivable from a target offered load rho
      via `arrival_rate_for_load`, so experiments can be run in the band where
      schedulers actually bind.

  Reward and deadline accounting  Every term of the reward is charged where
      it occurs:
      (a) Migration term. Micro-actions run through apply_action(), which
          migrates without advancing the clock. The migration baseline is taken
          where the previous interval ended (`_mig_base`), so mig_k counts every
          migration executed during the interval.
      (b) Rejections. A task rejected by admission control before its deadline
          contributes to v_k in the step it happens, as well as to
          `sla_violations`.
      (c) Late completions. A task whose deadline falls between two clock ticks
          and that completes at the later tick is counted as a miss at
          completion.

      Every arrived task therefore ends an episode in exactly one of:
      completed on time, failed its deadline (late, unfinished past deadline,
      or rejected; counted once in v_k and once in sla_violations), or still
      unresolved (queued or running, deadline not yet reached).
      get_metrics() reports that partition and the per-episode sum of each
      reward term, so the reward decomposition is logged, not inferred.

  Utilisation  Reported for CPU *and* memory, with the binding resource named.
      (A CPU-only figure reports 5-9% for a cluster that is in fact ~82%
      memory-full.)

  Trace replay order  Replay defaults to contiguous windows
      (`replay_mode="window"`), with each seed drawing a different start
      offset. A random permutation of the trace destroys its temporal structure
      (measured lag-1 autocorrelation 0.886 for CPU and 0.825 for memory;
      rolling-mean variability 8.6x higher in trace order than shuffled), and
      on an i.i.d. sequence no forecaster can improve on the unconditional mean.

  Workload stratification  Two knobs, for two different purposes.

      `trace_split` restricts episode windows to a contiguous fraction of the
      trace. NOTE: on Alibaba v2018 this does NOT produce different workload
      regimes. Two-sample KS between early and late regions gives 0.004-0.014 on
      cpu, memory and duration - significant only because n = 245,774, and
      negligible in effect. The trace is stationary along its length; what IS
      non-stationary is LOCAL burstiness (lag-1 autocorrelation 0.886). A
      train-early / evaluate-late holdout therefore compares two samples of the
      same distribution; the knob is retained for reproducibility only.

      `window_band` is the knob that does something. Candidate episode windows
      are scored by burstiness (rolling standard deviation of memory demand) and
      drawn from a given percentile band. Burstiness varies 3.3x between the 10th
      and 90th percentile windows, so this stratifies on the property the twin is
      supposed to exploit: a forecaster should help MORE on bursty windows than
      on quiescent ones, which makes the mechanism testable.

  Reward  alpha*1[v_k=0] - beta*v_k - gamma_r*mig_k + delta*u_k, replacing
      seven undocumented shaping terms in the original code (queue-pressure
      penalty, +-5 place, +2 *reward* for migration, +-3 heuristic place, noop
      penalty, and beta=2 rather than 5).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field


# ── Reward weights ──────────────────────────────────────────────────────────
DEFAULT_REWARD_WEIGHTS = {
    "alpha": 10.0,    # bonus for a step with no deadline miss
    "beta": 5.0,      # penalty per new deadline miss
    "gamma_r": 2.0,   # penalty per live migration
    "delta": 1.0,     # bonus proportional to mean utilisation
}

# ── Derived SLO. Alibaba v2018 carries no native deadlines; this rule is our
#    own construction. ──
DEFAULT_SLO = {
    "slack_factor": 1.25,  # deadline = arrival + slack_factor * duration, so a task
                           # may spend at most 0.25*duration waiting to be placed
    "min_slack": 5.0,      # ... but never tighter than this many steps
    "max_queue_wait": 50,  # queued longer than this -> rejected (admission control)
}


@dataclass
class Container:
    """A container/task in the cluster."""
    id: int
    cpu_request: float
    memory_request: float
    duration: float = 0.0
    cpu_allocated: float = 0.0
    memory_allocated: float = 0.0
    node_id: int = -1
    arrival_time: float = 0.0
    deadline: float = float("inf")
    priority: int = 0
    departure_time: Optional[float] = None
    placed_time: Optional[float] = None
    sla_missed: bool = False      # counted exactly once
    completed: bool = False
    rejected: bool = False

    @property
    def is_pending(self) -> bool:
        return self.placed_time is None and not self.rejected


@dataclass
class EdgeNode:
    """An edge server."""
    id: int
    cpu_capacity: float
    memory_capacity: float
    cpu_available: float = None
    memory_available: float = None

    def __post_init__(self):
        if self.cpu_available is None:
            self.cpu_available = self.cpu_capacity
        if self.memory_available is None:
            self.memory_available = self.memory_capacity

    def get_utilization(self) -> float:
        """CPU utilisation. Kept for backward compatibility; prefer get_utilizations()."""
        used = self.cpu_capacity - self.cpu_available
        return used / self.cpu_capacity if self.cpu_capacity > 0 else 0.0

    def get_utilizations(self) -> Tuple[float, float]:
        """(cpu_utilisation, memory_utilisation), each allocated/capacity in [0,1]."""
        cpu = ((self.cpu_capacity - self.cpu_available) / self.cpu_capacity
               if self.cpu_capacity > 0 else 0.0)
        mem = ((self.memory_capacity - self.memory_available) / self.memory_capacity
               if self.memory_capacity > 0 else 0.0)
        return cpu, mem

    def allocate_resources(self, cpu: float, memory: float) -> bool:
        if cpu <= self.cpu_available and memory <= self.memory_available:
            self.cpu_available -= cpu
            self.memory_available -= memory
            return True
        return False

    def deallocate_resources(self, cpu: float, memory: float) -> None:
        self.cpu_available = min(self.cpu_capacity, self.cpu_available + cpu)
        self.memory_available = min(self.memory_capacity, self.memory_available + memory)


# ── Offered load ────────────────────────────────────────────────────────────
def offered_load_constants(trace_workload: np.ndarray,
                           episode_length: int) -> Dict[str, float]:
    """Per-task expected work, used to convert between arrival rate and load.

    A task occupies its requested resources for `duration` steps, so expected
    work per task is E[request] * E[min(duration, episode_length)]. Durations
    are clipped at the episode length because a task longer than the episode
    cannot complete within it (0.98% of the Alibaba trace).
    """
    cpu = float(np.mean(trace_workload[:, 0]))
    mem = float(np.mean(trace_workload[:, 1]))
    dur = float(np.mean(np.minimum(trace_workload[:, 2], episode_length)))
    return {"e_cpu": cpu, "e_mem": mem, "e_duration": dur,
            "cpu_work": cpu * dur, "mem_work": mem * dur}


def arrival_rate_for_load(target_load: float,
                          trace_workload: np.ndarray,
                          nodes_cpu_capacity: float,
                          nodes_memory_capacity: float,
                          episode_length: int) -> Tuple[float, str]:
    """Arrival rate (tasks/step) that produces `target_load` on the binding resource.

    Returns (lambda, binding_resource). Offered load on resource R is
        rho_R = lambda * E[request_R] * E[duration] / C_R
    so the binding resource is the one with the larger per-task work share, and
        lambda = target_load / max_R (E[request_R] * E[duration] / C_R).
    """
    k = offered_load_constants(trace_workload, episode_length)
    share_cpu = k["cpu_work"] / max(nodes_cpu_capacity, 1e-9)
    share_mem = k["mem_work"] / max(nodes_memory_capacity, 1e-9)
    binding = "memory" if share_mem >= share_cpu else "cpu"
    lam = target_load / max(share_cpu, share_mem)
    return float(lam), binding


class EdgeClusterEnvironment(gym.Env):
    """Gymnasium environment for edge cluster orchestration."""

    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 num_nodes: int = 50,
                 num_container_types: int = 10,
                 episode_length: int = 1000,
                 arrival_rate: Optional[float] = 0.5,
                 auto_place_strategy: str = "none",
                 config: Optional[Dict] = None,
                 trace_workload: Optional[np.ndarray] = None,
                 machine_topology: Optional[np.ndarray] = None,
                 target_load: Optional[float] = None,
                 reward_weights: Optional[Dict[str, float]] = None,
                 slo: Optional[Dict[str, float]] = None,
                 replay_mode: str = "window",
                 trace_split: Optional[Tuple[float, float]] = None,
                 window_band: Optional[Tuple[float, float]] = None,
                 legacy_mode: bool = False):
        """
        Args:
            arrival_rate: tasks per timestep. Ignored when `target_load` is set.
            target_load: desired offered load rho in (0,1] on the binding
                resource; the arrival rate is derived from it.
            reward_weights: (alpha, beta, gamma_r, delta) of the reward.
            slo: derived-deadline parameters; see DEFAULT_SLO.
            replay_mode: "window" replays a contiguous slice of the trace, so
                workload autocorrelation and bursts survive into the episode;
                "shuffle" reproduces the original i.i.d. permutation.
            trace_split: (start_frac, end_frac) restricting episode windows to
                that contiguous fraction of the trace. See the stratification note above -
                this does not create different regimes on Alibaba v2018.
            window_band: (lo_pct, hi_pct) percentile band of window BURSTINESS to
                draw episodes from, e.g. (0.0, 0.25) for quiescent windows and
                (0.75, 1.0) for bursty ones.
            legacy_mode: reproduce the original simulator exactly
                (no departures, per-step SLA counting, ad-hoc shaping reward).
        """
        self.num_nodes = num_nodes
        self.num_container_types = num_container_types
        self.episode_length = episode_length
        self.auto_place_strategy = auto_place_strategy
        self.config = config or {}
        self.legacy_mode = legacy_mode
        self.replay_mode = "shuffle" if legacy_mode else replay_mode
        self.trace_split = None if legacy_mode else trace_split
        self.window_band = None if legacy_mode else window_band
        self._burst_starts: Optional[np.ndarray] = None
        self.reward_weights = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}
        self.slo = {**DEFAULT_SLO, **(slo or {})}

        # Nodes: real machine topology when available.
        # NOTE: Alibaba v2018 machine_meta is homogeneous (all 96 cores /
        # 65,536 MB), so sampling num_nodes of them yields identical machines.
        # Heterogeneity must come from the config path, not the trace.
        if machine_topology is not None and len(machine_topology) > 0:
            idx = np.random.choice(len(machine_topology), size=num_nodes,
                                   replace=len(machine_topology) < num_nodes)
            self.nodes = [
                EdgeNode(id=i,
                         cpu_capacity=float(machine_topology[idx[i], 0]),
                         memory_capacity=float(machine_topology[idx[i], 1]))
                for i in range(num_nodes)
            ]
        else:
            het = float(self.config.get('node_capacity_heterogeneity', 0.25))
            het = max(0.0, min(het, 0.6))
            base_cpu = float(self.config.get('node_cpu_capacity', 32))
            base_mem = float(self.config.get('node_memory_capacity', 65536))
            self.nodes = [
                EdgeNode(id=i,
                         cpu_capacity=base_cpu * np.random.uniform(1 - het, 1 + het),
                         memory_capacity=base_mem * np.random.uniform(1 - het, 1 + het))
                for i in range(num_nodes)
            ]

        self.total_cpu_capacity = sum(n.cpu_capacity for n in self.nodes)
        self.total_memory_capacity = sum(n.memory_capacity for n in self.nodes)

        self.trace_workload = trace_workload
        self._trace_buffer: Optional[np.ndarray] = None
        self._trace_idx: int = 0

        # Arrival rate: derived from target load when requested.
        self.target_load = target_load
        self.binding_resource = "memory"
        if target_load is not None and trace_workload is not None:
            self.arrival_rate, self.binding_resource = arrival_rate_for_load(
                target_load, trace_workload, self.total_cpu_capacity,
                self.total_memory_capacity, episode_length)
        else:
            self.arrival_rate = arrival_rate if arrival_rate is not None else 0.5

        self.container_queue: List[Container] = []
        self.active_containers: Dict[int, List[Container]] = {}
        self.terminated_containers: List[Container] = []
        self.rejected_containers: List[Container] = []
        self.next_container_id = 0

        self._reset_counters()
        self.current_timestep = 0

        self.action_space = spaces.MultiDiscrete([
            num_container_types * 100,
            num_nodes,
            4,
        ])
        obs_size = num_nodes * 3 + 10 + 1
        self.observation_space = spaces.Box(low=0.0, high=1.0,
                                            shape=(obs_size,), dtype=np.float32)

    # ── bookkeeping ────────────────────────────────────────────────────────
    def _reset_counters(self) -> None:
        self.total_reward = 0.0
        self.migrations_performed = 0
        self.sla_violations = 0        # deadline misses over ALL tasks
        self.sla_violations_admitted = 0   # ... restricted to tasks that were placed
        self.step_violations = 0       # v_k for the current step
        self.tasks_arrived = 0
        self.tasks_admitted = 0        # ever placed
        self.tasks_rejected = 0
        self.tasks_completed = 0
        self.tasks_completed_on_time = 0
        self.total_latency = 0.0
        self.total_power = 0.0
        self._util_cpu_hist: List[float] = []
        self._util_mem_hist: List[float] = []
        # migrations already charged as of the end of the last interval
        self._mig_base = 0
        # deadline failures registered outside _count_new_sla_misses
        # during the current interval, folded into v_k by step()
        self._v_extra = 0
        # per-episode sums of the four reward terms, as charged
        self.ep_sla_bonus_steps = 0      # intervals with v_k == 0
        self.ep_v_sum = 0                # sum of v_k
        self.ep_mig_sum = 0              # sum of mig_k
        self.ep_util_sum = 0.0           # sum of the utilisation term's u_k

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_timestep = 0
        self.container_queue = []
        self.active_containers = {i: [] for i in range(self.num_nodes)}
        self.terminated_containers = []
        self.rejected_containers = []
        self._reset_counters()

        for node in self.nodes:
            node.cpu_available = node.cpu_capacity
            node.memory_available = node.memory_capacity

        if self.trace_workload is not None:
            rng = np.random.RandomState(seed)
            n = len(self.trace_workload)
            if self.replay_mode == "window":
                # Contiguous slice, so the trace's autocorrelation and its
                # burst/quiescent alternation survive into the episode. Each seed
                # draws a different offset, giving genuinely distinct workloads.
                need = int(self.arrival_rate * self.episode_length * 1.5) + 16
                need = min(max(need, 1024), n)
                # Confine the window to the requested region of the trace
                lo, hi = 0, n
                if self.trace_split is not None:
                    a, b = self.trace_split
                    lo = int(max(0.0, min(1.0, a)) * n)
                    hi = int(max(0.0, min(1.0, b)) * n)
                    if hi - lo < need:          # region too small for a full window
                        need = max(hi - lo, 16)
                if self.window_band is not None:
                    start = int(self._draw_banded_start(rng, lo, hi, need))
                else:
                    start = int(rng.randint(lo, max(hi - need, lo + 1)))
                self._trace_buffer = self.trace_workload[start:start + need]
            else:
                self._trace_buffer = self.trace_workload[rng.permutation(n)]
            self._trace_idx = 0

        return self._get_observation(), {}

    def _window_burstiness(self, need: int, lo: int, hi: int) -> np.ndarray:
        """Rolling-sd of memory demand for each candidate window start."""
        if self._burst_starts is not None:
            return self._burst_starts
        mem = self.trace_workload[:, 1].astype(float)
        k = min(1000, max(len(mem) // 50, 10))
        roll = np.convolve(mem, np.ones(k) / k, mode="valid")
        stride = max(need // 8, 1)
        starts = np.arange(lo, max(hi - need, lo + 1), stride)
        scores = np.array([roll[s:s + need].std() if s + need <= len(roll) else 0.0
                           for s in starts])
        self._burst_starts = np.stack([starts, scores])
        return self._burst_starts

    def _draw_banded_start(self, rng, lo: int, hi: int, need: int) -> int:
        """Pick a window start whose burstiness falls inside `window_band`."""
        table = self._window_burstiness(need, lo, hi)
        starts, scores = table[0], table[1]
        if len(starts) == 0:
            return int(rng.randint(lo, max(hi - need, lo + 1)))
        blo, bhi = self.window_band
        lo_v, hi_v = np.quantile(scores, [max(0.0, blo), min(1.0, bhi)])
        eligible = starts[(scores >= lo_v) & (scores <= hi_v)]
        if len(eligible) == 0:
            eligible = starts
        return int(eligible[rng.randint(0, len(eligible))])

    # ── utilisation ────────────────────────────────────────────────────────
    def get_utilizations(self) -> Tuple[float, float]:
        """Cluster mean (cpu, memory) utilisation.

        Numerator: resources allocated to running containers.
        Denominator: total configured capacity across all M nodes.
        Averaged over nodes at the current step; episode figures average these
        per-step values over the episode.
        """
        if not self.nodes:
            return 0.0, 0.0
        cpu_used = sum(n.cpu_capacity - n.cpu_available for n in self.nodes)
        mem_used = sum(n.memory_capacity - n.memory_available for n in self.nodes)
        return (cpu_used / self.total_cpu_capacity if self.total_cpu_capacity else 0.0,
                mem_used / self.total_memory_capacity if self.total_memory_capacity else 0.0)

    def binding_utilization(self) -> float:
        cpu, mem = self.get_utilizations()
        return mem if self.binding_resource == "memory" else cpu

    def _get_observation(self) -> np.ndarray:
        obs = []
        for node in self.nodes:
            cpu_util, mem_util = node.get_utilizations()
            power_est = 50 + 150 * cpu_util
            obs.extend([cpu_util, mem_util, power_est / 200])

        obs.append(min(len(self.container_queue) / 100, 1.0))
        num_active = sum(len(c) for c in self.active_containers.values())
        obs.append(min(num_active / 1000, 1.0))
        obs.append(max(1.0 - (self.current_timestep / self.episode_length), 0.0))

        target = self.observation_space.shape[0]
        while len(obs) < target:
            obs.append(0.0)
        return np.array(obs[:target], dtype=np.float32)

    # ── arrivals ───────────────────────────────────────────────────────────
    def _generate_arrivals(self) -> None:
        num_arrivals = np.random.poisson(self.arrival_rate)
        for _ in range(num_arrivals):
            if self._trace_buffer is not None:
                row = self._trace_buffer[self._trace_idx % len(self._trace_buffer)]
                self._trace_idx += 1
                cpu_req, memory_req, duration = float(row[0]), float(row[1]), float(row[2])
            else:
                cpu_req = np.random.uniform(0.1, 4.0)
                memory_req = np.random.uniform(256, 4096)
                duration = np.random.exponential(300)

            duration = max(1.0, min(duration, float(self.episode_length)))

            if self.legacy_mode:
                deadline = self.current_timestep + max(10.0, duration)
            else:
                # Derived SLO (the trace has no native deadlines).
                deadline = self.current_timestep + max(
                    self.slo["min_slack"], self.slo["slack_factor"] * duration)

            c = Container(id=self.next_container_id,
                          cpu_request=cpu_req, memory_request=memory_req,
                          duration=duration,
                          priority=np.random.randint(0, 10),
                          arrival_time=self.current_timestep,
                          deadline=deadline)
            self.container_queue.append(c)
            self.next_container_id += 1
            self.tasks_arrived += 1

    # ── placement / completion ─────────────────────────────────────────────
    def _place_container(self, container: Container, node_id: int) -> bool:
        if not (0 <= node_id < self.num_nodes):
            return False
        node = self.nodes[node_id]
        if node.allocate_resources(container.cpu_request, container.memory_request):
            container.node_id = node_id
            container.cpu_allocated = container.cpu_request
            container.memory_allocated = container.memory_request
            container.placed_time = self.current_timestep
            self.tasks_admitted += 1
            if not self.legacy_mode:
                # A placed task actually finishes.
                container.departure_time = self.current_timestep + container.duration
            self.active_containers.setdefault(node_id, []).append(container)
            return True
        return False

    def _handle_completed_containers(self) -> None:
        completed = []
        for node_id, containers in self.active_containers.items():
            remaining = []
            for c in containers:
                if c.departure_time is None or self.current_timestep < c.departure_time:
                    remaining.append(c)
                else:
                    c.completed = True
                    completed.append(c)
                    self.nodes[node_id].deallocate_resources(c.cpu_allocated, c.memory_allocated)
                    self.tasks_completed += 1
                    if self.current_timestep <= c.deadline:
                        self.tasks_completed_on_time += 1
                    elif not self.legacy_mode and not c.sla_missed:
                        # late, and its deadline passed between ticks
                        c.sla_missed = True
                        self.sla_violations += 1
                        self.sla_violations_admitted += 1
                        self._v_extra += 1
            self.active_containers[node_id] = remaining
        self.terminated_containers.extend(completed)

    def _expire_queue(self) -> None:
        """Admission control: a task waiting too long is rejected, not held forever."""
        if self.legacy_mode:
            return
        limit = self.slo["max_queue_wait"]
        keep = []
        for c in self.container_queue:
            if self.current_timestep - c.arrival_time > limit:
                c.rejected = True
                self.tasks_rejected += 1
                self.rejected_containers.append(c)
                if not c.sla_missed:
                    c.sla_missed = True       # a rejected task has failed its SLO
                    self.sla_violations += 1
                    self._v_extra += 1        # and the reward sees it
            else:
                keep.append(c)
        self.container_queue = keep

    # ── SLA accounting ─────────────────────────────────────────────────────
    def _count_new_sla_misses(self) -> int:
        """Count each task's deadline miss exactly once, queued and running alike.

        The previous implementation incremented once per overdue *placed* task
        per step, turning the metric into a duration measure, and never counted
        a task that sat in the queue past its deadline - which made refusing to
        place work the score-maximising strategy.

        Misses are tallied twice: `sla_violations` over all arrivals (including
        tasks rejected by admission control, which have failed their SLO by
        definition) and `sla_violations_admitted` over placed tasks only, so
        that `deadline_miss_rate_per_admitted` is bounded by 1. Rejections are
        counted at rejection time in `_expire_queue`, not rescanned here.
        """
        v = 0
        for containers in self.active_containers.values():
            for c in containers:
                if not c.sla_missed and self.current_timestep > c.deadline:
                    c.sla_missed = True
                    v += 1
                    self.sla_violations_admitted += 1
        for c in self.container_queue:
            if not c.sla_missed and self.current_timestep > c.deadline:
                c.sla_missed = True
                v += 1
        self.sla_violations += v
        return v

    def _legacy_count_sla(self) -> int:
        v = 0
        for containers in self.active_containers.values():
            for c in containers:
                if self.current_timestep > c.deadline:
                    v += 1
        self.sla_violations += v
        return v

    def apply_action(self, action: np.ndarray) -> float:
        """Execute one scheduling action WITHOUT advancing the clock.

        Heuristic baselines drain the whole pending queue every timestep via
        `_place_pending_containers`, while an RL policy that emits one action
        per `step()` can place at most one task per timestep. At a low arrival
        rate (lambda = 0.5) that gap is invisible; at realistic offered loads
        (lambda ~ 8 tasks/step at rho = 0.90, M = 50) it is a structural
        handicap of ~7 tasks/step that has nothing to do with policy quality.
        Callers may therefore apply an action budget within a timestep before
        advancing, so both families get the same opportunity to act. Placement
        carries no reward term of its own, so the step's reward is unaffected
        by how it is split.
        """
        return self._process_action(np.asarray(action))

    @staticmethod
    def default_action_budget(arrival_rate: float) -> int:
        """A budget generous enough that it is not the binding constraint."""
        return int(max(4, np.ceil(3.0 * float(arrival_rate))))

    # ── step ───────────────────────────────────────────────────────────────
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        self.current_timestep += 1
        self._v_extra = 0
        self._generate_arrivals()
        self._handle_completed_containers()

        reward = self._process_action(action)

        if self.auto_place_strategy != "none":
            self._place_pending_containers(strategy=self.auto_place_strategy)

        self._expire_queue()

        if self.legacy_mode:
            v_k = self._legacy_count_sla()
            reward += -2.0 * v_k
        else:
            v_k = self._count_new_sla_misses() + self._v_extra
            # every migration since the previous interval ended,
            # including those the micro-actions executed via apply_action()
            mig_k = self.migrations_performed - self._mig_base
            reward += self._sla_reward_terms(v_k, mig_k)
            self.ep_sla_bonus_steps += int(v_k == 0)
            self.ep_v_sum += int(v_k)
            self.ep_mig_sum += int(mig_k)
            self.ep_util_sum += float(self.binding_utilization())
        self._mig_base = self.migrations_performed
        self.step_violations = v_k

        cpu_u, mem_u = self.get_utilizations()
        self._util_cpu_hist.append(cpu_u)
        self._util_mem_hist.append(mem_u)

        self.total_reward += reward
        done = self.current_timestep >= self.episode_length

        info = {
            'timestep': self.current_timestep,
            'num_active': sum(len(c) for c in self.active_containers.values()),
            'num_pending': len(self.container_queue),
            'migrations': self.migrations_performed,
            'sla_violations': self.sla_violations,
            'step_violations': v_k,
            'cpu_utilization': cpu_u,
            'memory_utilization': mem_u,
        }
        return self._get_observation(), reward, done, False, info

    def _sla_reward_terms(self, v_k: int, mig_k: int) -> float:
        """Reward: alpha*1[v_k=0] - beta*v_k - gamma_r*mig_k + delta*u_k."""
        w = self.reward_weights
        u_k = self.binding_utilization()
        return (w["alpha"] * (1.0 if v_k == 0 else 0.0)
                - w["beta"] * v_k
                - w["gamma_r"] * mig_k
                + w["delta"] * u_k)

    def _process_action(self, action: np.ndarray) -> float:
        """Execute the action. Reward for SLA/migration/utilisation is added in step()."""
        container_idx, node_id, action_type = action
        reward = 0.0

        if self.legacy_mode:
            reward -= 0.1 * len(self.container_queue)
            reward += 0.5 * np.mean([n.get_utilization() for n in self.nodes])

        if action_type == 0 and len(self.container_queue) > 0:          # place
            idx = int(container_idx) % len(self.container_queue)
            container = self.container_queue[idx]
            if self._place_container(container, int(node_id)):
                del self.container_queue[idx]
                if self.legacy_mode:
                    reward += 5.0
            elif self.legacy_mode:
                reward -= 1.0

        elif action_type == 1:                                          # migrate
            source_node, source_containers, max_util = None, [], -1.0
            for nid in range(len(self.nodes)):
                containers = self.active_containers.get(nid) or []
                if not containers:
                    continue
                util = self.nodes[nid].get_utilization()
                if util > max_util:
                    max_util, source_node, source_containers = util, nid, containers

            tgt = int(node_id)
            if (source_node is not None and source_containers
                    and 0 <= tgt < self.num_nodes and tgt != source_node):
                container = source_containers[0]
                if self.nodes[tgt].allocate_resources(container.cpu_allocated,
                                                      container.memory_allocated):
                    self.nodes[source_node].deallocate_resources(
                        container.cpu_allocated, container.memory_allocated)
                    source_containers.remove(container)
                    container.node_id = tgt
                    self.active_containers[tgt].append(container)
                    self.migrations_performed += 1
                    if self.legacy_mode:
                        reward += 2.0
                elif self.legacy_mode:
                    reward -= 1.0
            elif self.legacy_mode:
                reward -= 0.5

        elif action_type == 2 and len(self.container_queue) > 0:        # heuristic place
            target_id = self.container_queue[0].id
            temp = [self.container_queue[0]]
            placed = self._place_pending_containers(strategy="best_fit", limit=1,
                                                    source_queue=temp)
            if placed > 0:
                for i, c in enumerate(self.container_queue):
                    if c.id == target_id:
                        self.container_queue.pop(i)
                        break
                if self.legacy_mode:
                    reward += 3.0
            elif self.legacy_mode:
                reward -= 0.1

        if self.legacy_mode and action_type == 3 and len(self.container_queue) > 0:
            reward -= 0.5

        return reward

    # ── heuristic placement ────────────────────────────────────────────────
    def _place_pending_containers(self, strategy: str = "best_fit",
                                  limit: Optional[int] = None,
                                  source_queue: Optional[List[Container]] = None) -> int:
        queue_ref = source_queue if source_queue is not None else self.container_queue
        if not queue_ref:
            return 0

        working = list(queue_ref)
        if strategy == "first_fit_decreasing":
            working = sorted(working, key=lambda c: c.cpu_request, reverse=True)

        remaining, placed_count = [], 0
        for container in working:
            if limit is not None and placed_count >= limit:
                remaining.append(container)
                continue

            placed = False
            if strategy == "random":
                for nid in np.random.permutation(self.num_nodes):
                    if self._place_container(container, int(nid)):
                        placed = True
                        break
            elif strategy in {"first_fit", "first_fit_decreasing"}:
                for node in self.nodes:
                    if self._place_container(container, node.id):
                        placed = True
                        break
            elif strategy == "round_robin":
                start = getattr(self, "_rr_cursor", 0)
                for k in range(self.num_nodes):
                    nid = (start + k) % self.num_nodes
                    if self._place_container(container, nid):
                        placed = True
                        self._rr_cursor = (nid + 1) % self.num_nodes
                        break
            elif strategy == "worst_fit":
                for node in sorted(self.nodes,
                                   key=lambda n: (n.cpu_available + n.memory_available / 1024),
                                   reverse=True):
                    if self._place_container(container, node.id):
                        placed = True
                        break
            elif strategy == "greedy_latency":
                for node in sorted(self.nodes, key=lambda n: n.get_utilization()):
                    if self._place_container(container, node.id):
                        placed = True
                        break
            else:  # best_fit
                for node in sorted(self.nodes,
                                   key=lambda n: (n.cpu_available + n.memory_available / 1024)):
                    if self._place_container(container, node.id):
                        placed = True
                        break

            if placed:
                placed_count += 1
            else:
                remaining.append(container)

        if source_queue is not None:
            source_queue[:] = remaining
        else:
            self.container_queue = remaining
        return placed_count

    # ── metrics ────────────────────────────────────────────────────────────
    def get_metrics(self) -> Dict[str, float]:
        cpu_u = float(np.mean(self._util_cpu_hist)) if self._util_cpu_hist else 0.0
        mem_u = float(np.mean(self._util_mem_hist)) if self._util_mem_hist else 0.0
        arrived = max(self.tasks_arrived, 1)
        admitted = max(self.tasks_admitted, 1)

        return {
            # utilisation, both resources
            'avg_utilization': mem_u if self.binding_resource == "memory" else cpu_u,
            'cpu_utilization': cpu_u,
            'memory_utilization': mem_u,
            'binding_resource': self.binding_resource,
            'offered_load': float(self.target_load) if self.target_load is not None else float('nan'),
            'arrival_rate': float(self.arrival_rate),

            # SLA as counts and as rates
            'sla_violations': self.sla_violations,
            'sla_violations_admitted': self.sla_violations_admitted,
            'deadline_miss_rate_per_admitted': self.sla_violations_admitted / admitted,
            'deadline_miss_rate_per_arrived': self.sla_violations / arrived,

            # throughput accounting
            'tasks_arrived': self.tasks_arrived,
            'tasks_admitted': self.tasks_admitted,
            'tasks_rejected': self.tasks_rejected,
            'rejection_rate': self.tasks_rejected / arrived,
            'tasks_completed': self.tasks_completed,
            'tasks_completed_on_time': self.tasks_completed_on_time,
            'goodput': self.tasks_completed_on_time / arrived,

            'queue_size': len(self.container_queue),
            'active_containers': sum(len(c) for c in self.active_containers.values()),
            'migrations': self.migrations_performed,
            'total_reward': self.total_reward,

            # end-of-episode partition of arrivals
            **self._episode_partition(),

            # reward term by term, as charged during the episode
            'ep_sla_bonus_steps': self.ep_sla_bonus_steps,
            'ep_v_sum': self.ep_v_sum,
            'ep_mig_sum': self.ep_mig_sum,
            'ep_util_sum': self.ep_util_sum,
        }

    def _episode_partition(self) -> Dict[str, float]:
        """Where every arrived task stands at the end of the episode.

        on time + failed + unresolved == arrived, exactly. `failed` is split
        into its three ways of failing; it equals sla_violations under the
        corrected accounting, and `partition_ok` records whether it does.
        """
        unfinished = list(self.container_queue)
        for cs in self.active_containers.values():
            unfinished.extend(cs)
        missed_unfinished = sum(1 for c in unfinished if c.sla_missed)
        unresolved = len(unfinished) - missed_unfinished
        on_time = self.tasks_completed_on_time
        late = self.tasks_completed - on_time
        rejected = self.tasks_rejected
        failed = late + missed_unfinished + rejected
        arrived = self.tasks_arrived
        ok = (on_time + failed + unresolved == arrived
              and (self.legacy_mode or failed == self.sla_violations))
        denom = max(arrived, 1)
        return {
            'tasks_completed_late': late,
            'tasks_missed_unfinished': missed_unfinished,
            'tasks_failed': failed,
            'tasks_unresolved': unresolved,
            'failed_rate': failed / denom,
            'unresolved_rate': unresolved / denom,
            'partition_ok': bool(ok),
        }
