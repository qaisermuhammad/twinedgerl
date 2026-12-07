"""
Factored scheduling action space for TwinEdgeRL.

In the original prototype the PPO policy was constructed with
`action_dim = env.action_space.nvec[2]`, i.e. **4** - it chose only an action
*type*, and the machine index was supplied by a hand-coded best-fit heuristic.
The learned policy never selected a machine, and the planner decided *when* to
act rather than *where*.

This module implements the full factored action space:

    a in [0, M)        place the head-of-queue task on machine a
    a in [M, 2M)       migrate from the most-loaded machine to machine (a - M)
    a == 2M            scale: consolidating best-fit placement
    a == 2M + 1        no-op
    |A| = 2M + 2       (102 for M = 50)

It also replaces hand-set branch masks - constants with physical meanings
(1.1, 0.9, 0.95, 0.85) applied to a *learned* embedding - with an analytic
effect model. The immediate effect of a
scheduling action on cluster occupancy is exactly computable from the task's
resource request and the target machine's free capacity; there is nothing to
hand-tune. The digital twin is then responsible only for forecasting *exogenous*
load evolution, and the planner composes the two:

    score(a) = f( twin_forecast(s_k)  +  [KPI(s_k after a) - KPI(s_k)] )

This removes hand-tuned effect constants at their source and makes the
planner's ranking physically grounded rather than heuristic.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# KPI slots the planner scores. These mirror the first five entries of the
# encoded state produced by ExperimentRunner._encode_observation, so a twin
# forecast and an analytic delta are directly comparable.
KPI_NAMES = ("mean_util", "max_util", "util_spread", "queue_norm", "active_norm")
N_KPI = len(KPI_NAMES)

KIND_PLACE, KIND_MIGRATE, KIND_SCALE, KIND_NOOP = "place", "migrate", "scale", "noop"


class ClusterActionSpace:
    """Flat index over the factored (place | migrate | scale | noop) action set."""

    def __init__(self, num_machines: int):
        self.M = int(num_machines)
        self.n = 2 * self.M + 2
        self.SCALE = 2 * self.M
        self.NOOP = 2 * self.M + 1

    # ── decoding ───────────────────────────────────────────────────────────
    def decode(self, a: int) -> Tuple[str, Optional[int]]:
        a = int(a)
        if a < 0 or a >= self.n:
            raise ValueError(f"action {a} outside [0, {self.n})")
        if a < self.M:
            return KIND_PLACE, a
        if a < 2 * self.M:
            return KIND_MIGRATE, a - self.M
        if a == self.SCALE:
            return KIND_SCALE, None
        return KIND_NOOP, None

    def describe(self, a: int) -> str:
        kind, m = self.decode(a)
        return f"{kind}" + (f"->m{m}" if m is not None else "")

    def to_env_action(self, a: int, env) -> np.ndarray:
        """Map a flat action index onto the simulator's (idx, node, type) tuple."""
        kind, m = self.decode(a)
        if kind == KIND_PLACE:
            return np.array([0, int(m), 0], dtype=np.int64)
        if kind == KIND_MIGRATE:
            return np.array([0, int(m), 1], dtype=np.int64)
        if kind == KIND_SCALE:
            return np.array([0, 0, 2], dtype=np.int64)
        return np.array([0, 0, 3], dtype=np.int64)

    # ── feasibility ────────────────────────────────────────────────────────
    @staticmethod
    def _migration_source(env) -> Optional[int]:
        """The simulator migrates from the most-utilised machine that holds tasks."""
        best, best_util = None, -1.0
        for nid in range(len(env.nodes)):
            containers = env.active_containers.get(nid) or []
            if not containers:
                continue
            u = env.nodes[nid].get_utilization()
            if u > best_util:
                best_util, best = u, nid
        return best

    def feasibility_mask(self, env) -> np.ndarray:
        """Boolean mask over the action set; infeasible branches are masked out.

        Measured at rho = 0.90 on the Alibaba trace, a mean of 100.8 of the 102
        branches are feasible, because node memory (65,536 MB) is large relative
        to mean task memory (5,676 MB). Masking therefore matters in the tail
        rather than on average - the per-step minimum observed is 1 feasible
        action - but without it the policy can select branches the environment
        silently rejects, which shows up as an unexplained no-op.
        """
        mask = np.zeros(self.n, dtype=bool)
        mask[self.NOOP] = True

        queue = env.container_queue
        if queue:
            task = queue[0]
            for m, node in enumerate(env.nodes):
                if (node.cpu_available >= task.cpu_request
                        and node.memory_available >= task.memory_request):
                    mask[m] = True
            mask[self.SCALE] = bool(mask[:self.M].any())

        src = self._migration_source(env)
        if src is not None:
            containers = env.active_containers.get(src) or []
            if containers:
                c = containers[0]
                for m, node in enumerate(env.nodes):
                    if m == src:
                        continue
                    if (node.cpu_available >= c.cpu_allocated
                            and node.memory_available >= c.memory_allocated):
                        mask[self.M + m] = True
        return mask

    # ── analytic effect model (no hand-set branch masks) ───────────────────
    @staticmethod
    def _kpis_from(cpu_used: np.ndarray, cpu_cap: np.ndarray,
                   queue_len: int, n_active: int) -> np.ndarray:
        util = np.divide(cpu_used, cpu_cap, out=np.zeros_like(cpu_used),
                         where=cpu_cap > 0)
        return np.array([
            float(np.mean(util)),
            float(np.max(util)) if util.size else 0.0,
            float(np.std(util)),
            min(queue_len / 100.0, 1.0),
            min(n_active / 1000.0, 1.0),
        ], dtype=np.float32)

    def current_kpis(self, env) -> np.ndarray:
        cpu_used = np.array([n.cpu_capacity - n.cpu_available for n in env.nodes])
        cpu_cap = np.array([n.cpu_capacity for n in env.nodes])
        n_active = sum(len(c) for c in env.active_containers.values())
        return self._kpis_from(cpu_used, cpu_cap, len(env.container_queue), n_active)

    def kpi_delta(self, env, a: int) -> np.ndarray:
        """Exact change in the KPI vector caused by executing action `a` now.

        Computed analytically from the task's request and the target machine's
        capacity - no fitted or hand-chosen constants are involved.
        """
        cpu_cap = np.array([n.cpu_capacity for n in env.nodes], dtype=float)
        cpu_used = np.array([n.cpu_capacity - n.cpu_available for n in env.nodes],
                            dtype=float)
        queue_len = len(env.container_queue)
        n_active = sum(len(c) for c in env.active_containers.values())
        before = self._kpis_from(cpu_used, cpu_cap, queue_len, n_active)

        kind, m = self.decode(a)
        used, q, act = cpu_used.copy(), queue_len, n_active

        if kind == KIND_PLACE and env.container_queue:
            task = env.container_queue[0]
            node = env.nodes[m]
            if (node.cpu_available >= task.cpu_request
                    and node.memory_available >= task.memory_request):
                used[m] += task.cpu_request
                q, act = q - 1, act + 1

        elif kind == KIND_MIGRATE:
            src = self._migration_source(env)
            if src is not None and m != src:
                containers = env.active_containers.get(src) or []
                if containers:
                    c = containers[0]
                    node = env.nodes[m]
                    if (node.cpu_available >= c.cpu_allocated
                            and node.memory_available >= c.memory_allocated):
                        used[src] -= c.cpu_allocated
                        used[m] += c.cpu_allocated

        elif kind == KIND_SCALE and env.container_queue:
            task = env.container_queue[0]
            # consolidating best-fit: tightest feasible machine
            feasible = [(i, n.cpu_available + n.memory_available / 1024.0)
                        for i, n in enumerate(env.nodes)
                        if n.cpu_available >= task.cpu_request
                        and n.memory_available >= task.memory_request]
            if feasible:
                tgt = min(feasible, key=lambda t: t[1])[0]
                used[tgt] += task.cpu_request
                q, act = q - 1, act + 1

        after = self._kpis_from(used, cpu_cap, max(q, 0), act)
        return after - before

    def kpi_deltas(self, env, actions: Optional[List[int]] = None) -> Dict[int, np.ndarray]:
        acts = actions if actions is not None else range(self.n)
        return {int(a): self.kpi_delta(env, int(a)) for a in acts}


def planner_score(kpi: np.ndarray,
                  weights: Optional[Dict[str, float]] = None) -> float:
    """Score a predicted KPI vector. Lower queue and overload pressure is better.

    Weights are swept in the sensitivity analysis (S3 in docs/REPRODUCE.md);
    they are the only free parameters left in the
    planner now that the branch effects are computed analytically.
    """
    w = {"queue": 3.0, "active": 1.0, "util": 0.5,
         "overload": 4.0, "balance": 0.5}
    if weights:
        w.update(weights)
    mean_util, max_util, spread, queue_norm, active_norm = (float(x) for x in kpi[:N_KPI])
    return float(
        -w["queue"] * queue_norm
        + w["active"] * active_norm
        + w["util"] * mean_util
        - w["overload"] * max(max_util - 0.9, 0.0)
        - w["balance"] * spread
    )
