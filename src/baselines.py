"""
Baseline schedulers for edge orchestration
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class SchedulingDecision:
    """Result of a scheduling decision."""
    container_id: int
    target_node_id: int
    action_type: int  # 0=place, 1=migrate, 2=scale
    success: bool
    cost: float = 0.0


class BaseScheduler:
    """Base scheduler class."""
    
    def __init__(self, num_nodes: int):
        self.num_nodes = num_nodes
        self.node_resources = {}  # node_id -> {cpu_available, memory_available}
        self.container_placement = {}  # container_id -> node_id
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Abstract scheduling method."""
        raise NotImplementedError


class RandomScheduler(BaseScheduler):
    """Random placement scheduler."""
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Randomly place containers."""
        decisions = []
        
        for container in containers:
            node_id = np.random.randint(0, len(nodes))
            node = nodes[node_id]
            
            success = node.allocate_resources(
                container.cpu_request, 
                container.memory_request
            )
            
            if success:
                container.node_id = node_id
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=node_id,
                        action_type=0,
                        success=True,
                    )
                )
        
        return decisions


class FirstFitScheduler(BaseScheduler):
    """First-Fit placement scheduler."""
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Place containers on first available node."""
        decisions = []
        
        for container in containers:
            placed = False
            
            for node_id, node in enumerate(nodes):
                if node.allocate_resources(
                    container.cpu_request, 
                    container.memory_request
                ):
                    container.node_id = node_id
                    decisions.append(
                        SchedulingDecision(
                            container_id=container.id,
                            target_node_id=node_id,
                            action_type=0,
                            success=True,
                        )
                    )
                    placed = True
                    break
            
            if not placed:
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=-1,
                        action_type=0,
                        success=False,
                    )
                )
        
        return decisions


class FirstFitDecreasingScheduler(BaseScheduler):
    """First-Fit Decreasing placement scheduler."""
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Place containers sorted by CPU request (descending)."""
        decisions_dict = {}
        
        # Sort containers by CPU request (descending)
        sorted_containers = sorted(containers, 
                                   key=lambda c: c.cpu_request, 
                                   reverse=True)
        
        for container in sorted_containers:
            placed = False
            
            for node_id, node in enumerate(nodes):
                if node.allocate_resources(
                    container.cpu_request, 
                    container.memory_request
                ):
                    container.node_id = node_id
                    decisions_dict[container.id] = SchedulingDecision(
                        container_id=container.id,
                        target_node_id=node_id,
                        action_type=0,
                        success=True,
                    )
                    placed = True
                    break
            
            if not placed:
                decisions_dict[container.id] = SchedulingDecision(
                    container_id=container.id,
                    target_node_id=-1,
                    action_type=0,
                    success=False,
                )
        
        return list(decisions_dict.values())


class BestFitScheduler(BaseScheduler):
    """Best-Fit placement scheduler."""
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Place containers on node with least fragmentation."""
        decisions = []
        
        for container in containers:
            best_node = -1
            best_score = float('inf')
            
            # Score: remaining capacity (lower is better, less fragmentation)
            for node_id, node in enumerate(nodes):
                if (node.cpu_available >= container.cpu_request and 
                    node.memory_available >= container.memory_request):
                    
                    score = node.cpu_available + node.memory_available / 1024
                    if score < best_score:
                        best_score = score
                        best_node = node_id
            
            if best_node >= 0:
                node = nodes[best_node]
                node.allocate_resources(
                    container.cpu_request, 
                    container.memory_request
                )
                container.node_id = best_node
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=best_node,
                        action_type=0,
                        success=True,
                    )
                )
            else:
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=-1,
                        action_type=0,
                        success=False,
                    )
                )
        
        return decisions


class WorstFitScheduler(BaseScheduler):
    """Worst-Fit placement scheduler."""
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Place containers on node with most available resources."""
        decisions = []
        
        for container in containers:
            best_node = -1
            best_score = -float('inf')
            
            # Score: total available capacity (higher is better)
            for node_id, node in enumerate(nodes):
                if (node.cpu_available >= container.cpu_request and 
                    node.memory_available >= container.memory_request):
                    
                    score = node.cpu_available + node.memory_available / 1024
                    if score > best_score:
                        best_score = score
                        best_node = node_id
            
            if best_node >= 0:
                node = nodes[best_node]
                node.allocate_resources(
                    container.cpu_request, 
                    container.memory_request
                )
                container.node_id = best_node
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=best_node,
                        action_type=0,
                        success=True,
                    )
                )
            else:
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=-1,
                        action_type=0,
                        success=False,
                    )
                )
        
        return decisions


class GreedyLatencyScheduler(BaseScheduler):
    """Greedy latency-minimizing scheduler."""
    
    def __init__(self, num_nodes: int, node_distances: Optional[np.ndarray] = None):
        super().__init__(num_nodes)
        # Assume node 0 is gateway/core, others are at edge
        self.node_distances = node_distances or self._default_distances()
    
    def _default_distances(self) -> np.ndarray:
        """Create default distance matrix (edge nodes far from gateway)."""
        distances = np.ones((self.num_nodes, self.num_nodes)) * 10
        for i in range(self.num_nodes):
            distances[i, i] = 0
        distances[1:, 0] = 20  # Edge nodes far from gateway
        distances[0, 1:] = 20
        return distances
    
    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Place containers closest to source (node 0 = gateway)."""
        decisions = []
        
        for container in containers:
            best_node = -1
            best_distance = float('inf')
            
            for node_id, node in enumerate(nodes):
                if (node.cpu_available >= container.cpu_request and 
                    node.memory_available >= container.memory_request):
                    
                    distance = self.node_distances[0, node_id]
                    if distance < best_distance:
                        best_distance = distance
                        best_node = node_id
            
            if best_node >= 0:
                node = nodes[best_node]
                node.allocate_resources(
                    container.cpu_request, 
                    container.memory_request
                )
                container.node_id = best_node
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=best_node,
                        action_type=0,
                        success=True,
                        cost=best_distance,
                    )
                )
            else:
                decisions.append(
                    SchedulingDecision(
                        container_id=container.id,
                        target_node_id=-1,
                        action_type=0,
                        success=False,
                    )
                )
        
        return decisions


class RoundRobinScheduler(BaseScheduler):
    """Round-Robin placement scheduler."""

    def __init__(self, num_nodes: int):
        super().__init__(num_nodes)
        self._counter = 0

    def schedule(self, containers: List, nodes: List) -> List[SchedulingDecision]:
        """Assign each container to the next machine in cyclic order."""
        decisions = []
        for container in containers:
            # Try each node starting from the current counter position
            for attempt in range(len(nodes)):
                node_id = (self._counter + attempt) % len(nodes)
                node = nodes[node_id]
                if node.allocate_resources(container.cpu_request, container.memory_request):
                    container.node_id = node_id
                    self._counter = (node_id + 1) % len(nodes)
                    decisions.append(SchedulingDecision(
                        container_id=container.id,
                        target_node_id=node_id,
                        action_type=0,
                        success=True,
                    ))
                    break
            else:
                decisions.append(SchedulingDecision(
                    container_id=container.id,
                    target_node_id=-1,
                    action_type=0,
                    success=False,
                ))
        return decisions


def get_scheduler(scheduler_type: str, num_nodes: int) -> BaseScheduler:
    """Get scheduler by name."""
    schedulers = {
        'random': RandomScheduler,
        'first_fit': FirstFitScheduler,
        'first_fit_decreasing': FirstFitDecreasingScheduler,
        'best_fit': BestFitScheduler,
        'worst_fit': WorstFitScheduler,
        'greedy_latency': GreedyLatencyScheduler,
        'round_robin': RoundRobinScheduler,
    }
    
    if scheduler_type not in schedulers:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")
    
    return schedulers[scheduler_type](num_nodes)
