"""
TwinEdgeRL: on-policy planner priors for reinforcement-learning edge scheduling.

Corrected cluster simulator driven by the Alibaba v2018 trace, a learned digital
twin with a counterfactual planner, PPO with planner priors, and the heuristic,
model-free and model-based baselines used in the study.
"""

__version__ = "1.0.0"
__author__ = "Research Team"

from .data_loader import AlibabaTraceLoader, create_simulator_dataset
from .simulator import EdgeClusterEnvironment
from .baselines import (
    RandomScheduler, FirstFitScheduler, FirstFitDecreasingScheduler,
    BestFitScheduler, WorstFitScheduler, GreedyLatencyScheduler,
    get_scheduler
)
from .digital_twin import DigitalTwin, PlanningModule, TransformerDynamicsModel, LSTMDynamicsModel
from .semantic_gnn import SemanticGNN, ClusterGraphBuilder, StateEncoder
from .rl_policy import PPOPolicy, TD3Policy
from .utils import (
    load_yaml_config, save_json, load_json,
    MetricsTracker, normalize_metrics, calculate_statistics
)

__all__ = [
    'AlibabaTraceLoader',
    'create_simulator_dataset',
    'EdgeClusterEnvironment',
    'RandomScheduler',
    'FirstFitScheduler',
    'FirstFitDecreasingScheduler',
    'BestFitScheduler',
    'WorstFitScheduler',
    'GreedyLatencyScheduler',
    'get_scheduler',
    'DigitalTwin',
    'PlanningModule',
    'TransformerDynamicsModel',
    'LSTMDynamicsModel',
    'SemanticGNN',
    'ClusterGraphBuilder',
    'StateEncoder',
    'PPOPolicy',
    'TD3Policy',
    'load_yaml_config',
    'save_json',
    'load_json',
    'MetricsTracker',
    'normalize_metrics',
    'calculate_statistics',
]
