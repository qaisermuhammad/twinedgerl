"""
Utility functions for TwinEdgeRL
"""
import os
import json
import yaml
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from pathlib import Path


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_json(data: Any, filepath: str) -> None:
    """Save data to JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: str) -> Any:
    """Load JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def setup_directories(base_path: str) -> None:
    """Ensure all necessary directories exist."""
    dirs = [
        f"{base_path}/data/alibaba_traces",
        f"{base_path}/data/processed",
        f"{base_path}/results/metrics",
        f"{base_path}/results/plots",
        f"{base_path}/logs",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


class MetricsTracker:
    """Track metrics during training and evaluation."""
    
    def __init__(self):
        self.metrics = {
            'reward': [],
            'latency': [],
            'power': [],
            'migrations': [],
            'sla_violations': [],
            'utilization': [],
            'prediction_error': [],
            'planning_advantage': [],
        }
    
    def add_metric(self, metric_name: str, value: float) -> None:
        """Add a metric value."""
        if metric_name in self.metrics:
            self.metrics[metric_name].append(value)
    
    def add_batch(self, batch_metrics: Dict[str, float]) -> None:
        """Add multiple metrics at once."""
        for name, value in batch_metrics.items():
            self.add_metric(name, value)
    
    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics for all metrics."""
        summary = {}
        for name, values in self.metrics.items():
            if values:
                summary[name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'count': len(values),
                }
        return summary
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert metrics to DataFrame for easier analysis."""
        # Find max length
        max_len = max(len(v) for v in self.metrics.values()) if self.metrics else 0
        
        # Pad arrays to same length
        padded = {}
        for name, values in self.metrics.items():
            padded[name] = values + [np.nan] * (max_len - len(values))
        
        return pd.DataFrame(padded)
    
    def save(self, filepath: str) -> None:
        """Save metrics to CSV."""
        df = self.to_dataframe()
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        
        # Also save summary
        summary = self.get_summary()
        summary_path = filepath.replace('.csv', '_summary.json')
        save_json(summary, summary_path)


def normalize_metrics(values: np.ndarray) -> np.ndarray:
    """Normalize metrics to [0, 1] range."""
    min_val = np.min(values)
    max_val = np.max(values)
    if max_val == min_val:
        return np.zeros_like(values)
    return (values - min_val) / (max_val - min_val)


def calculate_statistics(values: List[float]) -> Dict[str, float]:
    """Calculate basic statistics."""
    if not values:
        return {}
    return {
        'mean': float(np.mean(values)),
        'std': float(np.std(values)),
        'median': float(np.median(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
    }
