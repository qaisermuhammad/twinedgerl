"""
Semantic Graph Neural Network for edge cluster topology encoding
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GAT, global_mean_pool
from torch_geometric.data import Data
import numpy as np
from typing import Dict, Tuple, Optional


class SemanticGNN(nn.Module):
    """Graph Neural Network for semantic edge cluster encoding."""
    
    def __init__(self,
                 node_features: int = 32,
                 edge_features: int = 16,
                 hidden_channels: int = 64,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 use_attention: bool = False):
        """
        Initialize Semantic GNN.
        
        Args:
            node_features: Dimension of node features
            edge_features: Dimension of edge features
            hidden_channels: Hidden layer dimension
            num_layers: Number of GNN layers
            dropout: Dropout rate
            use_attention: Whether to use attention-based convolution
        """
        super().__init__()
        self.node_features = node_features
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.use_attention = use_attention
        self.dropout = dropout
        
        # Input projection for nodes
        self.node_input_proj = nn.Linear(node_features, hidden_channels)
        
        # GNN layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            in_channels = hidden_channels if i > 0 else hidden_channels
            
            if use_attention:
                self.convs.append(GAT(in_channels, hidden_channels, heads=4, dropout=dropout))
            else:
                self.convs.append(GCNConv(in_channels, hidden_channels))
            
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        
        # Output projection
        self.output_proj = nn.Linear(hidden_channels, hidden_channels)
    
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            data: PyTorch Geometric Data object with x, edge_index, batch
        
        Returns:
            Node embeddings [num_nodes, hidden_channels]
        """
        x = data.x
        edge_index = data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None
        
        # Project node features
        x = self.node_input_proj(x)
        x = F.relu(x)
        
        # GNN layers
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Output projection
        x = self.output_proj(x)
        
        return x


class ClusterGraphBuilder:
    """Build graph representation of edge cluster."""
    
    def __init__(self, num_nodes: int, num_services: int):
        """
        Initialize graph builder.
        
        Args:
            num_nodes: Number of edge nodes
            num_services: Number of services/containers
        """
        self.num_nodes = num_nodes
        self.num_services = num_services
    
    def build_graph(self,
                   nodes: list,
                   containers: Dict,
                   service_deployments: Dict,
                   node_distances: Optional[np.ndarray] = None) -> Data:
        """
        Build PyTorch Geometric graph from cluster state.
        
        Args:
            nodes: List of edge nodes
            containers: Dict of active containers
            service_deployments: Dict mapping service_id -> node_id
            node_distances: Optional distance matrix
        
        Returns:
            PyTorch Geometric Data object
        """
        num_total_nodes = self.num_nodes + self.num_services
        
        # Node features: [node_type, cpu_util, mem_util, num_containers, workload_intensity]
        node_features = []
        node_types = []
        
        # Edge node features
        for i, node in enumerate(nodes):
            cpu_util = (node.cpu_capacity - node.cpu_available) / node.cpu_capacity
            mem_util = (node.memory_capacity - node.memory_available) / node.memory_capacity
            num_containers = len(containers.get(i, []))
            workload_intensity = cpu_util * 0.7 + mem_util * 0.3
            
            features = [1.0, cpu_util, mem_util, min(num_containers / 100, 1.0), workload_intensity]
            node_features.append(features)
            node_types.append(0)  # Type 0 = edge node
        
        # Service features
        for service_id in range(self.num_services):
            node_id = service_deployments.get(service_id, -1)
            
            if node_id >= 0:
                # Service deployed somewhere
                placement_certainty = 1.0
                migration_risk = 0.0
            else:
                # Service not deployed
                placement_certainty = 0.0
                migration_risk = 1.0
            
            features = [0.0, placement_certainty, 0.0, 0.0, migration_risk]
            node_features.append(features)
            node_types.append(1)  # Type 1 = service
        
        node_features = torch.from_numpy(np.array(node_features, dtype=np.float32))
        
        # Build edges
        edge_index = []
        edge_weights = []
        
        # Node-to-node edges (physical topology)
        for i in range(self.num_nodes):
            for j in range(i + 1, self.num_nodes):
                # Connect nearby nodes
                if node_distances is not None:
                    weight = 1.0 / (1.0 + node_distances[i, j])
                else:
                    weight = 0.5 if abs(i - j) < 5 else 0.1
                
                edge_index.append([i, j])
                edge_index.append([j, i])
                edge_weights.extend([weight, weight])
        
        # Node-to-service edges (deployment)
        for service_id, node_id in service_deployments.items():
            if node_id >= 0:
                service_idx = self.num_nodes + service_id
                edge_index.append([node_id, service_idx])
                edge_index.append([service_idx, node_id])
                edge_weights.extend([1.0, 1.0])
        
        # Service-to-service edges (dependencies)
        for i in range(self.num_services):
            for j in range(i + 1, self.num_services):
                # Random dependencies
                if np.random.rand() < 0.1:  # 10% dependency chance
                    service_i_idx = self.num_nodes + i
                    service_j_idx = self.num_nodes + j
                    
                    edge_index.append([service_i_idx, service_j_idx])
                    edge_index.append([service_j_idx, service_i_idx])
                    edge_weights.extend([0.5, 0.5])
        
        # Convert to tensor
        if edge_index:
            edge_index = torch.from_numpy(np.array(edge_index, dtype=np.int64).T)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        
        # Create PyG Data object
        data = Data(
            x=node_features,
            edge_index=edge_index,
            node_type=torch.from_numpy(np.array(node_types, dtype=np.int32)),
        )
        
        return data


class StateEncoder:
    """Encode cluster state using semantics and GNN."""
    
    def __init__(self, 
                 num_nodes: int,
                 num_services: int,
                 hidden_dim: int = 64,
                 use_gnn: bool = True):
        """
        Initialize state encoder.
        
        Args:
            num_nodes: Number of edge nodes
            num_services: Number of services
            hidden_dim: Hidden dimension
            use_gnn: Whether to use GNN encoding
        """
        self.num_nodes = num_nodes
        self.num_services = num_services
        self.use_gnn = use_gnn
        
        if use_gnn:
            self.gnn = SemanticGNN(
                node_features=5,
                hidden_channels=hidden_dim,
                num_layers=3
            )
            self.graph_builder = ClusterGraphBuilder(num_nodes, num_services)
        
        # Output dimension
        if use_gnn:
            self.output_dim = hidden_dim * num_nodes
        else:
            self.output_dim = num_nodes * 5  # Manual features
    
    def encode(self,
              nodes: list,
              containers: Dict,
              node_distances: Optional[np.ndarray] = None) -> torch.Tensor:
        """
        Encode cluster state to vector.
        
        Args:
            nodes: List of edge nodes
            containers: Dict mapping node_id -> list of containers
            node_distances: Optional distance matrix
        
        Returns:
            Encoded state vector [output_dim]
        """
        if self.use_gnn:
            # Create service deployment mapping
            service_deployments = {}
            for node_id, containers_list in containers.items():
                for container in containers_list:
                    service_deployments[container.id] = node_id
            
            # Build and process graph
            graph = self.graph_builder.build_graph(
                nodes, 
                containers, 
                service_deployments,
                node_distances
            )
            
            # Get node embeddings
            embeddings = self.gnn(graph)
            
            # Extract node embeddings only
            node_embeddings = embeddings[:self.num_nodes]
            
            # Flatten to vector
            state_vector = node_embeddings.view(-1)
            
            return state_vector
        else:
            # Simple manual encoding
            features = []
            for node in nodes:
                cpu_util = (node.cpu_capacity - node.cpu_available) / node.cpu_capacity
                mem_util = (node.memory_capacity - node.memory_available) / node.memory_capacity
                num_containers = len(containers.get(node.id, []))
                workload_intensity = cpu_util * 0.7 + mem_util * 0.3
                power_util = cpu_util * 0.6 + mem_util * 0.4
                
                features.extend([cpu_util, mem_util, num_containers / 100, workload_intensity, power_util])
            
            return torch.from_numpy(np.array(features, dtype=np.float32))
