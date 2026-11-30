"""Heterogeneous GNN backbone supporting Virtual Node message passing schemes.

Provides a modular heterogeneous GNN architecture (compatible with SAGEConv,
anisotropic gated convolutions like ResGatedGraphConv, or GATConv) that operates
over `HeteroData` graphs enriched with virtual nodes using `HeteroVNConv`.
"""

from typing import Dict, List, Literal, Optional

import torch
from torch import Tensor
from torch_geometric.typing import EdgeType, NodeType


class HeteroVNGNN(torch.nn.Module):
    """Multi-layer heterogeneous GNN with configurable local convs and VN message passing scheme."""

    def __init__(
        self,
        node_types: List[NodeType],
        edge_types: List[EdgeType],
        channels: int,
        num_layers: int = 2,
        conv_type: Literal["sage", "gated", "gat"] = "sage",
        vn_scheme: Literal["vn", "vn_g"] = "vn_g",
        aggr: str = "mean",
    ):
        super().__init__()
        self.channels = channels
        self.num_layers = num_layers
        self.conv_type = conv_type
        self.vn_scheme = vn_scheme
        self.aggr = aggr

    def reset_parameters(self):
        raise NotImplementedError

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
        num_sampled_nodes_dict: Optional[Dict[NodeType, List[int]]] = None,
        num_sampled_edges_dict: Optional[Dict[EdgeType, List[int]]] = None,
    ) -> Dict[NodeType, Tensor]:
        raise NotImplementedError
