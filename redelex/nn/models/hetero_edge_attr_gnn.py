"""Heterogeneous GraphSAGE backbone with optional edge-attribute support."""

from typing import Dict, List, Optional

import torch
from torch import Tensor
from torch_geometric.typing import EdgeType, NodeType


class HeteroEdgeAttrGraphSAGE(torch.nn.Module):
    """Multi-layer heterogeneous GraphSAGE using `EdgeAttrSAGEConv`."""

    def __init__(
        self,
        node_types: List[NodeType],
        edge_types: List[EdgeType],
        channels: int,
        edge_dim_dict: Optional[Dict[EdgeType, int]] = None,
        aggr: str = "mean",
        num_layers: int = 2,
    ):
        super().__init__()
        self.node_types = node_types
        self.edge_types = edge_types
        self.channels = channels
        self.edge_dim_dict = edge_dim_dict or {}
        self.aggr = aggr
        self.num_layers = num_layers

    def reset_parameters(self):
        raise NotImplementedError

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
        edge_attr_dict: Optional[Dict[EdgeType, Tensor]] = None,
        num_sampled_nodes_dict: Optional[Dict[NodeType, List[int]]] = None,
        num_sampled_edges_dict: Optional[Dict[EdgeType, List[int]]] = None,
    ) -> Dict[NodeType, Tensor]:
        raise NotImplementedError
