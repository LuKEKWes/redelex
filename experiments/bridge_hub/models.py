"""End-to-end RDL model with `HeteroEdgeAttrGraphSAGE`."""

from typing import Any, Dict, Literal, Optional

import torch
from torch import Tensor
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData
from torch_geometric.typing import EdgeType, NodeType


class SAGEEdgeAttrModel(torch.nn.Module):
    """Full RDL model: encoder -> temporal encoder -> edge-aware SAGE -> MLP head."""

    def __init__(
        self,
        data: HeteroData,
        col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]],
        num_layers: int,
        channels: int,
        out_channels: int,
        tabular_model: Literal["resnet", "linear"] = "resnet",
        aggr: str = "mean",
        norm: str = "batch_norm",
        edge_dim_dict: Optional[Dict[EdgeType, int]] = None,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.channels = channels
        self.out_channels = out_channels
        self.tabular_model = tabular_model
        self.aggr = aggr
        self.norm = norm
        self.edge_dim_dict = edge_dim_dict

    @staticmethod
    def _derive_edge_dim_dict(data: HeteroData) -> Dict[EdgeType, int]:
        """Infer `edge_dim` for every edge type carrying a 2D+ `edge_attr` tensor."""
        raise NotImplementedError

    def reset_parameters(self):
        raise NotImplementedError

    def forward(
        self,
        batch: HeteroData,
        entity_table: NodeType,
    ) -> Tensor:
        raise NotImplementedError
