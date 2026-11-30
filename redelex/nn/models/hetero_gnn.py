"""Heterogeneous GNN backbone supporting Virtual Node message passing schemes.
- compatible with SAGEConv and anisotropic ResGatedGraphConv (impl of GatedGCN from paper) and GATConv
- synchronous and asynchronous MP schemes
"""

from typing import Dict, List, Literal, Optional

import torch
from torch import Tensor
from torch_geometric.nn import GATConv, MessagePassing, ResGatedGraphConv, SAGEConv
from torch_geometric.typing import EdgeType, NodeType

from redelex.nn.layers import HeteroVNConv


class HeteroVNGNN(torch.nn.Module):
    """Multi-layer heterogeneous GNN with configurable local convs and VN message passing scheme."""

    def __init__(
        self,
        node_types: List[NodeType],
        edge_types: List[EdgeType],
        channels: int,
        num_layers: int = 2,
        # sage -> izotropic (mean/sum)
        # gated -> impl of GatedGCN from the paper (basic attention 0/1?)
        # gat -> learnable attention (softmax over neighbors)
        conv_type: Literal["sage", "gated", "gat"] = "sage",
        vn_scheme: Literal["vn", "vn_g"] = "vn_g",
        aggr: str = "mean",
        with_norm: bool = True,
        with_residuals: bool = True,
    ):
        super().__init__()
        self.channels = channels
        self.num_layers = num_layers
        self.conv_type = conv_type
        self.vn_scheme = vn_scheme
        self.aggr = aggr
        self.with_norm = with_norm
        self.with_residuals = with_residuals

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            edge_convs: Dict[EdgeType, MessagePassing] = {
                edge_type: self._build_edge_conv(edge_type=edge_type)
                for edge_type in edge_types
            }
            self.convs.append(HeteroVNConv(convs=edge_convs, scheme=vn_scheme, aggr=aggr))

        self.norms = None
        if with_norm:
            self.norms = torch.nn.ModuleList()
            for _ in range(num_layers):
                norm_dict = torch.nn.ModuleDict(
                    {node_type: torch.nn.LayerNorm(channels) for node_type in node_types}
                )
                self.norms.append(norm_dict)

        self.reset_parameters()

    def _build_edge_conv(self, edge_type: EdgeType) -> MessagePassing:
        # For VNs edges use mean aggeregation, TODO: maybe change, so i can choose conv for VNs aswell
        if edge_type[0].startswith("VN") or edge_type[2].startswith("VN"):
            return SAGEConv((self.channels, self.channels), self.channels, aggr="mean")

        if self.conv_type == "sage":
            return SAGEConv((self.channels, self.channels), self.channels, aggr=self.aggr)
        elif self.conv_type == "gated":
            return ResGatedGraphConv((self.channels, self.channels), self.channels)
        elif self.conv_type == "gat":
            return GATConv(
                (self.channels, self.channels), self.channels, heads=1, add_self_loops=False
            )
        else:
            raise ValueError(f"Unknown conv_type: {self.conv_type}")

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        if self.with_norm and self.norms is not None:
            for norm_dict in self.norms:
                for norm in norm_dict.values():
                    norm.reset_parameters()

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
        num_sampled_nodes_dict: Optional[Dict[NodeType, List[int]]] = None,
        num_sampled_edges_dict: Optional[Dict[EdgeType, List[int]]] = None,
    ) -> Dict[NodeType, Tensor]:
        for layer in range(self.num_layers):
            x_dict_next = self.convs[layer](x_dict, edge_index_dict)
            for node_type in x_dict:
                x = x_dict_next.get(node_type)
                if x is None:
                    x_dict_next[node_type] = x_dict[node_type]
                    continue
                if self.with_residuals:
                    x = x + x_dict[node_type]
                if self.with_norm and self.norms is not None:
                    x = self.norms[layer][node_type](x)
                x_dict_next[node_type] = x
            x_dict = x_dict_next

        return x_dict
