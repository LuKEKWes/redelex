"""Heterogeneous GNN backbone supporting Virtual Node message passing schemes.
- compatible with SAGEConv and anisotropic ResGatedGraphConv (impl of GatedGCN from paper) and GATConv
- synchronous and asynchronous MP schemes
"""

from typing import Dict, List, Literal, Optional

import torch
from torch import Tensor
from torch_geometric.nn import GATConv, MessagePassing, ResGatedGraphConv, SAGEConv
from torch_geometric.typing import EdgeType, NodeType

from redelex.nn.layers import HeteroVNConv, HeteroVNModule, ModelVNConfig


class HeteroVNGNN(torch.nn.Module):
    """Multi-layer heterogeneous GNN with configurable local convs and VN message passing scheme."""

    def __init__(
        self,
        node_types: List[NodeType],
        edge_types: List[EdgeType],
        channels: int,
        num_layers: int = 2,
        # sage -> isotropic (mean/sum)
        # gated -> impl of GatedGCN from the paper (basic attention 0/1?)
        # gat -> learnable attention (softmax over neighbors)
        conv_type: Literal["sage", "gated", "gat"] = "sage",
        vn_scheme: Literal["vn", "vn_g"] = "vn_g",
        aggr: str = "mean",
        with_norm: bool = True,
        with_residuals: bool = True,
        model_vn_config: Optional[ModelVNConfig] = None,
        node_counts: Optional[Dict[NodeType, int]] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.channels = channels
        self.num_layers = num_layers
        self.conv_type = conv_type
        self.vn_scheme = vn_scheme
        self.aggr = aggr
        self.with_norm = with_norm
        self.with_residuals = with_residuals
        self.model_vn_config = model_vn_config
        self.dropout = torch.nn.Dropout(dropout)

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            edge_convs: Dict[EdgeType, MessagePassing] = {
                edge_type: self._build_edge_conv(edge_type=edge_type)
                for edge_type in edge_types
            }
            self.convs.append(HeteroVNConv(convs=edge_convs, scheme=vn_scheme, aggr=aggr))

        # Optional model-level learnable VN modules (one per GNN layer)
        self.vn_modules = None
        if model_vn_config is not None:
            self.vn_modules = torch.nn.ModuleList(
                [
                    HeteroVNModule(
                        node_types=node_types,
                        channels=channels,
                        config=model_vn_config,
                        node_counts=node_counts,
                        dropout=dropout,
                    )
                    for _ in range(num_layers)
                ]
            )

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
        if self.vn_modules is not None:
            for vn_mod in self.vn_modules:
                vn_mod.reset_parameters()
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
        batch_dict: Optional[Dict[NodeType, Tensor]] = None,
    ) -> Dict[NodeType, Tensor]:
        vn_states = None

        for layer in range(self.num_layers):
            # 1. Local heterogenous MP
            x_dict_next = self.convs[layer](x_dict, edge_index_dict)

            # Ensure all node types exist in x_dict_next before VN module
            for node_type in x_dict:
                if node_type not in x_dict_next or x_dict_next[node_type] is None:
                    x_dict_next[node_type] = x_dict[node_type]

            # 2. Optional model-level learnable VN message passing
            if self.vn_modules is not None:
                x_dict_next, vn_states = self.vn_modules[layer](
                    x_dict_next,
                    batch_dict=batch_dict,
                    prev_vn_states=vn_states,
                    scheme=self.vn_scheme,
                    read_x_dict=x_dict if self.vn_scheme == "vn" else x_dict_next,
                )

            # 3. Residual connections and per-node LayerNorm
            for node_type in x_dict:
                x = x_dict_next.get(node_type)
                if x is None:
                    x_dict_next[node_type] = x_dict[node_type]
                    continue
                if self.with_residuals:
                    x = x_dict[node_type] + self.dropout(x)
                else:
                    x = self.dropout(x)
                if self.with_norm and self.norms is not None:
                    x = self.norms[layer][node_type](x)
                x_dict_next[node_type] = x
            x_dict = x_dict_next

        return x_dict
