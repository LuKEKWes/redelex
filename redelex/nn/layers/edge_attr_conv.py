"""Edge-attribute-aware GraphSAGE convolution layer."""

from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn.conv import MessagePassing


class EdgeAttrSAGEConv(MessagePassing):
    """GraphSAGE conv with optional linear edge-attribute projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: Optional[int] = None,
        aggr: str = "mean",
        normalize: bool = False,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(aggr=aggr, **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.normalize = normalize
        self.bias = bias

        # Standart GraphSAGE projections: lin_l -> aggr neighbors, lin_r for self
        self.lin_l = torch.nn.Linear(in_channels, out_channels, bias=bias)
        self.lin_r = torch.nn.Linear(in_channels, out_channels, bias=False)

        if edge_dim is not None:
            self.lin_edge = torch.nn.Linear(edge_dim, in_channels, bias=False)
        else:
            self.lin_edge = None

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_l.reset_parameters()
        self.lin_r.reset_parameters()
        if self.lin_edge is not None:
            self.lin_edge.reset_parameters()

    def forward(
        self,
        x: Union[Tensor, Tuple[Tensor, Tensor]],
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        # Propagate calls message() for every edge and aggregates into dst node
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        out = self.lin_l(out)

        # Extract dst node features
        x_dst = x[1] if isinstance(x, tuple) else x

        # Add self-connection
        if x_dst.size(-1) == self.in_channels:
            out = out + self.lin_r(x_dst)

        # L2 normalization
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1)

        return out

    def message(
        self,
        x_j: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        # Add edge features to message
        if edge_attr is not None and self.lin_edge is not None:
            return x_j + self.lin_edge(edge_attr)

        return x_j
