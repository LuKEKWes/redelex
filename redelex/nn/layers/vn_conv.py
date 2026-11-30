"""Message passing layers for heterogeneous graphs with Virtual Nodes.

Implements the message passing schemes from 'Understanding Virtual Nodes:
Oversquashing and Node Heterogeneity' (Southern et al., ICLR 2025):
- Standard synchronous/parallel message passing (`MPNN + VN`), where normal nodes
  and virtual nodes update simultaneously in a single `HeteroConv` pass.
- Sequential/asynchronous message passing (`MPNN + VN_G`), where within a single layer:
  1. Normal nodes first perform a local update over original database edges (`h_{i,loc}`).
  2. Virtual nodes aggregate these updated local states (`h_vn`) and optionally
     exchange information over the static VN-to-VN subgraph.
  3. Normal nodes immediately receive the updated VN states in the same layer,
     achieving heterogeneous node sensitivity in O(|E| + N) time.
"""

from typing import Dict, Literal

import torch
from torch import Tensor
from torch_geometric.nn import MessagePassing
from torch_geometric.typing import EdgeType, NodeType


class HeteroVNConv(torch.nn.Module):
    """Heterogeneous convolution layer supporting synchronous (VN) and sequential (VN_G) updates."""

    def __init__(
        self,
        convs: Dict[EdgeType, MessagePassing],
        scheme: Literal["vn", "vn_g"] = "vn_g",
        aggr: str = "sum",
    ):
        super().__init__()
        self.scheme = scheme
        self.aggr = aggr

    def reset_parameters(self):
        raise NotImplementedError

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
    ) -> Dict[NodeType, Tensor]:
        raise NotImplementedError
