"""Edge-attribute-aware GraphSAGE convolution layer."""

from typing import Optional, Tuple, Union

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

    def reset_parameters(self):
        raise NotImplementedError

    def forward(
        self,
        x: Union[Tensor, Tuple[Tensor, Tensor]],
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        raise NotImplementedError

    def message(
        self,
        x_j: Tensor,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        raise NotImplementedError
