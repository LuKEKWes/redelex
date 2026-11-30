"""Message passing layers for heterogeneous graphs with Virtual Nodes.
- Synchronous mess passing -> normal nodes and VNs update at the same time in single `HeteroConv` pass
- Asynchronous mess passing -> First normal nodes perform local update over original data
                            -> Virtual nodes aggregate updated local states and exchange info over vn-to-vn subgraph
                            -> Normal nodes recieve updated VN states

"""

from typing import Callable, Dict, Literal, Optional

import torch
from torch import Tensor
from torch_geometric.nn import HeteroConv, MessagePassing
from torch_geometric.typing import EdgeType, NodeType


class HeteroVNConv(torch.nn.Module):
    """Heterogeneous convolution layer supporting synchronous (VN) and sequential (VN_G) updates."""

    def __init__(
        self,
        convs: Dict[EdgeType, MessagePassing],
        scheme: Literal["vn", "vn_g"] = "vn_g",
        aggr: str = "sum",
        act: Optional[Callable[[Tensor], Tensor]] = torch.relu,
    ):
        super().__init__()
        self.scheme = scheme
        self.conv = HeteroConv(convs, aggr=aggr)
        self.act = act

    def reset_parameters(self):
        self.conv.reset_parameters()

    def _apply_act(self, x: Tensor) -> Tensor:
        return self.act(x) if self.act is not None else x

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
    ) -> Dict[NodeType, Tensor]:
        # A, synchrounous (MPNN + VN from the paper)
        if self.scheme == "vn":
            out_dict = self.conv(x_dict, edge_index_dict)
            return {
                k: self._apply_act(out_dict[k]) if k in out_dict else x_dict[k]
                for k in x_dict
            }

        # B, asynchronous (MPNN + VN_G from the paper)
        elif self.scheme == "vn_g":
            # 1. Sort edges in graph
            ## a, normal edges in original graph
            db_edges = {
                et: ei
                for et, ei in edge_index_dict.items()
                if not et[0].startswith("VN") and not et[2].startswith("VN")
            }

            ## b, normal to VN
            n2vn_edges = {
                et: ei
                for et, ei in edge_index_dict.items()
                if not et[0].startswith("VN") and et[2].startswith("VN")
            }

            ## c, VN to normal
            vn2n_edges = {
                et: ei
                for et, ei in edge_index_dict.items()
                if et[0].startswith("VN") and not et[2].startswith("VN")
            }

            ## d, VN to VN
            vn2vn_edges = {
                et: ei
                for et, ei in edge_index_dict.items()
                if et[0].startswith("VN") and et[2].startswith("VN")
            }

            # 2. Local update of normal nodes
            cur_x_dict = dict(x_dict)
            if db_edges:
                loc_out = self.conv(cur_x_dict, db_edges)
                for k, val in loc_out.items():
                    cur_x_dict[k] = self._apply_act(val)

            # 3a. Global update of VNs with new local states
            if n2vn_edges:
                vn_out = self.conv(cur_x_dict, n2vn_edges)
                for k, val in vn_out.items():
                    cur_x_dict[k] = self._apply_act(val)

            # 3b. (Optional if VN subgraph exists) MP between VNs
            if vn2vn_edges:
                vn_graph_out = self.conv(cur_x_dict, vn2vn_edges)
                for k, val in vn_graph_out.items():
                    cur_x_dict[k] = self._apply_act(cur_x_dict[k] + val)

            # 4. Kombination of local and VN states
            if vn2n_edges:
                from_vn_out = self.conv(cur_x_dict, vn2n_edges)
                for k, val in from_vn_out.items():
                    cur_x_dict[k] = cur_x_dict[k] + val

            return cur_x_dict

        else:
            raise ValueError(f"Unknown scheme: {self.scheme}")
