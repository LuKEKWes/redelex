import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
from torch import Tensor
from torch_geometric.typing import NodeType
from torch_geometric.utils import scatter, softmax


@dataclass
class ModelVNConfig:
    # "global": K VNs shared for across all node types
    # "per_table": Each table gets its own K VNs
    scope: Literal["per_table", "global"] = "per_table"

    # Number of VNs (exact K for "fixed", otherwise upper bound)
    num_vns: int = 1

    # "fixed": fixed no of nodes connected to VN, dictated by num_vns
    # "ratio": ceil(N_T / nodes_per_vn), capped by num_vns
    # "log": ceil(1 + N_T / nodes_per_vn), capped by num_vns
    # "sqrt": ceil(sqrt(N_T / nodes_per_vn)), capped by num_vns
    vn_count_strategy: Literal["fixed", "ratio", "log", "sqrt"] = "fixed"

    # Target capacity for "sqrt" and "ratio"
    nodes_per_vn: int = 300

    # How VNs read from nodes
    # "mean": average pooling (scatter_mean) + linear projection
    # "attention": K learnable query slots attending over nodes (scatter_softmax)
    read_mode: Literal["mean", "attention"] = "mean"

    # How VNs writes message back to normal nodes
    # "add": residual addition (x + msg)
    # "gated": learnable sigmoid gate (x + sigmoid(W[x || msg]) * msg)
    write_mode: Literal["add", "gated"] = "gated"

    # Optional: allow table-level VNs to exchange messages with each other
    inter_table: bool = False


class HeteroVNModule(torch.nn.Module):
    """Learnable VN layer that exchanges global messages among same-type nodes"""

    def __init__(
        self,
        node_types: List[NodeType],
        channels: int,
        config: ModelVNConfig,
        node_counts: Optional[Dict[NodeType, int]] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.node_types = list(node_types)
        self.channels = channels
        self.config = config
        self.dropout = torch.nn.Dropout(dropout)

        # VN keys and compute K for VNs
        self.vn_keys = ["global"] if config.scope == "global" else list(self.node_types)
        self.num_vns_per_key = self._compute_num_vns(node_counts)

        # Initial learnable VN states
        self.init_vn = torch.nn.ParameterDict(
            {
                key: torch.nn.Parameter(torch.empty(self.num_vns_per_key[key], channels))
                for key in self.vn_keys
            }
        )

        # Read modules
        if config.read_mode == "mean":
            self.read_proj = torch.nn.ModuleDict(
                {
                    key: torch.nn.Linear(channels, self.num_vns_per_key[key] * channels)
                    for key in self.vn_keys
                }
            )
        elif config.read_mode == "attention":
            self.queries = torch.nn.ParameterDict(
                {
                    key: torch.nn.Parameter(
                        torch.empty(self.num_vns_per_key[key], channels)
                    )
                    for key in self.vn_keys
                }
            )
            self.k_proj = torch.nn.ModuleDict(
                {key: torch.nn.Linear(channels, channels) for key in self.vn_keys}
            )
            self.v_proj = torch.nn.ModuleDict(
                {key: torch.nn.Linear(channels, channels) for key in self.vn_keys}
            )
        else:
            raise ValueError(f"Unknown read_mode: {config.read_mode}")

        # Optional inter-table self-attention between table VNs
        self.inter_table_attn = None
        self.inter_table_norm = None
        if config.inter_table and config.scope == "per_table":
            num_heads = 4 if channels % 4 == 0 else 1
            self.inter_table_attn = torch.nn.MultiheadAttention(
                embed_dim=channels, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.inter_table_norm = torch.nn.LayerNorm(channels)

        # Write modules
        self.write_proj = torch.nn.ModuleDict(
            {nt: torch.nn.Linear(channels, channels) for nt in self.node_types}
        )
        self.write_gate = None
        if config.write_mode == "gated":
            self.write_gate = torch.nn.ModuleDict(
                {nt: torch.nn.Linear(2 * channels, channels) for nt in self.node_types}
            )
        elif config.write_mode != "add":
            raise ValueError(f"Unknown write_mode: {config.write_mode}")

        self.reset_parameters()

    def _compute_num_vns(
        self, node_counts: Optional[Dict[NodeType, int]]
    ) -> Dict[str, int]:
        """Compute K for each VN key based on vn_count_strategy."""
        K_max = max(1, self.config.num_vns)
        strat = self.config.vn_count_strategy
        cap = max(1, self.config.nodes_per_vn)

        result: Dict[str, int] = {}
        for key in self.vn_keys:
            if strat == "fixed" or node_counts is None:
                k = K_max
            else:
                n = (
                    sum(node_counts.values())
                    if key == "global"
                    else node_counts.get(key, 1)
                )
                n = max(1, n)
                if strat == "ratio":
                    k = math.ceil(n / cap)
                elif strat == "log":
                    k = math.ceil(math.log2(1 + n / cap))
                elif strat == "sqrt":
                    k = math.ceil(math.sqrt(n / cap))
                else:
                    raise ValueError(f"Unknown vn_count_strategy: {strat}")
                k = max(1, min(k, K_max))
            result[key] = k
        return result

    def reset_parameters(self):
        for p in self.init_vn.values():
            torch.nn.init.normal_(p, std=0.02)
        if self.config.read_mode == "mean":
            for lin in self.read_proj.values():
                lin.reset_parameters()
        else:
            for q in self.queries.values():
                torch.nn.init.normal_(q, std=0.02)
            for lin in self.k_proj.values():
                lin.reset_parameters()
            for lin in self.v_proj.values():
                lin.reset_parameters()
        if self.inter_table_attn is not None:
            self.inter_table_attn._reset_parameters()
            self.inter_table_norm.reset_parameters()
        for lin in self.write_proj.values():
            lin.reset_parameters()
        if self.write_gate is not None:
            for lin in self.write_gate.values():
                lin.reset_parameters()

    def _infer_num_graphs(
        self,
        x_dict: Dict[NodeType, Tensor],
        batch_dict: Optional[Dict[NodeType, Tensor]],
    ) -> int:
        """Infer number of independent subgraphs B in the mini-batch (B=1 if static)."""
        if not batch_dict:
            return 1
        max_b = -1
        for nt, x in x_dict.items():
            b = batch_dict.get(nt)
            if b is not None and b.numel() > 0 and x.size(0) > 0:
                max_b = max(max_b, int(b.max().item()))
        return max_b + 1 if max_b >= 0 else 1

    def _get_batch_vec(
        self,
        x: Tensor,
        node_type: NodeType,
        batch_dict: Optional[Dict[NodeType, Tensor]],
    ) -> Tensor:
        """Return subgraph index [N] for node_type (all zeros if static B=1)."""
        if (
            batch_dict is not None
            and node_type in batch_dict
            and batch_dict[node_type] is not None
        ):
            return batch_dict[node_type]
        return torch.zeros(x.size(0), dtype=torch.long, device=x.device)

    def _pool_group(
        self, x: Tensor, batch_vec: Tensor, key: str, num_graphs: int
    ) -> Tensor:
        """Pool node tensor [N, C] into VN state [B, K, C] for one VN key."""
        K = self.num_vns_per_key[key]
        if x.size(0) == 0:
            return torch.zeros(
                (num_graphs, K, self.channels), device=x.device, dtype=x.dtype
            )

        if self.config.read_mode == "mean":
            # [N, C] -> [B, C] -> [B, K*C] -> [B, K, C]
            pooled = scatter(x, batch_vec, dim=0, dim_size=num_graphs, reduce="mean")
            return self.read_proj[key](pooled).view(num_graphs, K, self.channels)

        # Attention pooling: K learnable queries attend over nodes within each subgraph b
        keys = self.k_proj[key](x)  # [N, C]
        vals = self.v_proj[key](x)  # [N, C]
        scores = (keys @ self.queries[key].T) / math.sqrt(self.channels)  # [N, K]
        attn = softmax(scores, index=batch_vec, num_nodes=num_graphs, dim=0)  # [N, K]
        weighted = attn.unsqueeze(-1) * vals.unsqueeze(1)  # [N, K, C]
        return scatter(weighted, batch_vec, dim=0, dim_size=num_graphs, reduce="sum")

    def _read(
        self,
        x_dict: Dict[NodeType, Tensor],
        batch_dict: Optional[Dict[NodeType, Tensor]],
        num_graphs: int,
    ) -> Dict[str, Tensor]:
        """Aggregate node embeddings of the same type into VN state tensors of shape [B, K, C]."""
        if self.config.scope == "global":
            xs, bs = [], []
            for nt, x in x_dict.items():
                if x.size(0) > 0:
                    xs.append(x)
                    bs.append(self._get_batch_vec(x, nt, batch_dict))
            if not xs:
                device = next(self.parameters()).device
                K = self.num_vns_per_key["global"]
                return {
                    "global": torch.zeros((num_graphs, K, self.channels), device=device)
                }
            x_all = torch.cat(xs, dim=0)
            b_all = torch.cat(bs, dim=0)
            return {"global": self._pool_group(x_all, b_all, "global", num_graphs)}

        # per_table: each table pools strictly its own same-type nodes
        vn_states: Dict[str, Tensor] = {}
        for nt in self.node_types:
            if nt in x_dict:
                x = x_dict[nt]
                b_vec = self._get_batch_vec(x, nt, batch_dict)
                vn_states[nt] = self._pool_group(x, b_vec, nt, num_graphs)
        return vn_states

    # TODO: Could add filter to MultiHeadAttention for empty tables
    def _exchange_inter_table(
        self,
        vn_states: Dict[str, Tensor],
    ) -> Dict[str, Tensor]:
        """Optional step: exchange information across table-level VNs (when inter_table=True)."""
        keys = list(vn_states.keys())
        if len(keys) <= 1 or self.inter_table_attn is None:
            return vn_states

        # Concat along slot dim: [B, sum(K_T), C] -> Self-Attention per subgraph b
        sizes = [vn_states[k].size(1) for k in keys]
        all_vn = torch.cat([vn_states[k] for k in keys], dim=1)
        attn_out, _ = self.inter_table_attn(all_vn, all_vn, all_vn)
        all_vn = self.inter_table_norm(all_vn + attn_out)
        splits = torch.split(all_vn, sizes, dim=1)
        return {k: s for k, s in zip(keys, splits)}

    def _write(
        self,
        x_dict: Dict[NodeType, Tensor],
        vn_states: Dict[str, Tensor],
        batch_dict: Optional[Dict[NodeType, Tensor]],
    ) -> Dict[NodeType, Tensor]:
        """Broadcast VN messages back to each node of the same type (add or gated fusion)."""
        out_dict: Dict[NodeType, Tensor] = {}
        for nt, x in x_dict.items():
            key = "global" if self.config.scope == "global" else nt
            if x.size(0) == 0 or key not in vn_states:
                out_dict[nt] = x
                continue

            b_vec = self._get_batch_vec(x, nt, batch_dict)
            vn_per_node = vn_states[key][b_vec]  # [N, K, C]

            # If K > 1, each node attends over its K VN slots to get 1 message [N, C]
            if vn_per_node.size(1) == 1:
                msg = vn_per_node.squeeze(1)
            else:
                w = torch.softmax(
                    (x.unsqueeze(1) * vn_per_node).sum(dim=-1) / math.sqrt(self.channels),
                    dim=-1,
                )  # [N, K]
                msg = (w.unsqueeze(-1) * vn_per_node).sum(dim=1)  # [N, C]

            msg = self.dropout(self.write_proj[nt](msg))

            if self.config.write_mode == "add":
                out_dict[nt] = x + msg
            else:
                gate = torch.sigmoid(self.write_gate[nt](torch.cat([x, msg], dim=-1)))
                out_dict[nt] = x + gate * msg

        return out_dict

    def forward(
        self,
        x_dict: Dict[NodeType, Tensor],
        batch_dict: Optional[Dict[NodeType, Tensor]] = None,
        prev_vn_states: Optional[Dict[str, Tensor]] = None,
        scheme: Literal["vn", "vn_g"] = "vn_g",
        read_x_dict: Optional[Dict[NodeType, Tensor]] = None,
    ) -> Tuple[Dict[NodeType, Tensor], Dict[str, Tensor]]:
        """Run one Virtual Node message passing step.

        Args:
            x_dict: Node embeddings per node type (shape [N_T, C]).
            batch_dict: Subgraph assignment per node type (shape [N_T], values in 0..B-1).
            prev_vn_states: VN states from previous layer (used when scheme == "vn").
            scheme: "vn_g" (sequential: read from current x_dict and write immediately)
                    or "vn" (synchronous: write from prev_vn_states, read new states for next layer).

        Returns:
            Tuple of (updated_x_dict, new_vn_states).
        """
        src_x = read_x_dict if read_x_dict is not None else x_dict
        B = self._infer_num_graphs(x_dict, batch_dict)

        # Compute new VN states from current src_x (odl x_dict for "vn", new x_dict_next for "vn_g")
        new_vn_states = self._read(src_x, batch_dict, num_graphs=B)
        if self.config.inter_table and self.config.scope == "per_table":
            new_vn_states = self._exchange_inter_table(new_vn_states)

        if scheme == "vn_g":
            # Sequential: immediately write newly computed VN states back to nodes
            out_x = self._write(x_dict, new_vn_states, batch_dict)
        elif scheme == "vn":
            # Synchronous: write using previous layer's VN states (or learnable init_vn at layer 0)
            if prev_vn_states is None:
                used_vn = {
                    k: self.init_vn[k].unsqueeze(0).expand(B, -1, -1) for k in new_vn_states
                }
            else:
                used_vn = prev_vn_states
            out_x = self._write(x_dict, used_vn, batch_dict)
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

        return out_x, new_vn_states
