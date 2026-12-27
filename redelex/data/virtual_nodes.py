"""Data and topological structure for Virtual Nodes (VNs) in heterogeneous graphs.
- Init of VN node types and constant TensorFrame attributes
- Adaptive or fixed VN count (K) per scope based on node counts / VN capacity
- Construction of VN subgraph topology (none, schema, complete)
- Connectivity between VNs and database nodes with strict per-subgraph isolation
"""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData


@dataclass
class VirtualNodeConfig:
    """Configuration for graph-level virtual node topology and connectivity."""

    # "global": K VNs shared across all node types
    # "per_table": each table gets its own K_T VNs
    scope: Literal["global", "per_table"] = "per_table"

    # Number of VNs per scope (exact K for "fixed", upper bound K_max for adaptive modes)
    num_vns_per_scope: int = 1

    # "fixed": always num_vns_per_scope VNs
    # "ratio": ceil(N_T / nodes_per_vn), capped by num_vns_per_scope
    # "log": ceil(log(1 + n / nodes_per_vn)), capped by num_vns_per_scope
    # "sqrt": ceil(sqrt(N_T / nodes_per_vn)), capped by num_vns_per_scope
    vn_count_strategy: Literal["fixed", "ratio", "log", "sqrt"] = "fixed"

    # Target node capacity per VN for "ratio" and "sqrt"
    nodes_per_vn: int = 300

    # "none": no edges between VNs
    # "schema": inter-table VN edges copy PK-FK schema edges (per_table only)
    # "complete": all VNs within a subgraph connected to each other
    vn_graph_type: Literal["none", "schema", "complete"] = "schema"

    # "all": every node in scope connects to all K VNs in that scope
    # "partition": nodes distributed disjointly across K VNs (1 node -> 1 VN)
    node_connectivity: Literal["all", "partition"] = "all"


def make_const_tensor_frame(
    num_rows: int, device: Optional[torch.device] = None
) -> Tuple[TensorFrame, Dict[StatType, Any]]:
    """Create a 1-column constant TensorFrame so VNs pass through HeteroEncoder."""
    tf = TensorFrame(
        feat_dict={
            stype.numerical: torch.ones((num_rows, 1), dtype=torch.float32, device=device)
        },
        col_names_dict={stype.numerical: ["__const__"]},
    )
    col_stats = {
        "__const__": {
            StatType.MEAN: 1.0,
            StatType.STD: 0.0,
            StatType.QUANTILES: [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    }
    return tf, col_stats


def compute_num_vns_per_vn_type(
    data: HeteroData,
    db_node_types: List[str],
    vn_types: List[str],
    config: VirtualNodeConfig,
    num_subgraphs: int,
    node_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """Compute VN count K for each vn_type using config.vn_count_strategy.

    When node_counts is None, uses the effective per-subgraph node count
    ceil(num_rows / B), which equals num_rows for static graphs (B=1) and stays
    independent of batch_size for disjoint mini-batches (B>1).
    """
    K_max = max(1, config.num_vns_per_scope)
    strat = config.vn_count_strategy
    cap = max(1, config.nodes_per_vn)
    B = max(1, num_subgraphs)

    result: Dict[str, int] = {}
    for vn_type in vn_types:
        if strat == "fixed":
            result[vn_type] = K_max
            continue

        if config.scope == "global":
            if node_counts is not None:
                n = sum(node_counts.get(nt, 0) for nt in db_node_types)
            else:
                n = math.ceil(sum(data[nt].tf.num_rows for nt in db_node_types) / B)
        else:
            table = vn_type.removeprefix("VN_")
            if node_counts is not None:
                n = node_counts.get(table, 1)
            else:
                n = math.ceil(data[table].tf.num_rows / B)

        n = max(1, n)
        if strat == "ratio":
            k = math.ceil(n / cap)
        elif strat == "log":
            k = math.ceil(math.log2(1 + n / cap))
        elif strat == "sqrt":
            k = math.ceil(math.sqrt(n / cap))
        else:
            raise ValueError(f"Unknown vn_count_strategy: {strat}")

        result[vn_type] = max(1, min(k, K_max))

    return result


def build_intra_vn_edges(
    K: int, mode: str = "complete", device: Optional[torch.device] = None
) -> Tensor:
    """Build directed all-pairs edges (without self-loops) among K VNs of the same type."""
    if mode != "complete":
        raise ValueError(f"Mode {mode} not recognized!")
    if K <= 1:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    src = torch.arange(K, device=device).repeat_interleave(K)
    dst = torch.arange(K, device=device).repeat(K)
    mask = src != dst
    return torch.stack([src[mask], dst[mask]], dim=0)


def build_all_pairs_edges(
    K_src: int, K_dst: int, device: Optional[torch.device] = None
) -> Tensor:
    """Build complete bipartite edges between K_src source VNs and K_dst target VNs."""
    src = torch.arange(K_src, device=device).repeat_interleave(K_dst)
    dst = torch.arange(K_dst, device=device).repeat(K_src)

    return torch.stack([src, dst], dim=0)


def repeat_edges_for_batches(
    edge_index: Tensor, K_src: int, B: int, K_dst: Optional[int] = None
) -> Tensor:
    """Repeat a single-subgraph VN edge template across B independent subgraphs.

    Supports asymmetric VN counts (K_src != K_dst) by shifting row 0 by b * K_src
    and row 1 by b * K_dst so VNs from different subgraphs never connect.
    """
    if B == 1 or edge_index.numel() == 0:
        return edge_index
    if K_dst is None:
        K_dst = K_src
    b = torch.arange(B, device=edge_index.device)
    offset = torch.stack([b * K_src, b * K_dst], dim=0).unsqueeze(-1)  # [2, B, 1]
    return (edge_index.unsqueeze(1) + offset).reshape(2, -1)


def add_virtual_nodes_to_data(
    data: HeteroData,
    config: VirtualNodeConfig,
    col_stats_dict: Optional[Dict[str, Dict[str, Dict[StatType, Any]]]] = None,
    node_counts: Optional[Dict[str, int]] = None,
) -> Tuple[HeteroData, Optional[Dict[str, Dict[str, Dict[StatType, Any]]]]]:
    """Add virtual nodes, their attributes, and connecting edges to a `HeteroData` object.

    Handles both static graphs (B = 1) and disjoint/temporal mini-batches (B >= 1)
    with either fixed or adaptive VN counts K_T per scope.
    """
    # Filter out node types that have no rows in the current graph/batch
    db_node_types = [
        nt for nt in data.node_types if not nt.startswith("VN") and data[nt].tf.num_rows > 0
    ]
    db_edge_types = [
        et
        for et in data.edge_types
        if "VN" not in et[1] and et[0] in db_node_types and et[2] in db_node_types
    ]

    # Detect number of disjoint/temporal subgraphs B in the mini-batch
    batch_tensors = [
        data[nt].batch
        for nt in db_node_types
        if hasattr(data[nt], "batch")
        and data[nt].batch is not None
        and data[nt].batch.numel() > 0
    ]
    B = int(max(b.max().item() for b in batch_tensors)) + 1 if batch_tensors else 1

    # 1. Create VN node types and compute K_T for each VN type
    if config.scope == "global":
        vn_types = ["VN"]
        table_to_vn_type = {table: "VN" for table in db_node_types}
    elif config.scope == "per_table":
        vn_types = [f"VN_{table}" for table in db_node_types]
        table_to_vn_type = {table: f"VN_{table}" for table in db_node_types}
    else:
        raise ValueError(f"Config scope wrong: {config.scope}")

    device = batch_tensors[0].device if batch_tensors else None

    k_per_vn = compute_num_vns_per_vn_type(
        data=data,
        db_node_types=db_node_types,
        vn_types=vn_types,
        config=config,
        num_subgraphs=B,
        node_counts=node_counts,
    )

    # Create TensorFrame with B * K_vn rows and one constant column per vn_type
    for vn_type in vn_types:
        K_vn = k_per_vn[vn_type]
        data[vn_type].tf, vn_col_stats = make_const_tensor_frame(B * K_vn, device=device)
        data[vn_type].num_nodes = B * K_vn
        if batch_tensors:
            # Assign each block of K_vn virtual nodes to its subgraph index 0..B-1
            data[vn_type].batch = torch.arange(B, device=device).repeat_interleave(K_vn)
        if col_stats_dict is not None:
            col_stats_dict[vn_type] = vn_col_stats

    # 2. Connect normal nodes to VNs (strictly within the same subgraph)
    for table in db_node_types:
        vn_type = table_to_vn_type[table]
        K_vn = k_per_vn[vn_type]
        num_nodes = data[table].tf.num_rows
        if num_nodes == 0:
            continue

        if hasattr(data[table], "batch") and data[table].batch is not None:
            node_batch = data[table].batch
        else:
            node_batch = torch.zeros(num_nodes, dtype=torch.long, device=device)

        if config.node_connectivity == "all":
            # Each normal node connects to all K_vn virtual nodes in its subgraph
            node_idx = torch.arange(num_nodes, device=device).repeat_interleave(K_vn)
            vn_offset = (node_batch * K_vn).repeat_interleave(K_vn)
            vn_idx = torch.arange(K_vn, device=device).repeat(num_nodes) + vn_offset
        elif config.node_connectivity == "partition":
            # Each normal node connects to exactly one VN in its subgraph
            node_idx = torch.arange(num_nodes, device=device)
            vn_idx = (node_idx % K_vn) + (node_batch * K_vn)
        else:
            raise ValueError(f"Config node connectivity wrong: {config.node_connectivity}")

        data[table, "n2VN", vn_type].edge_index = torch.stack([node_idx, vn_idx], dim=0)
        data[vn_type, "VN2n", table].edge_index = torch.stack([vn_idx, node_idx], dim=0)

    # 3. Connect VNs to each other (within the same subgraph)
    if config.vn_graph_type not in ("none", "schema", "complete"):
        raise ValueError(f"Unknown vn_graph_type: {config.vn_graph_type}")

    # 3a. Intra-type VN edges (only when complete and K_vn > 1)
    if config.vn_graph_type == "complete":
        for vn_type in vn_types:
            K_vn = k_per_vn[vn_type]
            if K_vn > 1:
                base_intra = build_intra_vn_edges(K_vn, "complete", device=device)
                data[vn_type, "VN2VN", vn_type].edge_index = repeat_edges_for_batches(
                    base_intra, K_vn, B
                )

    # 3b. Inter-table VN edges (per_table only; supports K_src != K_dst)
    if config.scope == "per_table":
        if config.vn_graph_type == "schema":
            for src, rel_name, dst in db_edge_types:
                vn_src = table_to_vn_type[src]
                vn_dst = table_to_vn_type[dst]
                K_src, K_dst = k_per_vn[vn_src], k_per_vn[vn_dst]
                base_inter = build_all_pairs_edges(K_src, K_dst, device=device)
                data[
                    vn_src, f"VN_{rel_name}", vn_dst
                ].edge_index = repeat_edges_for_batches(base_inter, K_src, B, K_dst)

        elif config.vn_graph_type == "complete":
            for vn_src in vn_types:
                for vn_dst in vn_types:
                    if vn_src != vn_dst:
                        K_src, K_dst = k_per_vn[vn_src], k_per_vn[vn_dst]
                        base_inter = build_all_pairs_edges(K_src, K_dst, device=device)
                        data[
                            vn_src, f"VN2VN_{vn_src}_{vn_dst}", vn_dst
                        ].edge_index = repeat_edges_for_batches(base_inter, K_src, B, K_dst)

    return data, col_stats_dict
