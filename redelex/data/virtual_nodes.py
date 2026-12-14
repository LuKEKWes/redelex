"""Data and topological structure for Virtual Nodes (VNs) in heterogeneous graphs.
-Init of VNs types
-Init of VNs attributes
-Contruct of static VNs subgraph topology
-Const of conectivity between VNs and database nodes
"""

from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_frame.data import Dataset
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData


@dataclass
class VirtualNodeConfig:
    """Configuration for virtual node subgraph topology and connectivity."""

    # "global": K VNs for the whole graph
    # "per_table": K VNs per table
    scope: Literal["global", "per_table"] = "per_table"
    num_vns_per_scope: int = 1  # K - for fixed no of VNs

    # Proposed change:
    # "fixed": Fixed number of VNs (K)
    # "ratio": Max capacity of VN
    # "log": Logarithmic number of VNs
    # vn_count_strategy: Literal["fixed", "ratio", "log", "sqrt"] = "fixed"
    # nodes_per_vn: int = 16 # VN capacity

    # "none": no edges between VNs
    # "schema": edges between VNs copy the PK-FK edges by schema graph
    # "complete": all VNs connected between each other
    # "ring": VNs connected into a ring/circle #TODO: remove this slop
    vn_graph_type: Literal["none", "schema", "complete", "ring"] = "schema"

    # TODO: add number of how many nodes are to be connect to VNs
    # "all": all nodes in scope are connected to each K VNs in that scope
    # "partition": nodes distributed disjointly bewteen K VNs in scope (1 node -> 1 VN)
    node_connectivity: Literal["all", "partition"] = "all"


def make_const_tensor_frame(
    num_rows: int, device: Optional[torch.device] = None
) -> Tuple[TensorFrame, Dict[StatType, Any]]:
    df = pd.DataFrame({"__const__": np.ones(num_rows, dtype=np.float32)})
    dataset = Dataset(df=df, col_to_stype={"__const__": stype.numerical}).materialize(
        device=device
    )

    return dataset.tensor_frame, dataset.col_stats


def build_intra_vn_edges(K: int, mode: str) -> Tensor:
    if mode == "complete" or (mode == "ring" and K == 2):
        src = torch.arange(K).repeat_interleave(K)
        dst = torch.arange(K).repeat(K)
        mask = src != dst
        edge_index = torch.stack([src[mask], dst[mask]], dim=0)
    elif mode == "ring":
        idx = torch.arange(K)
        next_idx = (idx + 1) % K
        src = torch.cat([idx, next_idx])
        dst = torch.cat([next_idx, idx])
        edge_index = torch.stack([src, dst], dim=0)
    else:
        raise ValueError(f"Mode {mode} not recognized!")

    return edge_index


def build_all_pairs_edges(K_src: int, K_dst: int) -> Tensor:
    src = torch.arange(K_src).repeat_interleave(K_dst)
    dst = torch.arange(K_dst).repeat(K_src)

    return torch.stack([src, dst], dim=0)


def repeat_edges_for_batches(edge_index: Tensor, K: int, B: int) -> Tensor:
    """Repeat template of VN edge_index for B independant subgraphs/batches
    - ensures that VNs for one subgraph dont communicate with the other VNs for different subgraph"""
    if B == 1:
        return edge_index
    offset = (torch.arange(B) * K).view(1, B, 1)
    return (edge_index.unsqueeze(1) + offset).reshape(2, -1)


def add_virtual_nodes_to_data(
    data: HeteroData,
    config: VirtualNodeConfig,
    col_stats_dict: Optional[Dict[str, Dict[str, Dict[StatType, Any]]]] = None,
) -> Tuple[HeteroData, Optional[Dict[str, Dict[str, Dict[StatType, Any]]]]]:
    """Add virtual nodes, their attributes, and connecting edges to a `HeteroData` object.
    - should handle both static graphs (batch size = 1) and disjoint/temporal mini-batches (batch size >= 1)"""

    # New: filter out node_types that are not present in the bacth (for the whole graph -> still works the same)
    db_node_types = [
        nt for nt in data.node_types if not nt.startswith("VN") and data[nt].tf.num_rows > 0
    ]
    db_edge_types = [
        et
        for et in data.edge_types
        if "VN" not in et[1] and et[0] in db_node_types and et[2] in db_node_types
    ]
    K = config.num_vns_per_scope

    # Check if data is a batch of disjoint/temporal subgraphs
    batch_tensors = [
        data[nt].batch
        for nt in db_node_types
        if hasattr(data[nt], "batch")
        and data[nt].batch is not None
        and data[nt].batch.numel() > 0
    ]

    B = int(max(b.max().item() for b in batch_tensors)) + 1 if batch_tensors else 1

    # 1. creation of VNs and their atributes
    if config.scope == "global":  # global -> same VN type
        vn_types = ["VN"]
        table_to_vn_type = {table: "VN" for table in db_node_types}
    elif config.scope == "per_table":  # per_table -> vns connected to certain tables only
        vn_types = [f"VN_{table}" for table in db_node_types]
        table_to_vn_type = {table: f"VN_{table}" for table in db_node_types}
    else:
        raise ValueError(f"Config scope wrong: {config.scope}")

    # create TensorFrame with B * K rows and one const column
    for vn_type in vn_types:
        data[vn_type].tf, vn_col_stats = make_const_tensor_frame(B * K)
        data[vn_type].num_nodes = B * K
        if batch_tensors:
            # if B = 3 and K = 2 so VNs = [0,1,2,3,4,5]
            # torch.arrange(B) -> list of subgraphs [0, 1, 2]
            # repeat_interleave(K) -> [0, 0, 1, 1, 2, 2] -> tells where each VN belongs
            data[vn_type].batch = torch.arange(B).repeat_interleave(K)
        if col_stats_dict is not None:
            col_stats_dict[vn_type] = vn_col_stats

    # 2. Connecting normal nodes to VNs (within the same subgraph)
    for table in db_node_types:
        vn_type = table_to_vn_type[table]
        num_nodes = data[table].tf.num_rows
        if num_nodes == 0:
            continue

        if hasattr(data[table], "batch") and data[table].batch is not None:
            node_batch = data[table].batch
        else:
            node_batch = torch.zeros(num_nodes, dtype=torch.long)

        # all nodes connected to all K VNs in subgraph
        if config.node_connectivity == "all":
            node_idx = torch.arange(num_nodes).repeat_interleave(K)
            vn_offset = (node_batch * K).repeat_interleave(K)
            vn_idx = torch.arange(K).repeat(num_nodes) + vn_offset

        # each normal node connected only to one VN in subgraph
        elif config.node_connectivity == "partition":
            node_idx = torch.arange(num_nodes)
            vn_idx = (node_idx % K) + (node_batch * K)
        else:
            raise ValueError(f"Config node connectivity wrong: {config.node_connectivity}")

        data[table, "n2VN", vn_type].edge_index = torch.stack([node_idx, vn_idx], dim=0)
        data[vn_type, "VN2n", table].edge_index = torch.stack([vn_idx, node_idx], dim=0)

    # 3. Connecting VNs between each other (within the same subgraph)
    if K > 1 and config.vn_graph_type in ("complete", "ring"):
        for vn_type in vn_types:
            base_intra_edge_idx = build_intra_vn_edges(K, config.vn_graph_type)
            intra_edge_idx = repeat_edges_for_batches(base_intra_edge_idx, K, B)
            data[vn_type, "VN2VN", vn_type].edge_index = intra_edge_idx

    if config.scope == "per_table":
        base_inter_edge_idx = build_all_pairs_edges(K, K)
        inter_edge_idx = repeat_edges_for_batches(base_inter_edge_idx, K, B)
        if config.vn_graph_type == "schema":
            for src, rel_name, dst in db_edge_types:
                vn_src = table_to_vn_type[src]
                vn_dst = table_to_vn_type[dst]
                data[vn_src, f"VN_{rel_name}", vn_dst].edge_index = inter_edge_idx.clone()

        elif config.vn_graph_type == "complete":
            for vn_src in vn_types:
                for vn_dst in vn_types:
                    if vn_src != vn_dst:
                        data[
                            vn_src, f"VN2VN_{vn_src}_{vn_dst}", vn_dst
                        ].edge_index = inter_edge_idx.clone()

    return data, col_stats_dict
