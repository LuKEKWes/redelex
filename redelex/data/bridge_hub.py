"""Bridge and hub table rewiring for heterogeneous PK-FK graphs."""

import itertools
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from relbench.base import Database, Table
from torch import Tensor
from torch_frame import TensorFrame, stype
from torch_frame.config import TextEmbedderConfig
from torch_frame.data import Dataset
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData
from torch_geometric.typing import EdgeType
from torch_geometric.utils import sort_edge_index

from redelex.utils.datetime import to_unix_time

from .graph import remove_pkey_fkey
from .text_embedder import GloveTextEmbedder, TextEmbedder

BridgeStrategy = Literal["default", "keep_attributes", "keep_table"]
HubStrategy = Literal["default_combinations", "keep_attributes", "keep_table"]


@dataclass
class BridgeHubConfig:
    """Config for bridge (2 FKs) and hub (3+ FKs) table rewiring."""

    process_bridge: bool = False
    bridge_strategy: BridgeStrategy = "default"
    process_hub: bool = False
    hub_strategy: HubStrategy = "default_combinations"
    protected_tables: Tuple[str, ...] = ()
    # Toggle attaching '.edge_time' to temporal edges so NeighborLoader
    # Can filter future p2p and f2p edges without conflicting with node '.time'
    use_edge_time: bool = True


class BridgeHubGraphBuilder:
    """Builds a `HeteroData` graph with optional bridge/hub rewiring."""

    def __init__(
        self,
        db: Database,
        col_to_stype_dict: Dict[str, Dict[str, stype]],
        config: Optional[BridgeHubConfig] = None,
        text_embedder: Optional[TextEmbedder] = None,
        cache_dir: Optional[str] = None,
        target: Optional[Tuple[str, str]] = None,
    ):
        self.db = db
        self.col_to_stype_dict = col_to_stype_dict
        self.config = config or BridgeHubConfig()
        self.text_embedder = text_embedder or GloveTextEmbedder(device=torch.device("cpu"))
        self.cache_dir = cache_dir
        self.target = target

        self.data: HeteroData = HeteroData()
        self.col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]] = {}
        self.cannot_delete: Dict[str, bool] = {}
        # Cache of unix timestamps per table that has a 'time_col'
        self.table_times: Dict[str, Tensor] = {}

        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)

    def _make_dataset(self, table_name: str, table: Table) -> Dataset:
        """Materialize a table into a torch-frame `Dataset`."""
        df = table.df

        if (
            table.pkey_col is not None
            and not (df[table.pkey_col].values == np.arange(len(df))).all()
        ):
            raise ValueError(
                f"Primary key '{table.pkey_col}' of table '{table_name}' must be 0 ... len-1"
            )

        col_to_stype = dict(self.col_to_stype_dict[table_name])
        # removing since they will not be used as input feature
        remove_pkey_fkey(col_to_stype, table)

        if len(col_to_stype) == 0:  # no feature columns -> add a constant
            col_to_stype = {"__const__": stype.numerical}
            # For adding edges later
            fkey_dict = {key: df[key] for key in table.fkey_col_to_pkey_table}
            df = pd.DataFrame({"__const__": np.ones(len(table.df)), **fkey_dict})

        path = (
            None
            if self.cache_dir is None
            else os.path.join(self.cache_dir, f"{table_name}.pt")
        )

        return Dataset(
            df=df,
            col_to_stype=col_to_stype,
            col_to_text_embedder_cfg=TextEmbedderConfig(
                text_embedder=self.text_embedder, batch_size=256
            ),
            target_col=(
                self.target[1]
                if self.target is not None and self.target[0] == table_name
                else None
            ),
        ).materialize(device=torch.device("cpu"), path=path)

    @staticmethod
    def _tensor_frame_to_edge_attr(tensor_frame: TensorFrame) -> Optional[Tensor]:
        """Convert a `TensorFrame` into a dense float `edge_attr` tensor."""
        feature_dict = getattr(tensor_frame, "feat_dict", None)
        if not feature_dict:
            return None

        tensor_list = []
        for _, feature in sorted(feature_dict.items(), key=lambda item: str(item[0])):
            if isinstance(feature, Tensor):
                values = feature
            else:
                feat_values = getattr(feature, "values", None)
                values = feat_values if isinstance(feat_values, Tensor) else None

            if values is None:
                continue

            if values.dim() == 1:
                values = values.unsqueeze(-1)
            elif values.dim() > 2:
                values = values.reshape(values.size(0), -1)

            tensor_list.append(values.float())

        if not tensor_list:
            return None

        device = tensor_list[0].device
        tensor_list = [t.to(device) for t in tensor_list]
        edge_attr = torch.cat(tensor_list, dim=-1)
        return torch.nan_to_num(edge_attr, nan=0.0, posinf=0.0, neginf=0.0)

    def _resolve_strategy(self, strategy: str, table_name: str) -> Tuple[bool, bool]:
        """Map a strategy name to `(with_edge_attr, keep_table)` respecting deletion guards."""
        if strategy == "keep_attributes":
            with_edge_attr, keep_table = True, False
        elif strategy == "keep_table":
            with_edge_attr, keep_table = False, True
        else:  # "default" / "default_combinations"
            with_edge_attr, keep_table = False, False

        if self.cannot_delete[table_name]:
            keep_table, with_edge_attr = True, False

        return with_edge_attr, keep_table

    # Compute per-edge timestamp as the element-wise max across all
    # participating tables that have a 'time_col' (else return None -> static)
    def _compute_edge_time(
        self, table_index_pairs: List[Tuple[str, Tensor]]
    ) -> Optional[Tensor]:
        """Compute edge timestamps from participating `(table_name, row_indices)` pairs."""
        if not self.config.use_edge_time:
            return None

        edge_time: Optional[Tensor] = None
        for table_name, indices in table_index_pairs:
            if table_name not in self.table_times:
                continue
            t = self.table_times[table_name][indices]
            edge_time = t if edge_time is None else torch.maximum(edge_time, t)
        return edge_time

    def _store_edge(
        self,
        edge_type: EdgeType,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        edge_time: Optional[Tensor] = None,
    ) -> None:
        """Sort and store `edge_index` along with optional `edge_attr` and `edge_time`."""
        extra_names: List[str] = []
        extra_tensors: List[Tensor] = []

        if edge_attr is not None:
            extra_names.append("edge_attr")
            extra_tensors.append(edge_attr)
        if edge_time is not None:
            extra_names.append("edge_time")
            extra_tensors.append(edge_time)

        if extra_tensors:
            sorted_edge_index, sorted_extras = sort_edge_index(edge_index, extra_tensors)
            self.data[edge_type].edge_index = sorted_edge_index
            for name, tensor in zip(extra_names, sorted_extras):
                setattr(self.data[edge_type], name, tensor)
        else:
            self.data[edge_type].edge_index = sort_edge_index(edge_index)

    def _create_p2p_edges(
        self,
        fkey_1: Tuple[str, str],
        fkey_2: Tuple[str, str],
        df: pd.DataFrame,
        table_name: str,
        dataset: Dataset,
        with_edge_attr: bool,
    ) -> None:
        """Create bidirectional `p2p` / `rev_p2p` edges between two parent tables."""
        fk_col_1, parent_1 = fkey_1
        fk_col_2, parent_2 = fkey_2

        if parent_1 not in self.db.table_dict or parent_2 not in self.db.table_dict:
            return

        col_1 = df[fk_col_1]
        col_2 = df[fk_col_2]
        mask = (~col_1.isna()) & (~col_2.isna())
        mask_tensor = torch.from_numpy(mask.values)

        idx_1 = torch.from_numpy(col_1[mask].astype(int).values)
        idx_2 = torch.from_numpy(col_2[mask].astype(int).values)

        if not (idx_1 < len(self.db.table_dict[parent_1])).all():
            raise ValueError(
                f"FK '{fk_col_1}' in '{table_name}' out of range for '{parent_1}'."
            )
        if not (idx_2 < len(self.db.table_dict[parent_2])).all():
            raise ValueError(
                f"FK '{fk_col_2}' in '{table_name}' out of range for '{parent_2}'."
            )

        rel = f"p2p_{table_name}_{fk_col_1}_{fk_col_2}"
        rev_rel = f"rev_p2p_{table_name}_{fk_col_1}_{fk_col_2}"

        edge_index_1 = torch.stack([idx_1, idx_2], dim=0)
        edge_index_2 = torch.stack([idx_2, idx_1], dim=0)

        edge_attr = None
        if with_edge_attr:
            tf = dataset.tensor_frame[mask_tensor]
            edge_attr = self._tensor_frame_to_edge_attr(tf)

        # Compute `edge_time` for p2p edges from the bridge/hub row
        # and both parent endpoints, then store both directions via `_store_edge`.
        row_idx = torch.arange(len(df))[mask_tensor]
        edge_time = self._compute_edge_time(
            [(table_name, row_idx), (parent_1, idx_1), (parent_2, idx_2)]
        )

        self._store_edge((parent_1, rel, parent_2), edge_index_1, edge_attr, edge_time)
        self._store_edge((parent_2, rev_rel, parent_1), edge_index_2, edge_attr, edge_time)

    def _add_pkey_fkey_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        table: Table,
        dataset: Dataset,
    ) -> None:
        """Add a standard table node type and its `f2p` / `rev_f2p` edges."""
        self.data[table_name].tf = dataset.tensor_frame
        self.col_stats_dict[table_name] = dataset.col_stats

        # Keep node `.time` so HeteroTemporalEncoder works unchanged.
        if table_name in self.table_times:
            self.data[table_name].time = self.table_times[table_name]

        for fkey_name, pkey_table_name in table.fkey_col_to_pkey_table.items():
            if pkey_table_name not in self.db.table_dict:
                continue

            pkey_index = df[fkey_name]
            mask = ~pkey_index.isna()
            fkey_index = torch.arange(len(pkey_index))[torch.from_numpy(mask.values)]
            pkey_index = torch.from_numpy(pkey_index[mask].astype(int).values)

            if not (pkey_index < len(self.db.table_dict[pkey_table_name])).all():
                raise ValueError(
                    f"FK '{fkey_name}' in '{table_name}' out of range for '{pkey_table_name}'."
                )

            # Attach `edge_time` to standard f2p/rev_f2p edges too so
            # NeighborLoader(time_attr="edge_time") filters ALL temporal edges.
            edge_time = self._compute_edge_time(
                [(table_name, fkey_index), (pkey_table_name, pkey_index)]
            )

            self._store_edge(
                (table_name, f"f2p_{fkey_name}", pkey_table_name),
                torch.stack([fkey_index, pkey_index], dim=0),
                edge_time=edge_time,
            )
            self._store_edge(
                (pkey_table_name, f"rev_f2p_{fkey_name}", table_name),
                torch.stack([pkey_index, fkey_index], dim=0),
                edge_time=edge_time,
            )

    def _process_bridge_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        table: Table,
        dataset: Dataset,
    ) -> None:
        """Process a bridge table (2 FKs)."""
        with_edge_attr, keep_table = self._resolve_strategy(
            self.config.bridge_strategy, table_name
        )

        fkey_1, fkey_2 = list(table.fkey_col_to_pkey_table.items())
        self._create_p2p_edges(fkey_1, fkey_2, df, table_name, dataset, with_edge_attr)

        if keep_table:
            self._add_pkey_fkey_table(df, table_name, table, dataset)

    def _process_hub_table(
        self,
        df: pd.DataFrame,
        table_name: str,
        table: Table,
        dataset: Dataset,
    ) -> None:
        """Process a hub table (3+ FKs)."""
        with_edge_attr, keep_table = self._resolve_strategy(
            self.config.hub_strategy, table_name
        )

        for fkey_1, fkey_2 in itertools.combinations(
            table.fkey_col_to_pkey_table.items(), 2
        ):
            self._create_p2p_edges(fkey_1, fkey_2, df, table_name, dataset, with_edge_attr)

        if keep_table:
            self._add_pkey_fkey_table(df, table_name, table, dataset)

    def build(self) -> Tuple[HeteroData, Dict[str, Dict[str, Dict[StatType, Any]]]]:
        """Build and validate the rewired `HeteroData` graph."""
        self.data = HeteroData()
        self.col_stats_dict = {}

        # Precompute unix timestamps for every table with a `time_col`
        # before processing edges, so table iteration order never matters.
        self.table_times = {
            tname: torch.from_numpy(to_unix_time(tbl.df[tbl.time_col]))
            for tname, tbl in self.db.table_dict.items()
            if tbl.time_col is not None
        }

        # A table cannot be deleted if another table references it via FK or if protected.
        self.cannot_delete = {
            t: (t in self.config.protected_tables) for t in self.db.table_dict
        }
        for table in self.db.table_dict.values():
            for ref_table in table.fkey_col_to_pkey_table.values():
                if ref_table in self.cannot_delete:
                    self.cannot_delete[ref_table] = True

        for table_name, table in self.db.table_dict.items():
            df = table.df
            dataset = self._make_dataset(table_name, table)
            num_fkeys = len(table.fkey_col_to_pkey_table)

            if self.config.process_hub and num_fkeys >= 3:
                self._process_hub_table(df, table_name, table, dataset)
            elif self.config.process_bridge and num_fkeys == 2:
                self._process_bridge_table(df, table_name, table, dataset)
            else:
                self._add_pkey_fkey_table(df, table_name, table, dataset)

        self.data.validate()
        return self.data, self.col_stats_dict


def make_bridge_hub_graph(
    db: Database,
    col_to_stype_dict: Dict[str, Dict[str, stype]],
    config: Optional[BridgeHubConfig] = None,
    text_embedder: Optional[TextEmbedder] = None,
    cache_dir: Optional[str] = None,
    target: Optional[Tuple[str, str]] = None,
) -> Tuple[HeteroData, Dict[str, Dict[str, Dict[StatType, Any]]]]:
    """Construct a heterogeneous PK-FK graph with bridge/hub rewiring."""
    builder = BridgeHubGraphBuilder(
        db=db,
        col_to_stype_dict=col_to_stype_dict,
        config=config,
        text_embedder=text_embedder,
        cache_dir=cache_dir,
        target=target,
    )
    return builder.build()
