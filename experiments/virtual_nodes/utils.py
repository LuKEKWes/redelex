"""
Utility functions for experiments
- mostly a copy of experiments/original/utils.py
"""

import os
import copy
from typing import Any, Dict, Optional, Tuple

import json

from pathlib import Path

from functools import lru_cache
import relbench

import torch
from torch.nn import BCEWithLogitsLoss, L1Loss, CrossEntropyLoss

from torch_frame import stype
from torch_frame.data import StatType

from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader
from torch_geometric.transforms import Compose

from relbench.modeling.graph import get_node_train_table_input
from relbench.base import Database, BaseTask as RelbenchTask, TaskType

from redelex.data import (
    TextEmbedder,
    GloveTextEmbedder,
    PotionTextEmbedder,
    guess_schema,
    make_pkey_fkey_graph,
    add_virtual_nodes_to_data
)
from redelex.datasets import DBDataset, get_dataset
from redelex.db import RemoteDBInterface, RelbenchDBInterface, DBSchema
from redelex.tasks import mixins, get_task
from redelex.tasks.utils import is_temporal_task
from redelex.transforms import AddVirtualNodesTransform
from redelex.utils.datetime import convert_timedelta
from redelex.utils.merge import merge_tf
from experiments.virtual_nodes.configs import VNExperimentConfig

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

@lru_cache(maxsize=8)
def load_dataset_and_task(dataset_name: str, task_name: str):
    """Load dataset and task from either ReDeLEx CTU registry or RelBench 3.0 (HuggingFace)."""
    if dataset_name.startswith("rel-"):
        dataset = relbench.load_dataset(dataset_name)
        task = dataset.load_task(task_name)
        return dataset, task
    return get_dataset(dataset_name), get_task(dataset_name, task_name)


def get_text_embedder(
    embedder_name: str, device: Optional[torch.device] = None
) -> TextEmbedder:
    if embedder_name == "glove":
        return GloveTextEmbedder(device=device)
    elif embedder_name == "potion":
        return PotionTextEmbedder(device=device)
    else:
        raise ValueError(f"Text embedder {embedder_name} is not supported")


def get_attribute_schema(
    schema_cache_path: str,
    db: Database,
    db_schema: Optional[DBSchema] = None,
    task: Optional[mixins.BaseTask] = None,
) -> Dict[str, Dict[str, stype]]:
    try:
        with open(schema_cache_path, "r") as f:
            attribute_schema = json.load(f)
        for tname, table_attribute_schema in attribute_schema.items():
            for col, stype_str in table_attribute_schema.items():
                if isinstance(stype_str, str):
                    table_attribute_schema[col] = stype(stype_str)
    except FileNotFoundError:
        if db_schema is not None:
            attribute_schema = guess_schema(db, db_schema, task=task)
        else:
            attribute_schema = guess_schema(db, task=task)

        # Atomic write for attribute_schema.json
        Path(schema_cache_path).parent.mkdir(parents=True, exist_ok=True)
        tmp_path = f"{schema_cache_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(attribute_schema, f, indent=2, default=str)
        os.replace(tmp_path, schema_cache_path)

    return attribute_schema


def get_cache_path(dataset_name: str, task_name: str, cache_dir: str):
    _, task = load_dataset_and_task(dataset_name, task_name)
    if isinstance(task, mixins.ModifyDBTaskMixin):
        return Path(f"{cache_dir}/{dataset_name}/{task_name}")

    elif isinstance(task, (RelbenchTask, mixins.BaseTask)):
        return Path(f"{cache_dir}/{dataset_name}")

    else:
        raise ValueError(f"Task type {type(task)} is unsupported")

def accuracy(y_true, y_pred):
    if y_pred.ndim == 1:
        return float(accuracy_score(y_true, y_pred >= 0.5))
    return float(accuracy_score(y_true, y_pred.argmax(axis=-1)))


def f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred >= 0.5, zero_division=0))


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred.argmax(axis=-1), average="macro", zero_division=0))


def micro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred.argmax(axis=-1), average="micro", zero_division=0))


def roc_auc(y_true, y_pred):
    return float(roc_auc_score(y_true, y_pred))


def average_precision(y_true, y_pred):
    return float(average_precision_score(y_true, y_pred))


def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))


def mse(y_true, y_pred):
    return float(mean_squared_error(y_true, y_pred))


def r2(y_true, y_pred):
    return float(r2_score(y_true, y_pred))


def get_metrics(dataset_name: str, task_name: str):
    _, task = load_dataset_and_task(dataset_name, task_name)

    if task.task_type == TaskType.REGRESSION:
        return [mae, mse, r2]
    elif task.task_type == TaskType.BINARY_CLASSIFICATION:
        return [accuracy, average_precision, f1, roc_auc]
    elif task.task_type == TaskType.MULTICLASS_CLASSIFICATION:
        return [accuracy, macro_f1, micro_f1]
    else:
        raise ValueError(f"Task type {task.task_type} is unsupported")


def get_tune_metric(dataset_name: str, task_name: str):
    _, task = load_dataset_and_task(dataset_name, task_name)

    if task.task_type == TaskType.BINARY_CLASSIFICATION:
        return "roc_auc", True

    elif task.task_type == TaskType.REGRESSION:
        return "mae", False

    elif task.task_type == TaskType.MULTICLASS_CLASSIFICATION:
        return "macro_f1", True
    else:
        raise ValueError(f"Task type {task.task_type} is unsupported")


def get_loss(dataset_name: str, task_name: str):
    _, task = load_dataset_and_task(dataset_name, task_name)

    if task.task_type == TaskType.BINARY_CLASSIFICATION:
        return BCEWithLogitsLoss(), 1

    elif task.task_type == TaskType.REGRESSION:
        return L1Loss(), 1

    elif task.task_type == TaskType.MULTICLASS_CLASSIFICATION:
        num_classes = getattr(task, "num_classes", None) or len(task.stats[StatType.COUNT][0])
        return CrossEntropyLoss(), num_classes

    else:
        raise ValueError(f"Task type {task.task_type} is unsupported")


def get_data(
    dataset_name: str,
    task_name: str,
    cache_path: str,
    entity_table_only: bool = False,
    aggregate_neighbors: bool = False,
    text_embedder_name: str = "glove",
):
    dataset, task = load_dataset_and_task(dataset_name, task_name)
    if isinstance(task, mixins.ModifyDBTaskMixin):
        db = task.make_modified_db(inplace=False)
    elif hasattr(task, "get_db"):
        db = task.get_db(upto_test_timestamp=False)
    else:
        db = dataset.get_db(upto_test_timestamp=False)

    convert_timedelta(db)
    schema_path = Path(f"{cache_path}/attribute_schema.json")
    if schema_path.exists():
        attribute_schema = get_attribute_schema(str(schema_path), db)
    else:
        db_interface = (
            RemoteDBInterface(dataset.remote_url)
            if isinstance(dataset, DBDataset)
            else RelbenchDBInterface(dataset)
        )
        db_interface.connect()
        attribute_schema = get_attribute_schema(
            str(schema_path), db, db_schema=db_interface.get_schema()
        )
        db_interface.close()

    # Skip loading GloveTextEmbedder when materialized/*.pt is already cached
    materialized_dir = Path(f"{cache_path}/materialized")
    all_cached = all(
        (materialized_dir / f"{tname}.pt").exists() for tname in db.table_dict
    )
    if all_cached:
        def _unused_embedder(_):
            raise RuntimeError("Text embedder should not be called when cache exists.")
        text_embedder = _unused_embedder
    else:
        text_embedder = get_text_embedder(text_embedder_name)

    data, col_stats_dict = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=attribute_schema,
        text_embedder=text_embedder,
        cache_dir=str(materialized_dir),
    )

    if entity_table_only and aggregate_neighbors:
        edge_dict = data.collect("edge_index")
        node_tf = data[task.entity_table].tf
        for (src, edge_name, dst), edge_index in edge_dict.items():
            if (
                src == task.entity_table
                and edge_index[0].unique(return_counts=True)[1].max() == 1
            ):
                prefix = f"{edge_name}_"
                node_tf = merge_tf(
                    left_tf=node_tf,
                    right_tf=data[dst].tf,
                    left_idx=edge_index[0],
                    right_idx=edge_index[1],
                    right_prefix=prefix,
                )
                col_stats_dict[task.entity_table].update(
                    {f"{prefix}{k}": v for k, v in col_stats_dict[dst].items()}
                )
        data[task.entity_table].tf = node_tf

    if entity_table_only:
        return (
            task,
            HeteroData({task.entity_table: data[task.entity_table]}),
            {task.entity_table: col_stats_dict[task.entity_table]},
        )

    return task, data, col_stats_dict


def prepare_vn_data_and_loaders(
    data: HeteroData,
    task: mixins.BaseTask,
    col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]],
    exp_config: VNExperimentConfig,
    num_neighbors: int = 32,
    num_workers: int = 0,
    disjoint: bool = True
) -> Tuple[
    HeteroData,
    Dict[str, Dict[str, Dict[StatType, Any]]],
    Dict[str, NeighborLoader],
]:
    """Prepare HeteroData. col_stats_dict and train/val/test NeighborLoaders"""
    is_temporal = is_temporal_task(task)

    # No VNs or model-level VNs (model-level doesnt transform data)
    if exp_config.vn_application in ("none", "model_learnable"):
        loader_data = data
        model_data = data
        model_col_stats = col_stats_dict
        vn_transform = None

    # Inject VNs into graph before sampling
    elif exp_config.vn_application == "static":
        loader_data, model_col_stats = add_virtual_nodes_to_data(
            copy.copy(data), exp_config.vn_config, copy.deepcopy(col_stats_dict)
        )
        model_data = loader_data
        vn_transform = None

    # Inject VNs per batch
    elif exp_config.vn_application == "batch_transform":
        loader_data = data # keeping loader_data clean -> injecting VNs into batches
        model_data, model_col_stats = add_virtual_nodes_to_data(
            copy.copy(data), exp_config.vn_config, copy.deepcopy(col_stats_dict)
        )
        node_counts = {nt: data[nt].tf.num_rows for nt in data.node_types}
        vn_transform = AddVirtualNodesTransform(exp_config.vn_config, node_counts=node_counts)

    else:
        raise ValueError(f"Unknown vn_application: {exp_config.vn_application}")

    loader_dict: Dict[str, NeighborLoader] = {}
    for split in ["train", "val", "test"]:
        table = task.get_table(split, mask_input_cols=False)
        table_input = get_node_train_table_input(table=table, task=task)

        if vn_transform is not None and table_input.transform is not None:
            transform = Compose([table_input.transform, vn_transform])
        elif vn_transform is not None:
            transform = vn_transform
        else:
            transform = table_input.transform

        loader_dict[split] = NeighborLoader(
            loader_data,
            num_neighbors=[
                int(num_neighbors / 2**i) for i in range(exp_config.num_layers)
            ],
            time_attr="time" if is_temporal else None,
            input_nodes=table_input.nodes,
            input_time=table_input.time if is_temporal else None,
            disjoint= True if is_temporal else disjoint,
            transform=transform,
            batch_size=exp_config.batch_size,
            temporal_strategy="uniform",
            shuffle=split == "train",
            num_workers=num_workers,
            persistent_workers=num_workers > 0
        )

    return model_data, model_col_stats, loader_dict


