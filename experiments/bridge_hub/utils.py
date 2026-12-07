"""Utility functions for Bridge & Hub experiments (data loading, loaders, losses, metrics)."""

from typing import Any, Dict, Tuple

from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData
from torch_geometric.loader import NeighborLoader

from experiments.bridge_hub.configs import BridgeHubExperimentConfig
from redelex.data.bridge_hub import BridgeHubConfig
from redelex.tasks import mixins


def get_data_bridge_hub(
    dataset_name: str,
    task_name: str,
    cache_path: str,
    bridge_hub_config: BridgeHubConfig,
    text_embedder_name: str = "glove",
) -> Tuple[Any, HeteroData, Dict[str, Dict[str, Dict[StatType, Any]]]]:
    """Load dataset/task and build a `HeteroData` graph with bridge/hub rewiring."""
    raise NotImplementedError


def prepare_bridge_hub_loaders(
    data: HeteroData,
    task: mixins.BaseTask,
    exp_config: BridgeHubExperimentConfig,
    num_neighbors: int = 32,
    num_workers: int = 0,
) -> Dict[str, NeighborLoader]:
    """Create train, val, and test `NeighborLoader` instances for the rewired graph."""
    raise NotImplementedError
