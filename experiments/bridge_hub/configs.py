"""Experiment configurations for Bridge & Hub graph rewiring ablations."""

from dataclasses import dataclass, field
from typing import Literal

from redelex.data.bridge_hub import BridgeHubConfig


@dataclass
class BridgeHubExperimentConfig:
    """Top-level configuration for a Bridge/Hub RDL experiment run."""

    dataset_name: str
    task_name: str
    bridge_hub_config: BridgeHubConfig = field(default_factory=BridgeHubConfig)
    model_type: Literal["sage", "sage_edge_attr"] = "sage_edge_attr"
    channels: int = 128
    num_layers: int = 2
    batch_size: int = 512
    lr: float = 1e-3
