"""Experiment configurations and hyperparameter grids for Virtual Node ablations.

Defines preset configurations for testing:
- Baselines without virtual nodes.
- Virtual node topologies (single global VN, multi-VN clique/ring, per-table schema-graph VNs).
- Connectivity patterns between database entities and VNs.
- Message passing schemes (synchronous `VN` vs. asynchronous heterogeneous `VN_G`)
  and local base convolutions (isotropic `SAGEConv` vs. anisotropic `ResGatedGraphConv`).
"""

from dataclasses import dataclass
from typing import Literal, Optional

from redelex.data.virtual_nodes import VirtualNodeConfig


@dataclass
class VNExperimentConfig:
    """Top-level configuration for a Virtual Node RDL experiment run."""

    dataset_name: str
    task_name: str
    vn_config: Optional[VirtualNodeConfig] = None
    vn_application: Literal["none", "static", "batch_transform"] = "batch_transform"
    conv_type: Literal["sage", "gated", "gat"] = "gated"
    vn_scheme: Literal["vn", "vn_g"] = "vn_g"
    channels: int = 128
    num_layers: int = 2
    batch_size: int = 512
    lr: float = 1e-3
