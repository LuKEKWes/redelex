"""
Experiment configurations for GNN testing with VNs
"""

from dataclasses import dataclass
from typing import Literal, Optional

from redelex.data.virtual_nodes import VirtualNodeConfig
from redelex.nn.layers import ModelVNConfig


@dataclass
class VNExperimentConfig:
    """Top-level configuration for a Virtual Node RDL experiment run."""

    dataset_name: str
    task_name: str
    vn_config: Optional[VirtualNodeConfig] = None
    model_vn_config: Optional[ModelVNConfig] = None
    # "none": No VNs
    # "static": Static injection of VNs into the whole graph
    # "batch_transform": Static injection into batches
    # "model_learnable": Dynamic adding VNs into model layers
    vn_application: Literal["none", "static", "batch_transform", "model_learnable"] = "batch_transform"
    conv_type: Literal["sage", "gated", "gat"] = "gated"
    vn_scheme: Literal["vn", "vn_g"] = "vn_g"
    channels: int = 128
    num_layers: int = 2
    batch_size: int = 512
    lr: float = 1e-3
