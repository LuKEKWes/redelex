"""CLI runner for Bridge & Hub rewiring experiments."""

from typing import Dict

from experiments.bridge_hub.configs import BridgeHubExperimentConfig


def run_experiment(
    exp_config: BridgeHubExperimentConfig,
    epochs: int = 10,
    num_neighbors: int = 32,
    max_steps_per_epoch: int = 2000,
    tabular_model: str = "resnet",
    aggr: str = "mean",
    mlp_norm: str = "batch_norm",
    seed: int = 42,
    cache_dir: str = ".cache",
) -> Dict[str, float]:
    """Train and evaluate on a bridge/hub-rewired graph."""
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
