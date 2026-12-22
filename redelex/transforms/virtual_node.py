"""PyG transform for injecting Virtual Nodes into a sampled `HeteroData` mini-batch.
- Runs after NeighborLoader sampling so VNs never pollute local k-hop sampling
- Ensures per-subgraph isolation (no temporal or cross-subgraph leakage)
- Supports fixed and adaptive VN counts K_T per scope
"""

from typing import Dict, Optional

from torch_geometric.data import HeteroData
from torch_geometric.transforms import BaseTransform

from redelex.data.virtual_nodes import VirtualNodeConfig, add_virtual_nodes_to_data


class AddVirtualNodesTransform(BaseTransform):
    """Attach virtual nodes and their edges to a `HeteroData` graph or sampled batch."""

    def __init__(
        self,
        config: VirtualNodeConfig,
        node_counts: Optional[Dict[str, int]] = None,
    ):
        super().__init__()
        self.config = config
        self.node_counts = node_counts

    def forward(self, batch: HeteroData) -> HeteroData:
        batch, _ = add_virtual_nodes_to_data(
            batch, self.config, node_counts=self.node_counts
        )
        return batch
