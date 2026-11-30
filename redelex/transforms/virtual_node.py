"""PyG transform for injecting Virtual Nodes into a `HeteroData` graph or mini-batch.
-Solve neighbor-sampling problem with VNs
-Add VNs statically or dynamically per batch
-Ensures that VNs subgraph is always present without polluting neighbor sampeling o having temporal leakage
"""

from torch_geometric.data import HeteroData
from torch_geometric.transforms import BaseTransform

from redelex.data.virtual_nodes import VirtualNodeConfig, add_virtual_nodes_to_data


class AddVirtualNodesTransform(BaseTransform):
    """Attach virtual nodes and their edges to a `HeteroData` graph or sampled batch."""

    def __init__(self, config: VirtualNodeConfig):
        super().__init__()
        self.config = config

    def forward(self, batch: HeteroData) -> HeteroData:
        batch, _ = add_virtual_nodes_to_data(batch, self.config)
        return batch
