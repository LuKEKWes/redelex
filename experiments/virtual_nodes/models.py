"""End-to-end RDL model"""

from typing import Any, Dict, Literal, Optional

import torch
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder
from torch import Tensor
from torch_frame.data.stats import StatType
from torch_frame.nn import ResNet
from torch_geometric.data import HeteroData
from torch_geometric.nn import MLP
from torch_geometric.typing import NodeType
from torch_frame import NAStrategy, stype
from torch_frame.nn.encoder import (
    EmbeddingEncoder,
    LinearEmbeddingEncoder,
    LinearEncoder,
    MultiCategoricalEmbeddingEncoder,
    TimestampEncoder,
)

from redelex.nn.encoders import LinearRowEncoder
from redelex.nn.models import HeteroVNGNN
from redelex.nn.layers import ModelVNConfig

class VNModel(torch.nn.Module):
    """Full RDL architecture using HeteroVNGNN"""
    def __init__(
        self, 
        data:HeteroData, 
        col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]], 
        num_layers: int, 
        channels: int,
        out_channels: int,
        tabular_model: Literal["resnet", "linear"] = "resnet",
        conv_type: Literal["sage", "gated", "gat"] = "gated",
        vn_scheme: Literal["vn", "vn_g"] = "vn_g",
        aggr: str = "mean",
        norm: str = "batch_norm",
        with_norm: bool = True,
        with_residuals: bool = True,
        model_vn_config: Optional[ModelVNConfig] = None,
        dropout: float = 0.0
    ): 
        super().__init__()
        self.dropout = torch.nn.Dropout(dropout)

        def get_tabular_model(tabular_model: str):
            if tabular_model == "resnet":
                return ResNet, {
                    "channels": channels,
                    "num_layers": 4,
                }
            elif tabular_model == "linear":
                return LinearRowEncoder, {"channels": channels}
            else:
                raise ValueError(f"Unknown tabular_model: {tabular_model}")
            
        encoder_cls, encoder_kwargs = get_tabular_model(tabular_model)

        # NaN values to column mean (0 after standardization)
        # prevent NaN gradients during backprop
        default_stype_encoder_cls_kwargs = {
            stype.categorical: (EmbeddingEncoder, {}),
            stype.numerical: (LinearEncoder, {"na_strategy": NAStrategy.MEAN}),
            stype.multicategorical: (MultiCategoricalEmbeddingEncoder, {}),
            stype.embedding: (LinearEmbeddingEncoder, {}),
            stype.timestamp: (TimestampEncoder, {}),
        }

        self.encoder = HeteroEncoder(
            channels=channels,
            node_to_col_names_dict={
                node_type: data[node_type].tf.col_names_dict
                for node_type in data.node_types
            },
            node_to_col_stats=col_stats_dict,
            torch_frame_model_cls=encoder_cls,
            torch_frame_model_kwargs=encoder_kwargs,
            default_stype_encoder_cls_kwargs=default_stype_encoder_cls_kwargs,
        )

        self.temporal_encoder = HeteroTemporalEncoder(
            node_types=[
                node_type for node_type in data.node_types if "time" in data[node_type]
            ],
            channels=channels,
        )

        node_counts = {nt: data[nt].tf.num_rows for nt in data.node_types}

        # My new GNN model instead of graphSAGE
        self.gnn = HeteroVNGNN(
            node_types=data.node_types,
            edge_types=data.edge_types,
            channels=channels,
            num_layers=num_layers,
            conv_type=conv_type,
            vn_scheme=vn_scheme,
            aggr=aggr,
            with_norm=with_norm,
            with_residuals=with_residuals,
            model_vn_config=model_vn_config,
            node_counts=node_counts,
            dropout=dropout,
        )

        self.head = MLP(
            channels,
            out_channels=out_channels,
            norm=norm,
            num_layers=1,
            dropout=dropout
        )

        self.reset_parameters()

    def reset_parameters(self):
        self.encoder.reset_parameters()
        self.temporal_encoder.reset_parameters()
        self.gnn.reset_parameters()
        self.head.reset_parameters()

    def forward(
        self,
        batch: HeteroData,
        entity_table: NodeType
    ) -> Tensor:
        x_dict = self.encoder(batch.tf_dict)

        if hasattr(batch[entity_table], "seed_time"):
            seed_time = batch[entity_table].seed_time
            rel_time_dict = self.temporal_encoder(
                seed_time, batch.time_dict, batch.batch_dict
            )

            for node_type, rel_time in rel_time_dict.items():
                x_dict[node_type] = x_dict[node_type] + rel_time

        x_dict = self.gnn(
            x_dict,
            batch.edge_index_dict,
            batch.num_sampled_nodes_dict,
            batch.num_sampled_edges_dict,
            batch_dict=batch.batch_dict
        )

        if hasattr(batch[entity_table], "seed_time"):
            return self.head(x_dict[entity_table][: seed_time.size(0)])

        if hasattr(batch[entity_table], "batch_size"):
            return self.head(x_dict[entity_table][: batch[entity_table].batch_size])

        return self.head(x_dict[entity_table])
