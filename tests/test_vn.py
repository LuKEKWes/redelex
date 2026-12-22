"""Unit tests for Virtual Node graph construction, batch transforms, and VN/VN_G layers.
- Topological validation of `HeteroData` after adding VNs globaly or per table
- Correct injection of VN subrgaph during `NeighborLoader` via `AddVirtualNodesTransform`
"""

import pytest
import torch
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv

from experiments.virtual_nodes.configs import VNExperimentConfig
from experiments.virtual_nodes.models import VNModel
from experiments.virtual_nodes.utils import prepare_vn_data_and_loaders
from redelex.data.virtual_nodes import (
    VirtualNodeConfig,
    add_virtual_nodes_to_data,
    build_intra_vn_edges,
)
from redelex.nn.layers.vn_conv import HeteroVNConv
from redelex.nn.models.hetero_gnn import HeteroVNGNN
from redelex.transforms.virtual_node import AddVirtualNodesTransform

from .helpers import N_USERS, N_VISITS, UserTemporalBinaryTask


def test_add_single_global_vn(hetero_graph):
    """
    One global node, connected to all nodes in original data
    """
    data, col_stats_dict = hetero_graph
    config = VirtualNodeConfig(
        scope="global", num_vns_per_scope=1, vn_graph_type="none", node_connectivity="all"
    )

    data, col_stats_dict = add_virtual_nodes_to_data(data, config, col_stats_dict)

    assert "VN" in data.node_types
    assert data["VN"].tf.num_rows == 1
    assert "VN" in col_stats_dict

    assert data["users", "n2VN", "VN"].edge_index.shape == (2, N_USERS)
    assert data["VN", "VN2n", "users"].edge_index.shape == (2, N_USERS)
    assert data["visits", "n2VN", "VN"].edge_index.shape == (2, N_VISITS)
    assert data["VN", "VN2n", "visits"].edge_index.shape == (2, N_VISITS)

    data.validate()


def test_add_per_table_schema_vn(hetero_graph):
    """
    Per table VNs test, connected according to PK-FK schema
    """
    data, col_stats_dict = hetero_graph
    K = 2
    config = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=K,
        vn_graph_type="schema",
        node_connectivity="all",
    )

    data, col_stats_dict = add_virtual_nodes_to_data(data, config, col_stats_dict)

    assert "VN_users" in data.node_types
    assert "VN_visits" in data.node_types
    assert data["VN_users"].tf.num_rows == K
    assert data["VN_visits"].tf.num_rows == K

    # All-to-all connections within scope
    assert data["users", "n2VN", "VN_users"].edge_index.shape == (2, N_USERS * K)
    assert data["visits", "n2VN", "VN_visits"].edge_index.shape == (2, N_VISITS * K)

    # Schema edges between VN_visits and VN_users
    assert data["VN_visits", "VN_f2p_FK_users", "VN_users"].edge_index.shape == (
        2,
        K * K,
    )
    assert data["VN_users", "VN_rev_f2p_FK_users", "VN_visits"].edge_index.shape == (
        2,
        K * K,
    )

    data.validate()


def test_add_multi_vn_partition_and_complete(hetero_graph):
    """
    More VNs (4) with partitioned node connectivity and complete intra-VN connectivity
    """
    data, col_stats_dict = hetero_graph
    K = 4
    config = VirtualNodeConfig(
        scope="global",
        num_vns_per_scope=K,
        vn_graph_type="complete",
        node_connectivity="partition",
    )

    data, col_stats_dict = add_virtual_nodes_to_data(data, config, col_stats_dict)

    # Partition connectivity test
    u2vn = data["users", "n2VN", "VN"].edge_index
    assert u2vn.shape == (2, N_USERS)
    assert set(u2vn[1].tolist()) == {0, 1, 2, 3}

    # Complete graph of K=4 VNs has K * (K - 1) = 12 directed edges
    vn2vn = data["VN", "VN2VN", "VN"].edge_index
    assert vn2vn.shape == (2, K * (K - 1))

    data.validate()


def test_build_intra_vn_edges_modes():
    """
    Test of helper func build_intra_vn_edges for complete, K<=1, and invalid modes
    """
    # K = 4 -> 12 directed edges; K = 1 -> 0 edges
    assert build_intra_vn_edges(4, "complete").shape == (2, 12)
    assert build_intra_vn_edges(1, "complete").shape == (2, 0)

    # "ring" and unknown modes must raise ValueError
    with pytest.raises(ValueError, match="not recognized"):
        build_intra_vn_edges(4, "ring")
    with pytest.raises(ValueError, match="not recognized"):
        build_intra_vn_edges(5, "bogos_binted")


def test_adaptive_vn_count_strategies(hetero_graph):
    """Verify ratio, log, and sqrt adaptive VN counts with asymmetric K_src != K_dst."""
    data, col_stats_dict = hetero_graph

    # ratio with nodes_per_vn=20: users (20) -> K=1, visits (30) -> K=2
    cfg_ratio = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=4,
        vn_count_strategy="ratio",
        nodes_per_vn=20,
        vn_graph_type="complete",
        node_connectivity="all",
    )
    d_ratio, _ = add_virtual_nodes_to_data(data.clone(), cfg_ratio, dict(col_stats_dict))
    assert d_ratio["VN_users"].tf.num_rows == 1
    assert d_ratio["VN_visits"].tf.num_rows == 2
    assert ("VN_users", "VN2VN", "VN_users") not in d_ratio.edge_types
    assert d_ratio["VN_visits", "VN2VN", "VN_visits"].edge_index.shape == (2, 2)
    assert d_ratio["VN_visits", "VN2VN_VN_visits_VN_users", "VN_users"].edge_index.shape == (
        2,
        2 * 1,
    )
    d_ratio.validate()

    # sqrt with nodes_per_vn=20: users (20) -> ceil(sqrt(1))=1, visits (30) -> ceil(sqrt(1.5))=2
    cfg_sqrt = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=4,
        vn_count_strategy="sqrt",
        nodes_per_vn=20,
        vn_graph_type="schema",
    )
    d_sqrt, _ = add_virtual_nodes_to_data(data.clone(), cfg_sqrt)
    assert d_sqrt["VN_users"].tf.num_rows == 1
    assert d_sqrt["VN_visits"].tf.num_rows == 2
    assert d_sqrt["VN_visits", "VN_f2p_FK_users", "VN_users"].edge_index.shape == (2, 2)
    d_sqrt.validate()

    # log capped by K_max=3: floor(log2(20))=4 -> capped at 3
    cfg_log = VirtualNodeConfig(
        scope="global",
        num_vns_per_scope=3,
        vn_count_strategy="log",
        vn_graph_type="none",
    )
    d_log, _ = add_virtual_nodes_to_data(data.clone(), cfg_log)
    assert d_log["VN"].tf.num_rows == 3
    d_log.validate()


def test_adaptive_vn_asymmetric_batch_transform_no_leakage(hetero_graph):
    """Verify repeat_edges_for_batches isolates subgraphs when K_src != K_dst."""
    data, _ = hetero_graph
    B = 4
    # Force asymmetric K: users -> 1 VN, visits -> 3 VNs
    node_counts = {"users": 20, "visits": 60}
    config = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=4,
        vn_count_strategy="ratio",
        nodes_per_vn=20,
        vn_graph_type="schema",
        node_connectivity="all",
    )
    loader = NeighborLoader(
        data,
        num_neighbors=[2, 2],
        input_nodes="users",
        input_time=data["users"].time,
        time_attr="time",
        batch_size=B,
        transform=AddVirtualNodesTransform(config, node_counts=node_counts),
    )

    batch = next(iter(loader))
    assert batch["VN_users"].tf.num_rows == B * 1
    assert batch["VN_visits"].tf.num_rows == B * 3
    assert batch["VN_visits", "VN_f2p_FK_users", "VN_users"].edge_index.shape == (
        2,
        B * 3 * 1,
    )

    # Every asymmetric inter-VN edge must stay strictly inside the same subgraph b
    vn_src, vn_dst = batch["VN_visits", "VN_f2p_FK_users", "VN_users"].edge_index
    assert torch.equal(batch["VN_visits"].batch[vn_src], batch["VN_users"].batch[vn_dst])

    # Every node-to-VN edge must stay strictly inside the same subgraph b
    v2vn_src, v2vn_dst = batch["visits", "n2VN", "VN_visits"].edge_index
    assert torch.equal(batch["visits"].batch[v2vn_src], batch["VN_visits"].batch[v2vn_dst])

    batch.validate()


def test_virtual_node_transform_with_loader(hetero_graph):
    """Test that AddVirtualNodesTransform injects VNs into every sampled batch."""
    data, _ = hetero_graph
    K = 2
    B = 4
    config = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=K,
        vn_graph_type="schema",
        node_connectivity="all",
    )

    loader = NeighborLoader(
        data,
        num_neighbors=[2, 2],
        input_nodes="users",
        input_time=data["users"].time,
        time_attr="time",
        batch_size=B,
        transform=AddVirtualNodesTransform(config),
    )

    batch = next(iter(loader))

    # Original graph remains the same, batch has B * K VNs per table
    assert "VN_users" not in data.node_types
    assert "VN_users" in batch.node_types
    assert "VN_visits" in batch.node_types
    assert batch["VN_users"].tf.num_rows == B * K
    assert batch["VN_visits"].tf.num_rows == B * K
    assert batch["VN_users"].batch.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]

    # Chek edge counts
    sampled_users = batch["users"].tf.num_rows
    sampled_visits = batch["visits"].tf.num_rows
    assert batch["users", "n2VN", "VN_users"].edge_index.shape == (2, sampled_users * K)
    assert batch["visits", "n2VN", "VN_visits"].edge_index.shape == (
        2,
        sampled_visits * K,
    )
    assert batch["VN_visits", "VN_f2p_FK_users", "VN_users"].edge_index.shape == (
        2,
        B * K * K,
    )

    # Check for cross-subgraph temporal leakage
    # Every edge from normal node to VN must stay in same batch b
    u2vn_src, u2vn_dst = batch["users", "n2VN", "VN_users"].edge_index
    assert torch.equal(batch["users"].batch[u2vn_src], batch["VN_users"].batch[u2vn_dst])

    # Every edge between two VNs must stay in same batch b
    vn_src, vn_dst = batch["VN_visits", "VN_f2p_FK_users", "VN_users"].edge_index
    assert torch.equal(batch["VN_visits"].batch[vn_src], batch["VN_users"].batch[vn_dst])

    batch.validate()


def test_hetero_vn_conv_schemes(hetero_graph):
    """Test HeteroVNConv for both synchronous ('vn') and asynchronous ('vn_g') schemes."""
    data, _ = hetero_graph
    K = 2
    config = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=K,
        vn_graph_type="schema",
        node_connectivity="all",
    )
    data, _ = add_virtual_nodes_to_data(data, config)

    channels = 16
    x_dict = {nt: torch.randn(data[nt].tf.num_rows, channels) for nt in data.node_types}

    # Build HeteroVNConv layer with same weigths for vn and vn_g
    torch.manual_seed(42)
    conv_vn = {et: SAGEConv((channels, channels), channels) for et in data.edge_types}
    layer_vn = HeteroVNConv(conv_vn, scheme="vn", aggr="sum")

    torch.manual_seed(42)
    conv_vng = {et: SAGEConv((channels, channels), channels) for et in data.edge_types}
    layer_vng = HeteroVNConv(conv_vng, scheme="vn_g", aggr="sum")

    out_vn = layer_vn(x_dict, data.edge_index_dict)
    out_vng = layer_vng(x_dict, data.edge_index_dict)

    # Both schemes should preserve node types and tensor shapes
    assert set(out_vn.keys()) == set(data.node_types)
    assert set(out_vng.keys()) == set(data.node_types)
    for nt in data.node_types:
        assert out_vn[nt].shape == (data[nt].tf.num_rows, channels)
        assert out_vng[nt].shape == (data[nt].tf.num_rows, channels)

    # vn_g should produce different outputs in 1 layer than vn
    assert not torch.allclose(out_vn["users"], out_vng["users"])
    assert not torch.allclose(out_vn["VN_users"], out_vng["VN_users"])

    # Invalid scheme should raise ValueError
    layer_bad = HeteroVNConv(conv_vn, scheme="bogos_binted")
    with pytest.raises(ValueError, match="Unknown scheme"):
        layer_bad(x_dict, data.edge_index_dict)


@pytest.mark.parametrize("conv_type", ["sage", "gated", "gat"])
@pytest.mark.parametrize("vn_scheme", ["vn", "vn_g"])
def test_hetero_vn_gnn_forward(hetero_graph, conv_type, vn_scheme):
    """Test forward pass of HeteroVNGNN for both 'VN' and 'vn_g' schemes."""
    data, _ = hetero_graph
    K = 2
    config = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=K,
        vn_graph_type="schema",
        node_connectivity="all",
    )
    data, _ = add_virtual_nodes_to_data(data, config)

    channels = 16
    x_dict = {
        nt: torch.randn(data[nt].tf.num_rows, channels, requires_grad=True)
        for nt in data.node_types
    }

    num_layers = 2
    model = HeteroVNGNN(
        node_types=data.node_types,
        edge_types=data.edge_types,
        channels=channels,
        num_layers=num_layers,
        conv_type=conv_type,
        vn_scheme=vn_scheme,
        with_norm=True,
        with_residuals=True,
    )

    out_dict = model(x_dict, data.edge_index_dict)

    assert set(out_dict.keys()) == set(data.node_types)
    for nt in data.node_types:
        assert out_dict[nt].shape == (data[nt].tf.num_rows, channels)

    # Verify backward pass
    loss = out_dict["users"].sum()
    loss.backward()
    assert x_dict["users"].grad is not None
    assert x_dict["visits"].grad is not None


@pytest.mark.parametrize("vn_application", ["none", "static", "batch_transform"])
def test_vn_model_and_loaders_end_to_end(hetero_graph, synthetic_dataset, vn_application):
    """End-to-end test of prepare_vn_data_and_loaders and VNModel on a temporal taks"""
    data, col_stats_dict = hetero_graph
    task = UserTemporalBinaryTask(synthetic_dataset)

    vn_config = VirtualNodeConfig(
        scope="per_table",
        num_vns_per_scope=2,
        vn_graph_type="schema",
        node_connectivity="all",
    )
    exp_config = VNExperimentConfig(
        dataset_name="synthetic",
        task_name="user-temporal-binary",
        vn_config=vn_config,
        vn_application=vn_application,
        conv_type="gated",
        vn_scheme="vn_g",
        channels=16,
        num_layers=2,
        batch_size=4,
    )

    model_data, model_col_stats, loader_dict = prepare_vn_data_and_loaders(
        data=data,
        task=task,
        col_stats_dict=col_stats_dict,
        exp_config=exp_config,
        num_neighbors=4,
    )

    model = VNModel(
        data=model_data,
        col_stats_dict=model_col_stats,
        num_layers=exp_config.num_layers,
        channels=exp_config.channels,
        out_channels=1,
        tabular_model="linear",
        conv_type=exp_config.conv_type,
        vn_scheme=exp_config.vn_scheme,
        norm="layer_norm",
    )

    batch = next(iter(loader_dict["train"]))
    pred = model(batch, task.entity_table)

    expected_bacth_size = batch[task.entity_table].batch_size
    assert pred.shape == (expected_bacth_size, 1)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        pred.view(-1), batch[task.entity_table].y.float()
    )
    loss.backward()
