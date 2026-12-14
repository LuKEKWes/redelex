"""Unit tests for model-level learnable Virtual Nodes (HeteroVNModule)."""

import pytest
import torch

from experiments.virtual_nodes.configs import VNExperimentConfig
from experiments.virtual_nodes.models import VNModel
from experiments.virtual_nodes.utils import prepare_vn_data_and_loaders
from redelex.nn.layers import HeteroVNModule, ModelVNConfig
from redelex.nn.models import HeteroVNGNN

from .helpers import UserTemporalBinaryTask


def test_compute_num_vns_strategies():
    """Verify fixed, ratio, log, and sqrt VN count strategies with clamping."""
    node_types = ["users", "visits", "logs"]
    node_counts = {"users": 50, "visits": 250, "logs": 10000}

    # fixed: ignores node_counts
    mod_fixed = HeteroVNModule(
        node_types,
        channels=16,
        config=ModelVNConfig(scope="per_table", num_vns=4, vn_count_strategy="fixed"),
        node_counts=node_counts,
    )
    assert mod_fixed.num_vns_per_key == {"users": 4, "visits": 4, "logs": 4}

    # ratio: ceil(N_T / nodes_per_vn), capped by num_vns
    mod_ratio = HeteroVNModule(
        node_types,
        channels=16,
        config=ModelVNConfig(
            scope="per_table", num_vns=4, vn_count_strategy="ratio", nodes_per_vn=100
        ),
        node_counts=node_counts,
    )
    assert mod_ratio.num_vns_per_key == {"users": 1, "visits": 3, "logs": 4}

    # log: floor(log2(N_T)), clamped to [1, num_vns]
    mod_log = HeteroVNModule(
        node_types,
        channels=16,
        config=ModelVNConfig(scope="per_table", num_vns=8, vn_count_strategy="log"),
        node_counts={"users": 1, "visits": 16, "logs": 1024},
    )
    assert mod_log.num_vns_per_key == {"users": 1, "visits": 4, "logs": 8}

    # sqrt: ceil(sqrt(N_T / nodes_per_vn)), capped by num_vns
    mod_sqrt = HeteroVNModule(
        node_types,
        channels=16,
        config=ModelVNConfig(
            scope="per_table", num_vns=6, vn_count_strategy="sqrt", nodes_per_vn=100
        ),
        node_counts={"users": 100, "visits": 400, "logs": 10000},
    )
    assert mod_sqrt.num_vns_per_key == {"users": 1, "visits": 2, "logs": 6}

    # global scope sums node counts across all tables
    mod_global = HeteroVNModule(
        ["users", "visits"],
        channels=16,
        config=ModelVNConfig(
            scope="global", num_vns=4, vn_count_strategy="ratio", nodes_per_vn=100
        ),
        node_counts={"users": 50, "visits": 200},
    )
    assert mod_global.num_vns_per_key == {"global": 3}

    # invalid config modes raise ValueError
    with pytest.raises(ValueError, match="Unknown read_mode"):
        HeteroVNModule(node_types, 16, ModelVNConfig(read_mode="invalid"))
    with pytest.raises(ValueError, match="Unknown write_mode"):
        HeteroVNModule(node_types, 16, ModelVNConfig(write_mode="invalid"))
    with pytest.raises(ValueError, match="Unknown vn_count_strategy"):
        HeteroVNModule(
            node_types,
            16,
            ModelVNConfig(vn_count_strategy="invalid"),
            node_counts=node_counts,
        )


@pytest.mark.parametrize("scope", ["per_table", "global"])
@pytest.mark.parametrize("read_mode", ["mean", "attention"])
@pytest.mark.parametrize("write_mode", ["add", "gated"])
@pytest.mark.parametrize("inter_table", [False, True])
@pytest.mark.parametrize("num_vns", [1, 3])
@pytest.mark.parametrize("scheme", ["vn", "vn_g"])
def test_hetero_vn_module_forward_and_backward(
    scope, read_mode, write_mode, inter_table, num_vns, scheme
):
    """Test shapes, finite outputs, and gradient flow across all HeteroVNModule modes."""
    torch.manual_seed(0)
    node_types = ["users", "visits"]
    channels = 16
    B = 3

    cfg = ModelVNConfig(
        scope=scope,
        num_vns=num_vns,
        read_mode=read_mode,
        write_mode=write_mode,
        inter_table=inter_table,
    )
    mod = HeteroVNModule(node_types=node_types, channels=channels, config=cfg)

    x_dict = {
        "users": torch.randn(6, channels, requires_grad=True),
        "visits": torch.randn(9, channels, requires_grad=True),
    }
    batch_dict = {
        "users": torch.tensor([0, 0, 1, 1, 2, 2]),
        "visits": torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2]),
    }

    out_x, vn_states = mod(x_dict, batch_dict=batch_dict, scheme=scheme)

    assert set(out_x.keys()) == set(node_types)
    for nt in node_types:
        assert out_x[nt].shape == x_dict[nt].shape
        assert torch.isfinite(out_x[nt]).all()

    expected_keys = ["global"] if scope == "global" else node_types
    assert set(vn_states.keys()) == set(expected_keys)
    for key in expected_keys:
        assert vn_states[key].shape == (B, num_vns, channels)
        assert torch.isfinite(vn_states[key]).all()

    # Verify gradient flow through module back to node embeddings
    loss = out_x["users"].sum() + out_x["visits"].sum()
    loss.backward()
    assert x_dict["users"].grad is not None
    assert x_dict["visits"].grad is not None
    assert mod.write_proj["users"].weight.grad is not None


@pytest.mark.parametrize("read_mode", ["mean", "attention"])
def test_hetero_vn_module_missing_nodes_in_subgraph(read_mode):
    """Ensure no NaNs when a table is absent in one subgraph or completely empty."""
    torch.manual_seed(0)
    node_types = ["users", "visits", "empty_tbl"]
    channels = 16

    cfg = ModelVNConfig(
        scope="per_table",
        num_vns=2,
        read_mode=read_mode,
        write_mode="gated",
        inter_table=True,
    )
    mod = HeteroVNModule(node_types=node_types, channels=channels, config=cfg)

    x_dict = {
        "users": torch.randn(4, channels, requires_grad=True),
        "visits": torch.randn(3, channels, requires_grad=True),
        "empty_tbl": torch.empty(0, channels, requires_grad=True),
    }
    # Subgraph b=0 has NO visits; empty_tbl has 0 rows everywhere
    batch_dict = {
        "users": torch.tensor([0, 0, 1, 2]),
        "visits": torch.tensor([1, 1, 2]),
        "empty_tbl": torch.empty(0, dtype=torch.long),
    }

    out_x, vn_states = mod(x_dict, batch_dict=batch_dict, scheme="vn_g")

    assert out_x["empty_tbl"].shape == (0, channels)
    assert torch.isfinite(out_x["users"]).all()
    assert torch.isfinite(out_x["visits"]).all()
    for state in vn_states.values():
        assert state.shape == (3, 2, channels)
        assert torch.isfinite(state).all()

    loss = out_x["users"].sum() + out_x["visits"].sum()
    loss.backward()
    assert torch.isfinite(x_dict["users"].grad).all()
    assert torch.isfinite(x_dict["visits"].grad).all()


@pytest.mark.parametrize("scope", ["per_table", "global"])
@pytest.mark.parametrize("read_mode", ["mean", "attention"])
@pytest.mark.parametrize("write_mode", ["add", "gated"])
@pytest.mark.parametrize("inter_table", [False, True])
@pytest.mark.parametrize("vn_scheme", ["vn", "vn_g"])
def test_no_cross_subgraph_leakage(scope, read_mode, write_mode, inter_table, vn_scheme):
    """Perturbing subgraph b=1 (future) must not affect subgraph b=0 or b=2 (past)."""
    torch.manual_seed(42)
    node_types = ["users", "visits"]
    edge_types = [
        ("visits", "f2p", "users"),
        ("users", "rev_f2p", "visits"),
    ]
    channels = 16

    model = HeteroVNGNN(
        node_types=node_types,
        edge_types=edge_types,
        channels=channels,
        num_layers=2,
        conv_type="gated",
        vn_scheme=vn_scheme,
        with_norm=True,
        with_residuals=True,
        model_vn_config=ModelVNConfig(
            scope=scope,
            num_vns=2,
            read_mode=read_mode,
            write_mode=write_mode,
            inter_table=inter_table,
        ),
    )
    model.eval()

    # 3 completely disjoint subgraphs: b=0, b=1, b=2
    x_base = {
        "users": torch.randn(6, channels),
        "visits": torch.randn(6, channels),
    }
    batch_dict = {
        "users": torch.tensor([0, 0, 1, 1, 2, 2]),
        "visits": torch.tensor([0, 0, 1, 1, 2, 2]),
    }
    # Edges strictly stay within each subgraph
    e_v2u = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
    edge_index_dict = {
        ("visits", "f2p", "users"): e_v2u,
        ("users", "rev_f2p", "visits"): e_v2u.flip(0),
    }

    # Perturb ONLY subgraph b=1
    x_pert = {nt: x.clone() for nt, x in x_base.items()}
    for nt in node_types:
        x_pert[nt][batch_dict[nt] == 1] += 100.0

    with torch.no_grad():
        out_base = model(x_base, edge_index_dict, batch_dict=batch_dict)
        out_pert = model(x_pert, edge_index_dict, batch_dict=batch_dict)

    # Subgraphs b=0 and b=2 must be strictly identical (0.0 diff)
    for nt in node_types:
        mask_other = batch_dict[nt] != 1
        max_diff = (out_base[nt][mask_other] - out_pert[nt][mask_other]).abs().max().item()
        assert max_diff == 0.0

    # Sanity check: perturbed subgraph b=1 actually changed
    mask_1 = batch_dict["users"] == 1
    assert not torch.allclose(out_base["users"][mask_1], out_pert["users"][mask_1])


def test_vn_vs_vn_g_message_propagation_delay():
    """Verify vn_g propagates info between disconnected nodes in 1 layer, while vn needs 2."""
    channels = 16
    node_types = ["users"]
    edge_types = [("users", "self_rel", "users")]
    empty_edges = {("users", "self_rel", "users"): torch.empty((2, 0), dtype=torch.long)}
    batch_dict = {"users": torch.tensor([0, 0])}

    x_base = {"users": torch.randn(2, channels)}
    x_pert = {"users": x_base["users"].clone()}
    x_pert["users"][0] += 50.0  # perturb only node 0, observe node 1

    cfg = ModelVNConfig(scope="per_table", num_vns=1, read_mode="mean", write_mode="add")

    # 1. Sequential vn_g with 1 layer -> node 1 sees node 0 immediately
    torch.manual_seed(0)
    m_vng_1 = HeteroVNGNN(
        node_types,
        edge_types,
        channels,
        num_layers=1,
        vn_scheme="vn_g",
        model_vn_config=cfg,
    )
    with torch.no_grad():
        d_vng_1 = (
            (
                m_vng_1(x_base, empty_edges, batch_dict=batch_dict)["users"][1]
                - m_vng_1(x_pert, empty_edges, batch_dict=batch_dict)["users"][1]
            )
            .abs()
            .max()
            .item()
        )
    assert d_vng_1 > 0.0

    # 2. Synchronous vn with 1 layer -> node 1 only gets init_vn (diff == 0.0)
    torch.manual_seed(0)
    m_vn_1 = HeteroVNGNN(
        node_types, edge_types, channels, num_layers=1, vn_scheme="vn", model_vn_config=cfg
    )
    with torch.no_grad():
        d_vn_1 = (
            (
                m_vn_1(x_base, empty_edges, batch_dict=batch_dict)["users"][1]
                - m_vn_1(x_pert, empty_edges, batch_dict=batch_dict)["users"][1]
            )
            .abs()
            .max()
            .item()
        )
    assert d_vn_1 == 0.0

    # 3. Synchronous vn with 2 layers -> node 1 now sees node 0 via layer-0 VN state
    torch.manual_seed(0)
    m_vn_2 = HeteroVNGNN(
        node_types, edge_types, channels, num_layers=2, vn_scheme="vn", model_vn_config=cfg
    )
    with torch.no_grad():
        d_vn_2 = (
            (
                m_vn_2(x_base, empty_edges, batch_dict=batch_dict)["users"][1]
                - m_vn_2(x_pert, empty_edges, batch_dict=batch_dict)["users"][1]
            )
            .abs()
            .max()
            .item()
        )
    assert d_vn_2 > 0.0


def test_vn_model_end_to_end_model_learnable(hetero_graph, synthetic_dataset):
    """End-to-end test of VNModel + prepare_vn_data_and_loaders with model_learnable VNs."""
    data, col_stats_dict = hetero_graph
    task = UserTemporalBinaryTask(synthetic_dataset)

    model_vn_cfg = ModelVNConfig(
        scope="per_table",
        num_vns=3,
        vn_count_strategy="ratio",
        nodes_per_vn=5,
        read_mode="attention",
        write_mode="gated",
        inter_table=True,
    )
    exp_config = VNExperimentConfig(
        dataset_name="synthetic",
        task_name="user-temporal-binary",
        vn_config=None,
        model_vn_config=model_vn_cfg,
        vn_application="model_learnable",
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

    # Graph-level VN nodes must NOT be injected in model_learnable mode
    assert all(not nt.startswith("VN") for nt in model_data.node_types)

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
        model_vn_config=exp_config.model_vn_config,
    )
    assert model.gnn.vn_modules is not None

    batch = next(iter(loader_dict["train"]))
    pred = model(batch, task.entity_table)

    expected_batch_size = batch[task.entity_table].batch_size
    assert pred.shape == (expected_batch_size, 1)
    assert torch.isfinite(pred).all()

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        pred.view(-1), batch[task.entity_table].y.float()
    )
    loss.backward()
