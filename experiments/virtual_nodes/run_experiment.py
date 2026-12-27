"""
For running experiments on model with VNs
    - Build VirtualNodeConfig and VNExperimentConfig from CLI args
    - Runs training loop and evals on val/test splits
"""

from argparse import ArgumentParser
import copy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import sys
from timeit import default_timer as timer
from typing import Dict, Optional

import numpy as np
from relbench.base import TaskType
import torch
torch.multiprocessing.set_sharing_strategy("file_system")
from tqdm import tqdm

from experiments.virtual_nodes.configs import VNExperimentConfig
from experiments.virtual_nodes.models import VNModel
from experiments.virtual_nodes.utils import (
    get_cache_path,
    get_data,
    get_loss,
    get_metrics,
    get_tune_metric,
    prepare_vn_data_and_loaders,
)
from redelex.data import VirtualNodeConfig
from redelex.nn.layers import ModelVNConfig


def run_experiment(
    exp_config: VNExperimentConfig,
    epochs: int = 20,
    num_neighbors: int = 32,
    max_steps_per_epoch: int = 2000,
    tabular_model: str = "resnet",
    aggr: str = "mean",
    mlp_norm: str = "batch_norm",
    seed: int = 42,
    cache_dir: str = ".cache",
    num_workers: int = 0,
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    dropout: float = 0.0,
    output_json: Optional[str] = None,
    mlflow_uri: Optional[str] = None,
    mlflow_experiment: str = "virtual_nodes",
    run_name: Optional[str] = None,
) -> Dict[str, float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Experiment config: {exp_config}")

    dataset_name = exp_config.dataset_name
    task_name = exp_config.task_name

    # 1. Load dataset, task, and build base pkey-fkey graph
    cache_path = get_cache_path(dataset_name, task_name, cache_dir)
    task, data, col_stats_dict = get_data(dataset_name, task_name, str(cache_path))

    loss_fn, out_channels = get_loss(dataset_name, task_name)
    tune_metric, higher_is_better = get_tune_metric(dataset_name, task_name)
    metrics = get_metrics(dataset_name, task_name)

    # 2. Prepare VN graph schema and train/val/test NeighborLoaders
    model_data, model_col_stats, loader_dict = prepare_vn_data_and_loaders(
        data=data,
        task=task,
        col_stats_dict=col_stats_dict,
        exp_config=exp_config,
        num_neighbors=num_neighbors,
        num_workers=num_workers
    )

    # 3. Initialize VNModel and optimizer
    model = VNModel(
        data=model_data,
        col_stats_dict=model_col_stats,
        num_layers=exp_config.num_layers,
        channels=exp_config.channels,
        out_channels=out_channels,
        tabular_model=tabular_model,
        conv_type=exp_config.conv_type,
        vn_scheme=exp_config.vn_scheme,
        aggr=aggr,
        norm=mlp_norm,
        model_vn_config=exp_config.model_vn_config,
        dropout=dropout
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=exp_config.lr, weight_decay=weight_decay)

    # disable progress bars in non-interactive runs (SLURM) -> cleaner logs
    disable_tqdm = not sys.stderr.isatty()

    def train(split: str = "train") -> float:
        model.train()
        loader = loader_dict[split]

        loss_accum = count_accum = 0
        steps = 0
        total_steps = min(len(loader), max_steps_per_epoch)
        for batch in tqdm(loader, total=total_steps, desc="Train", disable=disable_tqdm):
            batch = batch.to(device)

            optimizer.zero_grad()
            pred = model(batch, task.entity_table)
            pred = pred.view(-1) if pred.size(1) == 1 else pred

            if pred.size(0) != batch[task.entity_table].batch_size:
                pred = pred[: batch[task.entity_table].batch_size]

            if task.task_type == TaskType.MULTICLASS_CLASSIFICATION:
                target = batch[task.entity_table].y.long()
            else:
                target = batch[task.entity_table].y.float()

            loss = loss_fn(pred.float(), target)
            loss.backward()
            # stop exploding gradients
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            loss_accum += loss.detach().item() * pred.size(0)
            count_accum += pred.size(0)

            steps += 1
            if steps >= max_steps_per_epoch:
                break

        return loss_accum / max(count_accum, 1)

    @torch.no_grad()
    def test(split: str) -> np.ndarray:
        model.eval()
        loader = loader_dict[split]

        pred_list = []
        for batch in tqdm(loader, desc=f"Eval ({split})", disable=disable_tqdm):
            batch = batch.to(device)
            pred = model(batch, task.entity_table)

            if task.task_type in [
                TaskType.BINARY_CLASSIFICATION,
                TaskType.MULTILABEL_CLASSIFICATION,
            ]:
                pred = torch.sigmoid(pred)

            if task.task_type == TaskType.MULTICLASS_CLASSIFICATION:
                pred = torch.softmax(pred, dim=1)

            pred = pred.view(-1) if pred.size(1) == 1 else pred

            if pred.size(0) != batch[task.entity_table].batch_size:
                pred = pred[: batch[task.entity_table].batch_size]

            pred_list.append(pred.detach().cpu())

        return torch.cat(pred_list, dim=0).numpy()

    # 4. Epoch training & evaluation loop
    training_time = 0.0
    best_val_metric = -math.inf if higher_is_better else math.inf
    best_epoch = -1
    best_val_metrics: Dict[str, float] = {}
    best_state_dict = None

    val_table = task.get_table("val")

    # MLflow logging
    use_mlflow = mlflow_uri is not None
    if use_mlflow:
        import mlflow
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment(mlflow_experiment)
        mlflow.start_run(run_name=run_name)

    run_status = "FINISHED"   
    try:
        #MLflow logging
        if use_mlflow:
            #Flatten config into scalar params for MLflow
            flat_params = {
                "dataset": dataset_name,
                "task": task_name,
                "vn_application": exp_config.vn_application,
                "conv_type": exp_config.conv_type,
                "vn_scheme": exp_config.vn_scheme,
                "channels": exp_config.channels,
                "num_layers": exp_config.num_layers,
                "batch_size": exp_config.batch_size,
                "lr": exp_config.lr,
                "epochs": epochs,
                "num_neighbors": num_neighbors,
                "tabular_model": tabular_model,
                "aggr": aggr,
                "mlp_norm": mlp_norm,
                "weight_decay": weight_decay,
                "grad_clip": grad_clip,
                "dropout": dropout,
                "seed": seed,
            }
            if exp_config.vn_config is not None:
                flat_params.update({f"vn_{k}": v for k, v in asdict(exp_config.vn_config).items()})
            if exp_config.model_vn_config is not None:
                flat_params.update({f"mvn_{k}": v for k, v in asdict(exp_config.model_vn_config).items()})
            mlflow.log_params(flat_params)


        for epoch in range(1, epochs + 1):
            start = timer()
            train_loss = train("train")
            training_time += timer() - start

            if not math.isfinite(train_loss):
                print(f"Epoch {epoch:02d} | NaN/Inf train_loss detected, stopping early.", flush=True)
                break

            val_pred = test("val")
            if not np.isfinite(val_pred).all():
                print(f"Epoch {epoch:02d} | NaN/Inf val_pred detected, stopping early.", flush=True)
                break

            val_metrics = task.evaluate(val_pred, val_table, metrics=metrics)
            #MLflow logging
            if use_mlflow:
                mlflow.log_metrics(
                    {"train_loss": train_loss, **{f"val_{k}": float(v) for k, v in val_metrics.items()}},
                    step=epoch,
                )
            cur_val = val_metrics[tune_metric]

            is_best = (higher_is_better and cur_val >= best_val_metric) or (
                not higher_is_better and cur_val <= best_val_metric
            )
            if is_best:
                best_val_metric = cur_val
                best_epoch = epoch
                best_val_metrics = {f"val_{k}": float(v) for k, v in val_metrics.items()}
                best_state_dict = copy.deepcopy(model.state_dict())

            print(
                f"Epoch {epoch:02d} | train_loss: {train_loss:.4f} | "
                f"val_{tune_metric}: {cur_val:.4f} | "
                f"best_val_{tune_metric}: {best_val_metric:.4f}",
                flush=True,
            )

        # 5. Evaluate test split ONCE using the best validation checkpoint
        best_metrics: Dict[str, float] = {}
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            test_pred = test("test")
            test_metrics = task.evaluate(test_pred, metrics=metrics)
            best_metrics = {
                "best_epoch": best_epoch,
                "num_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "training_time_s": round(training_time, 2),
                **best_val_metrics,
                **{f"test_{k}": float(v) for k, v in test_metrics.items()},
            }
            
        #MLflow logging
        if use_mlflow and best_metrics:
            mlflow.log_metrics({
                (k if k.startswith(("best_", "test_", "num_", "training_")) else f"best_{k}"): float(v)
                for k, v in best_metrics.items()
            })
    except BaseException:
        run_status = "FAILED"
        raise
    finally:
        if use_mlflow:
            mlflow.end_run(status=run_status)

    print("\n=== Final Best Results ===", flush=True)
    for k, v in best_metrics.items():
        print(f"  {k}: {v}", flush=True)

    # 6. Optionally save config + metrics atomically to JSON
    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(exp_config),
            "tabular_model": tabular_model,
            "aggr": aggr,
            "mlp_norm": mlp_norm,
            "num_neighbors": num_neighbors,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "dropout": dropout,
            "seed": seed,
            "metrics": best_metrics,
        }
        tmp_path = f"{output_json}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, output_json)
        print(f"Saved results to {output_json}", flush=True)

    return best_metrics


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)

    # Virtual Node topology & connectivity args
    parser.add_argument(
        "--vn_application",
        choices=["none", "static", "batch_transform", "model_learnable"],
        default="batch_transform",
    )
    parser.add_argument(
        "--vn_count_strategy",
        choices=["fixed", "ratio", "log", "sqrt"],
        default="fixed",
    )
    parser.add_argument("--nodes_per_vn", type=int, default=300)
    parser.add_argument("--vn_read_mode", choices=["mean", "attention"], default="attention")
    parser.add_argument("--vn_write_mode", choices=["add", "gated"], default="gated")
    parser.add_argument("--inter_table", action="store_true")
    parser.add_argument("--scope", choices=["global", "per_table"], default="per_table")
    parser.add_argument("--num_vns", type=int, default=1)
    parser.add_argument(
        "--vn_graph_type",
        choices=["none", "schema", "complete"],
        default="schema",
    )
    parser.add_argument(
        "--node_connectivity", choices=["all", "partition"], default="all"
    )

    # GNN & message passing scheme args
    parser.add_argument("--conv_type", choices=["sage", "gated", "gat"], default="gated")
    parser.add_argument("--vn_scheme", choices=["vn", "vn_g"], default="vn_g")
    parser.add_argument(
        "--tabular_model", choices=["resnet", "linear"], default="linear"
    )
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--aggr", choices=["mean", "sum", "max"], default="mean")
    parser.add_argument(
        "--mlp_norm", choices=["batch_norm", "layer_norm"], default="layer_norm"
    )
    parser.add_argument("--dropout", type=float, default=0.0)

    # Training args
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_neighbors", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache_dir", type=str, default=".cache")
    parser.add_argument("--max_steps_per_epoch", type=int, default=2000)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--output_json", type=str, default=None)

    # MLflow logging
    parser.add_argument("--mlflow_uri", type=str, default=None)
    parser.add_argument("--mlflow_experiment", type=str, default="virtual_nodes")
    parser.add_argument("--run_name", type=str, default=None)

    args = parser.parse_args()

    vn_cfg = (
        VirtualNodeConfig(
            scope=args.scope,
            num_vns_per_scope=args.num_vns,
            vn_count_strategy=args.vn_count_strategy,
            nodes_per_vn=args.nodes_per_vn,
            vn_graph_type=args.vn_graph_type,
            node_connectivity=args.node_connectivity,
        )
        if args.vn_application in ("static", "batch_transform")
        else None
    )

    model_vn_cfg = (
        ModelVNConfig(
            scope=args.scope,
            num_vns=args.num_vns,
            vn_count_strategy=args.vn_count_strategy,
            nodes_per_vn=args.nodes_per_vn,
            read_mode=args.vn_read_mode,
            write_mode=args.vn_write_mode,
            inter_table=args.inter_table,
        )
        if args.vn_application == "model_learnable"
        else None
    )

    exp_cfg = VNExperimentConfig(
        dataset_name=args.dataset,
        task_name=args.task,
        vn_config=vn_cfg,
        model_vn_config=model_vn_cfg,
        vn_application=args.vn_application,
        conv_type=args.conv_type,
        vn_scheme=args.vn_scheme,
        channels=args.channels,
        num_layers=args.num_layers,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    run_experiment(
        exp_config=exp_cfg,
        epochs=args.epochs,
        num_neighbors=args.num_neighbors,
        max_steps_per_epoch=args.max_steps_per_epoch,
        tabular_model=args.tabular_model,
        aggr=args.aggr,
        mlp_norm=args.mlp_norm,
        seed=args.seed,
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        output_json=args.output_json,
        mlflow_uri=args.mlflow_uri,
        mlflow_experiment=args.mlflow_experiment,
        run_name=args.run_name,
        dropout=args.dropout
    )