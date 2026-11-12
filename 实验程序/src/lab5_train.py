# -*- coding: utf-8 -*-
"""Lab 5 training entry: one graph, one model, one RUN_ID."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    apply_profile,
    config_hash,
    experiment_conditions_hash,
    load_config,
    materialize_runtime_conditions,
    validate_config,
)
from .diagnostics.gradients import GradientMonitor
from .diagnostics.oversmoothing import (
    propagation_series,
    smoothing_report,
    summarize_smoothing,
)
from .diagnostics.trainability import gradient_imbalance, rho_T
from .engine.manifest import (
    build_exp_id,
    build_manifest,
    create_run_dir,
    write_environment,
    write_git_artifacts,
    write_manifest,
    write_resolved_config,
)
from .engine.progress import ProgressTracker
from .graph.datasets import load_planetoid
from .graph.null_models import degree_preserving_null, erdos_renyi
from .graph.perturb import add_edges, delete_edges, expected_isolated
from .graph.stats import describe_edge_index, graph_stats
from .models.graph import build_graph_model
from .utils import (
    append_jsonl,
    get_git_state,
    load_json,
    load_yaml,
    parse_scalar,
    relative_path,
    resolve_program_path,
    resolve_project_path,
    save_json,
    seed_everything,
    set_dotted,
    sha256_json,
)


def load_lab5_config(
    path: str | Path,
    *,
    overrides: list[str] | None = None,
    seed: int | None = None,
    model: str | None = None,
    depth: int | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    graph_mode: str | None = None,
    delete_p: float | None = None,
    add_p: float | None = None,
    null_Q: int | None = None,
    residual: bool | None = None,
) -> dict:
    raw_config = load_yaml(resolve_program_path(path))
    yaml_seed = raw_config.get("experiment", {}).get("seed")
    config = load_config(path, overrides)
    if seed is None and yaml_seed is not None:
        config["experiment"]["seed"] = int(yaml_seed)
    profile = config.get("profile", {})
    if "lab5_dataset" not in profile:
        raise ValueError("profile is missing lab5_dataset; run src.profile_gen --lab 5 first")
    # The profile drives the dataset unless the caller explicitly overrides it.
    if not any(str(item).startswith("data.name=") for item in (overrides or [])):
        config["data"]["name"] = str(profile["lab5_dataset"])
    # Lab 5 section 8.1.3 requires Adam; the Lab 1 profile optimizer must not
    # silently replace it with AdamW.
    if not any(str(item).startswith("optimizer.name=") for item in (overrides or [])):
        config["optimizer"]["name"] = "adam"
    if not any(str(item).startswith("scheduler.name=") for item in (overrides or [])):
        config["scheduler"]["name"] = "none"
    if seed is not None:
        config["experiment"]["seed"] = int(seed)
    if model is not None:
        config["model"]["name"] = str(model)
    if depth is not None:
        config["model"]["depth"] = int(depth)
    if lr is not None:
        config["optimizer"]["lr"] = float(lr)
    if weight_decay is not None:
        config["optimizer"]["weight_decay"] = float(weight_decay)
    if graph_mode is not None:
        config["graph"]["mode"] = str(graph_mode)
    if delete_p is not None:
        config["graph"]["delete_p"] = float(delete_p)
    if add_p is not None:
        config["graph"]["add_p"] = float(add_p)
    if null_Q is not None:
        config["graph"]["null_Q"] = int(null_Q)
    if residual is not None:
        config["model"]["residual"] = bool(residual)
    validate_config(config)
    return config


def build_run_graph(config: dict, data):
    """Apply the configured graph construction and return the training graph."""
    mode = str(config["graph"].get("mode", "original")).lower()
    num_nodes = data.num_nodes
    y = data.y
    seed = int(config["graph"].get("perturb_seed", config["experiment"]["seed"]))
    base = data.edge_index
    if mode == "original":
        edge_index = base
        info = {"operation": "original", "seed": seed}
    elif mode == "delete":
        edge_index, info = delete_edges(
            base, float(config["graph"]["delete_p"]), seed, num_nodes=num_nodes, y=y
        )
    elif mode == "add":
        edge_index, info = add_edges(
            base, float(config["graph"]["add_p"]), seed, num_nodes=num_nodes, y=y
        )
    elif mode == "null":
        edge_index, info = degree_preserving_null(
            base, int(config["graph"].get("null_Q", 10)), seed, num_nodes=num_nodes, y=y
        )
    elif mode == "erdos_renyi":
        requested = config["graph"].get("erdos_edges")
        if requested is None:
            requested = data.stats["num_edges"]
        edge_index, info = erdos_renyi(
            num_nodes, int(requested), seed, y=y
        )
    else:
        raise ValueError(f"unknown graph mode: {mode}")
    stats = graph_stats(edge_index, num_nodes, y)
    info["stats"] = stats
    info["structure"] = describe_edge_index(edge_index, num_nodes)
    info["edge_fingerprint"] = hashlib.sha256(edge_index.numpy().tobytes()).hexdigest()
    return edge_index, info


def _num_parameters(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def measure_graph_trainability(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    num_classes: int,
) -> dict:
    """Lab 1 monitor reused unchanged on the graph training loss."""
    monitor = GradientMonitor(model).attach()
    model.zero_grad(set_to_none=True)
    try:
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        monitor.capture_parameter_grads()
        params = monitor.latest_params()
        delta = monitor.latest_delta()
    finally:
        model.zero_grad(set_to_none=True)
        monitor.detach()
    layer_g = {
        name: stats.get("g_l") for name, stats in params.items() if stats.get("g_l") is not None
    }
    nonfinite = not bool(torch.isfinite(loss).item()) or any(
        bool(stats.get("nonfinite", False)) for stats in params.values()
    )
    return {
        "rho_T": None if nonfinite else rho_T(float(loss.detach().item()), num_classes),
        "GI": None if nonfinite else gradient_imbalance(layer_g),
        "layer_g_l": layer_g,
        "numerical_failure": bool(nonfinite),
        "loss": float(loss.detach().item()) if not nonfinite else None,
        "delta": {name: stats.get("msq_delta") for name, stats in delta.items()},
    }


def evaluate(
    model: torch.nn.Module,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    *,
    num_classes: int | None = None,
) -> dict:
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
    mask = mask.to(torch.bool)
    selected = logits[mask]
    targets = y[mask]
    loss = float(F.cross_entropy(selected, targets).item()) if selected.numel() else None
    accuracy = (
        float((selected.argmax(dim=1) == targets).to(torch.float64).mean().item())
        if selected.numel()
        else None
    )
    return {
        "loss": loss,
        "accuracy": accuracy,
        "count": int(selected.size(0)),
        "rho_T": (
            rho_T(loss, num_classes)
            if loss is not None and num_classes is not None
            else None
        ),
    }


def train_graph_model(
    model: torch.nn.Module,
    *,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    num_classes: int,
    progress: ProgressTracker | None = None,
    run_name: str = "run",
    start_epoch: int = 0,
    history: list[dict] | None = None,
    checkpoint_dir: Path | None = None,
    resume_payload: dict | None = None,
    evaluate_test: bool = True,
) -> dict:
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    if resume_payload is not None:
        if resume_payload.get("optimizer") is not None:
            optimizer.load_state_dict(resume_payload["optimizer"])
    history = list(history or [])
    best = {
        "best_epoch": -1,
        "best_val_accuracy": -1.0,
        "best_state": None,
    }
    if resume_payload is not None:
        # ``model`` is the last-epoch snapshot, not the historical best.
        # Only an explicit ``best_state`` can be inherited; old checkpoints
        # without it restart best-tracking from the resumed epoch.
        if resume_payload.get("best_state") is not None:
            best["best_epoch"] = int(resume_payload.get("best_epoch", -1))
            best["best_val_accuracy"] = float(resume_payload.get("best_val_accuracy", -1.0))
            best["best_state"] = copy.deepcopy(resume_payload["best_state"])
    finite_failure = False
    for epoch in range(int(start_epoch), int(epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, edge_index)
        loss = F.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        train_metrics = evaluate(model, x, edge_index, y, train_mask, num_classes=num_classes)
        val_metrics = evaluate(model, x, edge_index, y, val_mask, num_classes=num_classes)
        trainability = measure_graph_trainability(
            model, x, edge_index, y, train_mask, num_classes
        )
        if trainability["numerical_failure"]:
            finite_failure = True
        record = {
            "epoch": int(epoch),
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "rho_T": trainability["rho_T"],
            "GI": trainability["GI"],
        }
        history.append(record)
        if checkpoint_dir is not None:
            append_jsonl(checkpoint_dir / "metrics.jsonl", record)
        if val_metrics["accuracy"] is not None and val_metrics["accuracy"] > best["best_val_accuracy"]:
            best["best_val_accuracy"] = float(val_metrics["accuracy"])
            best["best_epoch"] = int(epoch)
            best["best_state"] = copy.deepcopy(model.state_dict())
        if checkpoint_dir is not None:
            save_last_checkpoint(
                checkpoint_dir / "last.pt",
                model,
                optimizer,
                epoch,
                best,
                extra={"run_name": run_name, "history": history},
            )
        if progress is not None:
            progress.update(epoch + 1)
    if best["best_state"] is not None:
        model.load_state_dict(best["best_state"])
    final_test = (
        evaluate(model, x, edge_index, y, test_mask, num_classes=num_classes)
        if evaluate_test
        else None
    )
    final_train = evaluate(model, x, edge_index, y, train_mask, num_classes=num_classes)
    final_val = evaluate(model, x, edge_index, y, val_mask, num_classes=num_classes)
    valid_gi = [row["GI"] for row in history if row.get("GI") is not None]
    valid_rho = [row["rho_T"] for row in history if row.get("rho_T") is not None]
    return {
        "best_epoch": int(best["best_epoch"]),
        "best_val_accuracy": float(best["best_val_accuracy"]) if best["best_epoch"] >= 0 else None,
        "final_train": final_train,
        "final_val": final_val,
        "final_test": final_test,
        "history": history,
        "median_GI": float(torch.tensor(valid_gi).median().item()) if valid_gi else None,
        "median_rho_T": float(torch.tensor(valid_rho).median().item()) if valid_rho else None,
        "numerical_failure": bool(finite_failure),
        "best_state": best["best_state"],
    }


def save_last_checkpoint(path: Path, model, optimizer, epoch: int, best: dict, *, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "best_epoch": int(best["best_epoch"]),
        "best_val_accuracy": float(best["best_val_accuracy"]),
        "best_state": best["best_state"],
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    payload.update(extra)
    torch.save(payload, path)


def restore_rng_from_checkpoint(payload: dict) -> None:
    """Restore the RNG states stored by :func:`save_last_checkpoint` (legacy-safe)."""
    if payload.get("python_rng") is not None:
        random.setstate(payload["python_rng"])
    if payload.get("numpy_rng") is not None:
        np.random.set_state(payload["numpy_rng"])
    if payload.get("torch_rng") is not None:
        torch.set_rng_state(payload["torch_rng"])
    cuda_rng = payload.get("cuda_rng")
    if cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_rng)


def evaluate_sweep(
    model: torch.nn.Module,
    data,
    *,
    p_values: list[float],
    seed: int,
) -> list[dict]:
    rows = []
    for p in p_values:
        edge_index, info = delete_edges(
            data.edge_index, float(p), int(seed), num_nodes=data.num_nodes, y=data.y
        )
        metrics = evaluate(
            model,
            data.x,
            edge_index,
            data.y,
            data.test_mask,
            num_classes=data.num_classes,
        )
        degree = torch.bincount(edge_index[0], minlength=data.num_nodes) if edge_index.numel() else torch.zeros(data.num_nodes, dtype=torch.long)
        isolated_test = int(((degree == 0) & data.test_mask).sum().item())
        rows.append(
            {
                "p": float(p),
                "test_accuracy": metrics["accuracy"],
                "test_loss": metrics["loss"],
                "isolated_total": int((degree == 0).sum().item()),
                "isolated_expected": expected_isolated(data.edge_index, float(p), data.num_nodes),
                "isolated_test": isolated_test,
                "h_edge": info["stats"]["h_edge"],
                "num_edges": info["stats"]["num_edges"],
                "num_components": info["stats"]["num_components"],
                "stats": info["stats"],
                "info": info,
            }
        )
    return rows


def run(config_path: str, *, args) -> dict:
    config = load_lab5_config(
        config_path,
        overrides=args.set,
        seed=args.seed,
        model=args.model,
        depth=args.depth,
        lr=args.lr,
        weight_decay=args.weight_decay,
        graph_mode=args.graph_mode,
        delete_p=args.delete_p,
        add_p=args.add_p,
        null_Q=args.null_Q,
        residual=args.residual,
    )
    config["experiment"]["tag"] = str(args.tag)
    torch.set_num_threads(int(config["experiment"].get("num_threads", 4)))
    seed = int(config["experiment"]["seed"])
    # Seed before model construction: otherwise the initial weights are drawn
    # from a process-dependent RNG state and two runs with the same seed differ.
    seed_everything(seed)
    data = load_planetoid(resolve_project_path(config["data"]["root"]), config["data"]["name"])
    edge_index, graph_info = build_run_graph(config, data)
    conditions = {
        "lab": 5,
        "protocol": "transductive",
        "model": str(config["model"]["name"]).lower(),
        "dataset": data.name,
        "depth": int(config["model"]["depth"]),
        "residual": bool(config["model"].get("residual", False)),
        "graph_mode": graph_info.get("operation"),
        "graph_seed": int(config["graph"].get("perturb_seed", seed)),
        "delete_p": float(config["graph"].get("delete_p", 0.0)),
        "add_p": float(config["graph"].get("add_p", 0.0)),
        "null_Q": int(config["graph"].get("null_Q", 10)),
        "eval_sweep_p": list(config["graph"].get("eval_sweep_p") or []),
        "optimizer": {"name": "adam", "lr": float(config["optimizer"]["lr"]), "weight_decay": float(config["optimizer"]["weight_decay"])},
        "epochs": int(config["train"]["epochs"]),
        "split_source": data.meta.get("split_source"),
        "graph_fingerprint": graph_info["edge_fingerprint"],
    }
    materialize_runtime_conditions(config, conditions)
    condition_hash = experiment_conditions_hash(config)
    git_state = get_git_state()
    data_info = {
        "name": data.name,
        "root": config["data"]["root"],
        "num_nodes": data.num_nodes,
        "num_features": data.num_features,
        "num_classes": data.num_classes,
        "split_source": data.meta.get("split_source"),
        "split_manifest": data.meta.get("split_manifest"),
        "course_split_file": data.meta.get("course_split_file"),
        "mask_counts": data.stats.get("mask_counts"),
        "raw_fingerprint": data.meta.get("raw", {}).get("fingerprint"),
        "processed_sha256": data.meta.get("processed_sha256"),
        "data_fingerprint": data.meta.get("data_fingerprint"),
        "base_stats": data.stats,
        "run_graph_stats": graph_info["stats"],
        "run_graph": graph_info,
    }
    exp_id = build_exp_id(condition_hash, data_info["data_fingerprint"], seed, git_state)
    run_id, run_dir = create_run_dir(
        resolve_project_path(config["experiment"]["output_root"]), exp_id
    )
    model_kwargs = {
        "width": int(config["model"]["width"]),
        "depth": int(config["model"]["depth"]),
        "dropout": float(config["model"].get("dropout", 0.5)),
    }
    if str(config["model"]["name"]).lower() == "gat":
        model_kwargs["heads"] = int(config["model"].get("gat_heads", 8))
        model_kwargs["head_dim"] = int(config["model"].get("gat_head_dim", 8))
    if str(config["model"]["name"]).lower() == "gcn":
        model_kwargs["residual"] = bool(config["model"].get("residual", False))
    model = build_graph_model(
        config["model"]["name"], data.num_features, data.num_classes, **model_kwargs
    )
    manifest = build_manifest(
        run_id=run_id,
        exp_id=exp_id,
        config=config,
        config_hash=config_hash(config),
        git_state=git_state,
        data_info=data_info,
        seed=seed,
        device=torch.device("cpu"),
        num_parameters=_num_parameters(model),
        run_dir=run_dir,
        condition_hash=condition_hash,
    )
    write_resolved_config(run_dir, config)
    write_environment(run_dir, torch.device("cpu"))
    write_git_artifacts(run_dir, git_state)
    write_manifest(run_dir, manifest)
    save_json(run_dir / "graph_passport.json", {
        "base": data.stats,
        "run_graph": graph_info,
        "split_source": data.meta.get("split_source"),
        "course_split_note": data.meta.get("course_split_note"),
    })

    history = []
    resume_payload = None
    start_epoch = 0
    if args.resume:
        resume_payload = torch.load(resolve_project_path(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(resume_payload["model"])
        restore_rng_from_checkpoint(resume_payload)
        start_epoch = int(resume_payload.get("epoch", -1)) + 1
        history = list(resume_payload.get("history") or [])
    progress = None
    if args.progress_plan:
        progress = ProgressTracker(
            args.progress_plan,
            args.progress_run or args.tag,
            start_step=start_epoch,
        )
    started = time.time()
    result = train_graph_model(
        model,
        x=data.x,
        edge_index=edge_index,
        y=data.y,
        train_mask=data.train_mask,
        val_mask=data.val_mask,
        test_mask=data.test_mask,
        epochs=int(config["train"]["epochs"]),
        lr=float(config["optimizer"]["lr"]),
        weight_decay=float(config["optimizer"]["weight_decay"]),
        num_classes=data.num_classes,
        progress=progress,
        run_name=args.tag,
        start_epoch=start_epoch,
        history=history,
        checkpoint_dir=run_dir / "checkpoints",
        resume_payload=resume_payload,
        evaluate_test=bool(config["train"].get("evaluate_test", True)),
    )
    elapsed = time.time() - started
    if progress is not None:
        progress.finish()

    model.load_state_dict(result["best_state"])
    model.eval()
    with torch.no_grad():
        representations = model.forward_features(data.x, edge_index)
    smoothing = smoothing_report(
        representations,
        edge_index,
        data.y,
        data.train_mask,
        data.val_mask,
        num_pairs=int(config.get("diagnostics", {}).get("num_pairs", 20000)),
        seed=int(config.get("diagnostics", {}).get("seed", seed)),
    )
    untrained = propagation_series(
        data.x, edge_index, data.num_nodes, int(config["model"]["depth"])
    )
    untrained_report = smoothing_report(
        untrained,
        edge_index,
        data.y,
        data.train_mask,
        data.val_mask,
        num_pairs=int(config.get("diagnostics", {}).get("num_pairs", 20000)),
        seed=int(config.get("diagnostics", {}).get("seed", seed)),
    )
    sweep = []
    p_values = config["graph"].get("eval_sweep_p")
    if p_values:
        sweep = evaluate_sweep(
            model, data, p_values=[float(value) for value in p_values], seed=seed
        )
    summary = {
        "stage": "Lab 5 training run",
        "run_id": run_id,
        "exp_id": exp_id,
        "condition_hash": condition_hash,
        "config_hash": config_hash(config),
        "tag": args.tag,
        "seed": seed,
        "protocol": "transductive",
        "model": str(config["model"]["name"]).lower(),
        "dataset": data.name,
        "depth": int(config["model"]["depth"]),
        "residual": bool(config["model"].get("residual", False)),
        "hyperparameters": {
            "lr": float(config["optimizer"]["lr"]),
            "weight_decay": float(config["optimizer"]["weight_decay"]),
            "epochs": int(config["train"]["epochs"]),
            "width": int(config["model"]["width"]),
            "dropout": float(config["model"].get("dropout", 0.5)),
        },
        "best_epoch": result["best_epoch"],
        "best_val_accuracy": result["best_val_accuracy"],
        "final_train": result["final_train"],
        "final_val": result["final_val"],
        "final_test": result["final_test"],
        "median_GI": result["median_GI"],
        "median_rho_T": result["median_rho_T"],
        "numerical_failure": result["numerical_failure"],
        "graph": graph_info,
        "data": data_info,
        "smoothing": smoothing,
        "smoothing_summary": summarize_smoothing(smoothing),
        "smoothing_untrained": untrained_report,
        "smoothing_untrained_summary": summarize_smoothing(untrained_report),
        "eval_sweep": sweep,
        "runtime_sec": elapsed,
        "num_parameters": _num_parameters(model),
        "environment": manifest["environment"],
        "git": manifest["git"],
        "run_dir": relative_path(run_dir),
    }
    save_json(run_dir / "summary.json", summary)
    save_json(run_dir / "smoothing.json", {"trained": smoothing, "untrained": untrained_report})
    if result["best_state"] is not None:
        torch.save(
            {
                "model": result["best_state"],
                "run_id": run_id,
                "exp_id": exp_id,
                "best_epoch": result["best_epoch"],
                "best_val_accuracy": result["best_val_accuracy"],
                "config_hash": config_hash(config),
                "condition_hash": condition_hash,
            },
            run_dir / "checkpoints" / "best.pt",
        )
    print(json.dumps({"tag": args.tag, "run_id": run_id, "summary": summary}, ensure_ascii=False), flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one Lab 5 graph model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--graph-mode", default=None)
    parser.add_argument("--delete-p", type=float, default=None)
    parser.add_argument("--add-p", type=float, default=None)
    parser.add_argument("--null-Q", type=int, default=None)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--progress-plan", default=None)
    parser.add_argument("--progress-run", default=None)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args.config, args=args)


if __name__ == "__main__":
    main()
