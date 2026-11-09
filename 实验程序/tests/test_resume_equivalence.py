from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine.checkpoint import load_checkpoint, save_checkpoint
from src.engine.metrics import evaluate_model, train_one_epoch
from src.models import SmallCNN
from src.utils import seed_everything


def _make_dataset() -> TensorDataset:
    generator = torch.Generator().manual_seed(12345)
    x = torch.randn(64, 3, 32, 32, generator=generator)
    y = torch.randint(0, 10, (64,), generator=generator)
    return TensorDataset(x, y)


def _make_loader(dataset: TensorDataset, seed: int):
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    return loader, generator


def _optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=1e-3)


def _scheduler(optimizer: torch.optim.Optimizer):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)


def _train_epoch(model, optimizer, scheduler, loader, criterion, global_step):
    metrics, global_step = train_one_epoch(
        model,
        loader,
        optimizer,
        criterion,
        torch.device("cpu"),
        global_step=global_step,
    )
    scheduler.step()
    return metrics, global_step


def _flat_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _optimizer_steps(optimizer: torch.optim.Optimizer) -> list[int]:
    return sorted(
        int(state["step"].item())
        for state in optimizer.state.values()
        if "step" in state
    )


def test_resume_equivalence_mode_a(tmp_path: Path):
    seed_everything(2026, deterministic=True, strict=True, num_threads=1)
    dataset = _make_dataset()
    criterion = nn.CrossEntropyLoss()

    torch.manual_seed(2026)
    initial = SmallCNN(width=8, depth=2, num_classes=10)

    # A: continuous training for two epochs.
    model_a = copy.deepcopy(initial)
    optimizer_a = _optimizer(model_a)
    scheduler_a = _scheduler(optimizer_a)
    loader_a, generator_a = _make_loader(dataset, seed=777)
    global_step_a = 0
    for _ in range(2):
        _, global_step_a = _train_epoch(
            model_a, optimizer_a, scheduler_a, loader_a, criterion, global_step_a
        )
    rng_a = torch.get_rng_state().clone()
    python_rng_a = random.getstate()
    numpy_rng_a = np.random.get_state()

    # B: one epoch, full checkpoint, simulated process restart, second epoch.
    model_b = copy.deepcopy(initial)
    optimizer_b = _optimizer(model_b)
    scheduler_b = _scheduler(optimizer_b)
    loader_b, generator_b = _make_loader(dataset, seed=777)
    _, global_step_b_mid = _train_epoch(
        model_b, optimizer_b, scheduler_b, loader_b, criterion, 0
    )
    checkpoint = tmp_path / "mid.pt"
    saved = save_checkpoint(
        checkpoint,
        model_b,
        optimizer_b,
        scheduler_b,
        epoch=1,
        global_step=global_step_b_mid,
        extra={"data_generator_state": generator_b.get_state()},
    )

    model_b_restored = SmallCNN(width=8, depth=2, num_classes=10)
    optimizer_b_restored = _optimizer(model_b_restored)
    scheduler_b_restored = _scheduler(optimizer_b_restored)
    loader_b_restored, generator_b_restored = _make_loader(dataset, seed=777)
    payload = load_checkpoint(
        checkpoint,
        model_b_restored,
        optimizer_b_restored,
        scheduler_b_restored,
        device="cpu",
    )
    generator_b_restored.set_state(payload["data_generator_state"])
    _, global_step_b = _train_epoch(
        model_b_restored,
        optimizer_b_restored,
        scheduler_b_restored,
        loader_b_restored,
        criterion,
        global_step_b_mid,
    )
    rng_b = torch.get_rng_state().clone()
    python_rng_b = random.getstate()
    numpy_rng_b = np.random.get_state()

    eval_loader = DataLoader(TensorDataset(*dataset.tensors), batch_size=16, shuffle=False)
    metrics_a = evaluate_model(model_a, eval_loader, torch.device("cpu"), criterion)
    metrics_b = evaluate_model(model_b_restored, eval_loader, torch.device("cpu"), criterion)

    params_a = _flat_parameters(model_a)
    params_b = _flat_parameters(model_b_restored)
    delta_theta = float(
        torch.norm(params_a - params_b) / (torch.norm(params_a) + 1e-12)
    )
    metric_diff = abs(metrics_a["accuracy"] - metrics_b["accuracy"])
    loss_diff = abs(metrics_a["loss"] - metrics_b["loss"])
    steps_a = _optimizer_steps(optimizer_a)
    steps_b = _optimizer_steps(optimizer_b_restored)
    generator_equal = torch.equal(generator_a.get_state(), generator_b_restored.get_state())
    rng_equal = torch.equal(rng_a, rng_b)
    python_rng_equal = python_rng_a == python_rng_b
    numpy_rng_equal = (
        numpy_rng_a[0] == numpy_rng_b[0]
        and np.array_equal(numpy_rng_a[1], numpy_rng_b[1])
        and numpy_rng_a[2:] == numpy_rng_b[2:]
    )

    print(
        "E3_EQUIVALENCE "
        f"delta_theta={delta_theta:.12g} "
        f"metric_diff={metric_diff:.12g} "
        f"loss_diff={loss_diff:.12g} "
        f"steps_a={global_step_a} steps_b={global_step_b} "
        f"optimizer_steps_equal={steps_a == steps_b} "
        f"generator_equal={generator_equal} "
        f"python_rng_equal={python_rng_equal} numpy_rng_equal={numpy_rng_equal}"
    )

    assert delta_theta <= 1e-7
    assert metric_diff == 0.0
    assert loss_diff == 0.0
    assert global_step_a == global_step_b
    assert steps_a == steps_b
    assert generator_equal
    assert rng_equal
    assert python_rng_equal
    assert numpy_rng_equal
    assert saved["global_step"] == global_step_b_mid
    assert payload["epoch"] == 1
