from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.engine.checkpoint import load_checkpoint, save_checkpoint
from src.engine.metrics import train_one_epoch
from src.engine.runner import _build_scheduler
from src.models import SmallCNN
from src.utils import seed_everything


def _make_dataset() -> TensorDataset:
    generator = torch.Generator().manual_seed(12345)
    x = torch.randn(32, 3, 32, 32, generator=generator)
    y = torch.randint(0, 10, (32,), generator=generator)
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
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


def _scheduler_config() -> dict:
    return {"scheduler": {"name": "cosine", "warmup_epochs": 1}, "train": {"epochs": 4}}


def _train_epoch(model, optimizer, scheduler, loader, criterion, global_step):
    metrics, global_step = train_one_epoch(
        model,
        loader,
        optimizer,
        criterion,
        torch.device("cpu"),
        global_step=global_step,
    )
    lr = float(optimizer.param_groups[0]["lr"])
    scheduler.step()
    return metrics, global_step, lr


def _flat_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _numpy_rng_equal(a, b) -> bool:
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def test_resume_equivalence_with_cosine_warmup(tmp_path: Path):
    seed_everything(2027, deterministic=True, strict=True, num_threads=1)
    dataset = _make_dataset()
    criterion = nn.CrossEntropyLoss()

    torch.manual_seed(2027)
    initial = SmallCNN(width=4, depth=2, num_classes=10)
    cfg = _scheduler_config()

    # A: continuous 4 epochs.
    model_a = copy.deepcopy(initial)
    optimizer_a = _optimizer(model_a)
    scheduler_a = _build_scheduler(cfg, optimizer_a)
    loader_a, generator_a = _make_loader(dataset, seed=777)
    lrs_a: list[float] = []
    global_step_a = 0
    for _ in range(4):
        _, global_step_a, lr = _train_epoch(
            model_a, optimizer_a, scheduler_a, loader_a, criterion, global_step_a
        )
        lrs_a.append(lr)
    rng_a = torch.get_rng_state().clone()
    python_rng_a = random.getstate()
    numpy_rng_a = np.random.get_state()

    # B: 2 epochs, checkpoint, simulated restart, 2 more epochs.
    model_b = copy.deepcopy(initial)
    optimizer_b = _optimizer(model_b)
    scheduler_b = _build_scheduler(cfg, optimizer_b)
    loader_b, generator_b = _make_loader(dataset, seed=777)
    lrs_b: list[float] = []
    global_step_mid = 0
    for _ in range(2):
        _, global_step_mid, lr = _train_epoch(
            model_b, optimizer_b, scheduler_b, loader_b, criterion, global_step_mid
        )
        lrs_b.append(lr)

    checkpoint = tmp_path / "mid.pt"
    save_checkpoint(
        checkpoint,
        model_b,
        optimizer_b,
        scheduler_b,
        epoch=2,
        global_step=global_step_mid,
        extra={"data_generator_state": generator_b.get_state()},
    )

    model_restored = SmallCNN(width=4, depth=2, num_classes=10)
    optimizer_restored = _optimizer(model_restored)
    scheduler_restored = _build_scheduler(cfg, optimizer_restored)
    loader_restored, generator_restored = _make_loader(dataset, seed=777)
    payload = load_checkpoint(
        checkpoint,
        model_restored,
        optimizer_restored,
        scheduler_restored,
        device="cpu",
    )
    generator_restored.set_state(payload["data_generator_state"])
    global_step_restored = int(payload["global_step"])
    for _ in range(2):
        _, global_step_restored, lr = _train_epoch(
            model_restored,
            optimizer_restored,
            scheduler_restored,
            loader_restored,
            criterion,
            global_step_restored,
        )
        lrs_b.append(lr)
    rng_b = torch.get_rng_state().clone()
    python_rng_b = random.getstate()
    numpy_rng_b = np.random.get_state()

    params_a = _flat_parameters(model_a)
    params_b = _flat_parameters(model_restored)
    delta_theta = float(torch.norm(params_a - params_b) / (torch.norm(params_a) + 1e-12))

    assert delta_theta <= 1e-7
    assert lrs_a == lrs_b
    assert global_step_a == global_step_restored
    assert torch.equal(generator_a.get_state(), generator_restored.get_state())
    assert torch.equal(rng_a, rng_b)
    assert python_rng_a == python_rng_b
    assert _numpy_rng_equal(numpy_rng_a, numpy_rng_b)
