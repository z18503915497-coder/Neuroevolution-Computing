from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.data.splits import stratified_split
from src.engine.checkpoint import load_checkpoint, save_checkpoint
from src.engine.manifest import build_exp_id, create_run_dir, new_run_id
from src.engine.metrics import accuracy_from_logits, evaluate_model, train_one_epoch
from src.models import SmallCNN, build_model
from src.profile_gen import PROFILE_BATCH_SIZES, generate_profile
from src.utils import load_yaml, save_yaml


def _profile_file(tmp_path: Path, student_id: str = "TEST-ONLY-0001") -> Path:
    path = tmp_path / f"profile_{student_id}.yaml"
    save_yaml(path, generate_profile(student_id))
    return path


def _config_file(tmp_path: Path, profile_path: Path) -> Path:
    config = load_yaml(Path(__file__).resolve().parents[1] / "configs" / "lab0.yaml")
    config["profile"]["path"] = str(profile_path)
    config["data"]["download"] = False
    config["data"]["root"] = str(tmp_path / "raw")
    config["data"]["split_dir"] = str(tmp_path / "splits")
    path = tmp_path / "lab0_test.yaml"
    save_yaml(path, config)
    return path


def test_01_config_loads_and_resolves_required_fields(tmp_path: Path):
    config = load_config(_config_file(tmp_path, _profile_file(tmp_path)))
    assert config["experiment"]["name"]
    assert isinstance(config["experiment"]["seed"], int)
    assert config["data"]["name"] == "cifar10"
    assert 0.0 < float(config["data"]["train_fraction"]) <= 1.0
    assert config["model"]["name"] == "small_cnn"
    assert config["model"]["width"] in [48, 64, 96, 128]
    assert config["model"]["depth"] in [3, 4, 5]
    assert config["optimizer"]["name"] in ["adamw", "sgd"]
    assert config["scheduler"]["name"] in ["cosine", "step"]
    assert config["profile"]["id"].startswith("P")


def test_02_same_seed_gives_same_split(tmp_path: Path):
    labels = [0] * 50 + [1] * 50
    first = stratified_split(labels, val_size=20, cal_size=10, seed=123)
    second = stratified_split(labels, val_size=20, cal_size=10, seed=123)
    different = stratified_split(labels, val_size=20, cal_size=10, seed=124)
    assert first == second
    assert first != different
    assert len(first["val"]) == 20
    assert len(first["cal"]) == 10
    assert len(first["train"]) == 70
    assert not (set(first["train"]) & set(first["val"]))
    assert not (set(first["train"]) & set(first["cal"]))
    assert not (set(first["val"]) & set(first["cal"]))


def test_03_checkpoint_roundtrip_preserves_outputs(tmp_path: Path):
    model = SmallCNN(width=8, depth=2, num_classes=10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    inputs = torch.randn(4, 3, 32, 32)
    model.eval()
    with torch.no_grad():
        before = model(inputs).clone()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, scheduler, epoch=1, global_step=3)
    restored = SmallCNN(width=8, depth=2, num_classes=10)
    load_checkpoint(path, restored, device="cpu")
    restored.eval()
    with torch.no_grad():
        after = restored(inputs)
    assert torch.allclose(before, after, atol=1e-6)


def test_04_metrics_are_deterministic_on_fixed_inputs():
    logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    targets = torch.tensor([0, 1, 0])
    assert accuracy_from_logits(logits, targets) == accuracy_from_logits(logits, targets)
    dataset = TensorDataset(torch.randn(8, 3), torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]))
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    model = nn.Linear(3, 2)
    first = evaluate_model(model, loader, torch.device("cpu"))
    second = evaluate_model(model, loader, torch.device("cpu"))
    assert first == second


def test_05_exp_id_changes_with_significant_config():
    git = {"commit": "abc", "dirty": False}
    base = build_exp_id("config-a", "data-a", 7, git)
    changed_config = build_exp_id("config-b", "data-a", 7, git)
    changed_data = build_exp_id("config-a", "data-b", 7, git)
    changed_seed = build_exp_id("config-a", "data-a", 8, git)
    assert len({base, changed_config, changed_data, changed_seed}) == 4


def test_06_exp_id_same_run_id_changes():
    git = {"commit": "abc", "dirty": False}
    exp_id = build_exp_id("config-a", "data-a", 7, git)
    assert build_exp_id("config-a", "data-a", 7, git) == exp_id
    assert new_run_id(exp_id) != new_run_id(exp_id)


def test_07_existing_exp_id_creates_new_directory_without_overwriting(tmp_path: Path):
    runs_root = tmp_path / "runs"
    exp_id = "a" * 64
    run_id_1, dir_1 = create_run_dir(runs_root, exp_id)
    marker = dir_1 / "marker.txt"
    marker.write_text("old", encoding="utf-8")
    run_id_2, dir_2 = create_run_dir(runs_root, exp_id)
    assert run_id_1 != run_id_2
    assert dir_1 != dir_2
    assert marker.read_text(encoding="utf-8") == "old"


def test_08_exp_id_reflects_code_state_change():
    clean = build_exp_id("config-a", "data-a", 7, {"commit": "abc", "dirty": False})
    dirty = build_exp_id("config-a", "data-a", 7, {"commit": "abc", "dirty": True})
    other_commit = build_exp_id("config-a", "data-a", 7, {"commit": "def", "dirty": False})
    assert clean != dirty
    assert clean != other_commit


def test_09_profile_formula_and_identity():
    first = generate_profile("TEST-ONLY-0001")
    second = generate_profile("TEST-ONLY-0001")
    other = generate_profile("TEST-ONLY-0002")
    assert first == second
    assert first != other
    meta = first["profile"]
    h = hashlib.sha256("TEST-ONLY-0001".encode("utf-8")).hexdigest()
    assert meta["id"] == "P" + h[:6]
    assert meta["student_id_hash"] == h
    assert meta["base_seed"] == int(h[0:8], 16) % (2**31)
    assert meta["test_only"] is True
    assert meta["profiling"]["batch_sizes"] in PROFILE_BATCH_SIZES
    assert "TEST-ONLY-0001" not in str(first)


def test_10_two_profiles_run_without_code_changes(tmp_path: Path):
    profile_a = _profile_file(tmp_path, "TEST-ONLY-0001")
    profile_b = _profile_file(tmp_path, "TEST-ONLY-0002")
    config_a = load_config(_config_file(tmp_path, profile_a))
    config_b = load_config(_config_file(tmp_path, profile_b))
    model_a = build_model(config_a)
    model_b = build_model(config_b)
    x = torch.randn(2, 3, 32, 32)
    assert model_a(x).shape == (2, 10)
    assert model_b(x).shape == (2, 10)


def test_11_cpu_training_step_works():
    torch.manual_seed(0)
    dataset = TensorDataset(torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,)))
    loader = DataLoader(dataset, batch_size=8, shuffle=False)
    model = SmallCNN(width=8, depth=2, num_classes=10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    metrics, global_step = train_one_epoch(
        model, loader, optimizer, criterion, torch.device("cpu"), global_step=0
    )
    assert math.isfinite(metrics["loss"])
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert global_step == 2
