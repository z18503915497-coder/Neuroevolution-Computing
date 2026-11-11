from __future__ import annotations

import math

import pytest
import torch

from src.data.synthetic_sequence import (
    CONTENT_SIZE,
    EMPTY,
    KEY,
    NEEDLE,
    QUERY,
    VALUE,
    generate_sequences,
    load_sequence_dataset,
    prepare_dataset,
)
from src.diagnostics.attention_stats import attention_sanity, summarize_attention
from src.lab3_common import load_lab3_config
from src.models.sequence import LearnedAbsolute, Rotary, SequenceTransformer, Sinusoidal


def _small_model(position_mode="none", backend="math", d=32, heads=4, depth=1, max_len=16):
    return SequenceTransformer(
        vocab_size=69,
        num_classes=64,
        d=d,
        heads=heads,
        depth=depth,
        mlp_ratio=2,
        max_len=max_len,
        position_mode=position_mode,
        position_rule="P2",
        attention_backend=backend,
        seed=7,
    )


# ---------- PDF test 1: row sums and forbidden weights ----------
def test_attention_rows_sum_to_one_and_forbidden_weights_are_zero():
    torch.manual_seed(0)
    model = _small_model().eval()
    tokens = torch.randint(0, 69, (2, 8))
    positions = torch.arange(8)
    allowed = (positions[:, None] - positions[None, :]).abs() <= 2
    additive = torch.where(allowed, torch.zeros(8, 8), torch.full((8, 8), float("-inf")))
    with torch.no_grad():
        _, weights = model(tokens, mask=additive, return_attention=True)
    sanity = attention_sanity(weights, allowed)
    assert sanity["max_row_sum_error"] < 1e-5
    assert sanity["max_forbidden_mass"] < 1e-7


# ---------- PDF test 2: permutation equivariance without position or mask ----------
def test_no_position_permutation_equivariance():
    torch.manual_seed(1)
    model = _small_model(position_mode="none").eval()
    tokens = torch.randint(0, 69, (2, 10))
    permutation = torch.randperm(10)
    with torch.no_grad():
        base = model(tokens)
        permuted = model(tokens[:, permutation])
    assert torch.allclose(permuted, base[:, permutation], atol=1e-5, rtol=0.0)


# ---------- PDF test 3: sinusoidal formula beyond L0 ----------
def test_sinusoidal_matches_formula_beyond_train_max():
    d = 32
    module = Sinusoidal(d=d)
    positions = torch.tensor([0, 7, 256, 1000], dtype=torch.long)
    x = torch.zeros(1, len(positions), d)
    output = module(x, positions)[0]
    assert output.shape == (len(positions), d)
    for row, m in enumerate(positions.tolist()):
        for i in range(d // 2):
            angle = m / (10000.0 ** (2 * i / d))
            assert abs(float(output[row, 2 * i]) - math.sin(angle)) < 1e-5
            assert abs(float(output[row, 2 * i + 1]) - math.cos(angle)) < 1e-5


# ---------- PDF test 4: RoPE shapes and relative dot product ----------
def test_rope_preserves_shapes_and_depends_on_position_difference():
    torch.manual_seed(2)
    module = Rotary(head_dim=16)
    q = torch.randn(2, 4, 10, 16)
    k = torch.randn(2, 4, 10, 16)
    positions = torch.arange(10)
    q_rot, k_rot = module.apply_rotary(q, k, positions)
    assert q_rot.shape == q.shape and k_rot.shape == k.shape

    q0 = torch.randn(1, 1, 1, 16)
    k0 = torch.randn(1, 1, 1, 16)

    def dot(position_q: int, position_k: int) -> float:
        rotated_q, _ = module.apply_rotary(q0, k0, torch.tensor([position_q]))
        _, rotated_k = module.apply_rotary(q0, k0, torch.tensor([position_k]))
        return float((rotated_q * rotated_k).sum().item())

    assert abs(dot(3, 7) - dot(13, 17)) < 1e-5
    assert abs(dot(3, 7) - dot(4, 8)) < 1e-5


# ---------- PDF test 5: P2 at L = Lmax returns the original table ----------
def test_p2_identity_at_train_max():
    module = LearnedAbsolute(max_len=16, d=32, rule="P2", seed=3)
    x = torch.zeros(1, 16, 32)
    output = module(x, torch.arange(16))
    assert torch.allclose(output[0], module.weight, atol=1e-6, rtol=0.0)


# ---------- PDF test 6: generator reproducibility, one query key, one needle ----------
def test_generator_reproducibility_retrieval_and_needle():
    first = generate_sequences("retrieval", 64, 32, seed=123)
    second = generate_sequences("retrieval", 64, 32, seed=123)
    assert torch.equal(first["tokens"], second["tokens"])
    assert torch.equal(first["targets"], second["targets"])
    assert torch.equal(first["source_positions"], second["source_positions"])
    for row in range(first["tokens"].shape[0]):
        tokens = first["tokens"][row]
        query_key = int(tokens[-1])
        key_occurrences = int(((tokens[:-1] == KEY) & (tokens[1:] == query_key)).sum().item())
        assert key_occurrences == 1
        source = int(first["source_positions"][row])
        assert source > 0 and int(tokens[source - 1]) == VALUE
        assert int(first["targets"][row, -1]) == int(tokens[source])

    needle = generate_sequences("needle", 64, 32, seed=123)
    needle_again = generate_sequences("needle", 64, 32, seed=123)
    assert torch.equal(needle["tokens"], needle_again["tokens"])
    for row in range(needle["tokens"].shape[0]):
        tokens = needle["tokens"][row]
        assert int((tokens == NEEDLE).sum().item()) == 1
        assert int(tokens[-1]) == QUERY
        source = int(needle["source_positions"][row])
        assert source > 0 and int(tokens[source - 1]) == NEEDLE
        assert int(needle["targets"][row, -1]) == int(tokens[source])


# ---------- Extra: test length does not change saved training sequences ----------
def test_on_the_fly_manifest_does_not_require_saved_train_files(tmp_path):
    manifest = prepare_dataset(
        tmp_path / "data",
        task="needle",
        train_max=8,
        base_seed=7,
        train_seeds=[1],
        save_train=False,
        train_per_length=2,
        val_count=4,
        cal_count=2,
        test_count=4,
        test_lengths=[8, 16],
    )
    assert manifest["train_generation"] == "on_the_fly"
    assert manifest["train_seeds"] == [1]
    assert "train_s1" not in manifest["files"]
    assert "val" in manifest["files"] and "test_8" in manifest["files"]


def test_test_length_does_not_change_train_sequences(tmp_path):
    common = dict(task="needle", train_max=16, base_seed=999, train_seeds=[1], train_per_length=2, val_count=4, cal_count=2, test_count=4)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first = prepare_dataset(first_dir, test_lengths=[16, 32], **common)
    second = prepare_dataset(second_dir, test_lengths=[16, 64], **common)
    first_train = load_sequence_dataset(first_dir / "train_s1.pt")
    second_train = load_sequence_dataset(second_dir / "train_s1.pt")
    assert torch.equal(first_train["tokens"], second_train["tokens"])
    assert first["files"]["train_s1"]["fingerprint"] == second["files"]["train_s1"]["fingerprint"]
    assert first["files"]["val"]["fingerprint"] == second["files"]["val"]["fingerprint"]


# ---------- Extra: data roles and profile ----------
def test_profile_lab3_fields_and_config_merge():
    config = load_lab3_config("configs/lab3_e1.yaml")
    assert config["lab3"]["task"] in {"copy", "retrieval", "needle"}
    assert int(config["lab3"]["train_max"]) in {64, 128, 256}
    assert int(config["model"]["depth"]) in {2, 4}
    assert config["model"]["depth"] == config["profile"]["lab3_depth"]
    assert config["model"]["max_len"] == config["profile"]["lab3_train_max"]


def test_uniform_attention_entropy_equals_log_length():
    length = 16
    attention = [torch.full((2, 1, length, length), 1.0 / length)]
    summary = summarize_attention(attention)
    entropy = summary["blocks"][0]["heads"][0]["entropy"]
    assert abs(entropy - math.log(length)) < 1e-5
