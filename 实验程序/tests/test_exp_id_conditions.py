from __future__ import annotations

from copy import deepcopy

from src.config import config_hash, experiment_conditions_hash
from src.engine.manifest import build_exp_id


def _base_config() -> dict:
    return {
        "experiment": {"name": "lab0_test", "seed": 7},
        "optimizer": {"lr": 0.001},
        "train": {"epochs": 2},
    }


def test_condition_hash_excludes_only_run_seed():
    first = _base_config()
    second = deepcopy(first)
    second["experiment"]["seed"] = 8
    assert config_hash(first) != config_hash(second)
    assert experiment_conditions_hash(first) == experiment_conditions_hash(second)


def test_condition_hash_changes_with_real_condition():
    first = _base_config()
    second = deepcopy(first)
    second["optimizer"]["lr"] = 0.002
    assert experiment_conditions_hash(first) != experiment_conditions_hash(second)


def test_e2_seeds_share_conditions_but_have_distinct_exp_ids():
    config = _base_config()
    condition_hash = experiment_conditions_hash(config)
    git_state = {
        "commit": "abc",
        "dirty": False,
        "code_fingerprint": "code-a",
    }
    ids = {
        build_exp_id(condition_hash, "data-a", seed, git_state)
        for seed in [7, 8, 9, 10, 11]
    }
    assert len(ids) == 5
    assert build_exp_id(condition_hash, "data-a", 7, git_state) in ids


def test_different_dirty_code_fingerprints_change_exp_id():
    config = _base_config()
    condition_hash = experiment_conditions_hash(config)
    base = {"commit": "abc", "dirty": True}
    first = build_exp_id(condition_hash, "data-a", 7, {**base, "code_fingerprint": "code-a"})
    second = build_exp_id(condition_hash, "data-a", 7, {**base, "code_fingerprint": "code-b"})
    same = build_exp_id(condition_hash, "data-a", 7, {**base, "code_fingerprint": "code-a"})
    assert first != second
    assert first == same


def test_exp_id_does_not_use_run_specific_metadata():
    config = _base_config()
    condition_hash = experiment_conditions_hash(config)
    first = build_exp_id(
        condition_hash,
        "data-a",
        7,
        {"commit": "abc", "dirty": False, "code_fingerprint": "code-a"},
    )
    second = build_exp_id(
        condition_hash,
        "data-a",
        7,
        {
            "commit": "abc",
            "dirty": False,
            "code_fingerprint": "code-a",
            "run_time": "ignored",
            "machine": "ignored",
        },
    )
    assert first == second
