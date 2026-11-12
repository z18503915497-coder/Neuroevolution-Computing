# -*- coding: utf-8 -*-
"""Lab 4 identity regression: augmentation changes must change EXP_ID."""
from __future__ import annotations

import copy

from src.config import config_hash, experiment_conditions_hash, materialize_runtime_conditions
from src.engine.manifest import build_exp_id
from src.train_lab4 import load_lab4_config


def test_augmentation_changes_condition_and_exp_id():
    base = load_lab4_config("configs/lab4_e2.yaml")
    first = copy.deepcopy(base)
    materialize_runtime_conditions(
        first,
        {
            "mode": "simclr",
            "augmentations": [
                {"name": "random_resized_crop", "p": 1.0},
                {"name": "color_jitter", "p": 0.8},
                {"name": "blur", "p": 0.5},
            ],
            "removed_augmentations": [],
            "subset": None,
        },
    )
    second = copy.deepcopy(base)
    materialize_runtime_conditions(
        second,
        {
            "mode": "simclr",
            "augmentations": [
                {"name": "color_jitter", "p": 0.8},
                {"name": "blur", "p": 0.5},
            ],
            "removed_augmentations": ["random_resized_crop"],
            "subset": None,
        },
    )
    assert config_hash(first) != config_hash(second)
    assert experiment_conditions_hash(first) != experiment_conditions_hash(second)
    git_state = {"commit": "abc", "dirty": False, "code_fingerprint": "def"}
    first_id = build_exp_id(experiment_conditions_hash(first), "data", 1, git_state)
    second_id = build_exp_id(experiment_conditions_hash(second), "data", 1, git_state)
    assert first_id != second_id
