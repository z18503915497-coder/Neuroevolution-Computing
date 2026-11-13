# -*- coding: utf-8 -*-
"""Lab 9 profile fields: exact lab_pick slices, privacy and config carry-over."""
from __future__ import annotations

import hashlib

import pytest

from src.config import apply_profile
from src.profile_gen import (
    LAB9_ENCODERS,
    LAB9_GATES,
    LAB9_P_DROPS,
    LAB9_VISUAL_ENCODERS,
    generate_lab9_fields,
    lab_pick,
)


def test_lab9_lab_pick_slices_match_pdf():
    sid = "TEST-LAB9-0001"
    hk = hashlib.sha256(f"{sid}:lab9".encode("utf-8")).hexdigest()
    fields = generate_lab9_fields(sid)
    assert fields["lab9_visual_encoder"] == LAB9_VISUAL_ENCODERS[int(hk[0:2], 16) % 3]
    assert fields["lab9_encoder"] == LAB9_ENCODERS[int(hk[0:2], 16) % 2]
    assert fields["lab9_p_drop"] == LAB9_P_DROPS[int(hk[2:4], 16) % 3]
    assert fields["lab9_gate"] == LAB9_GATES[int(hk[4:6], 16) % 2]


def test_lab9_fields_are_valid_and_deterministic():
    sid = "TEST-LAB9-0002"
    a = generate_lab9_fields(sid)
    b = generate_lab9_fields(sid)
    assert a == b
    assert a["lab9_visual_encoder"] in LAB9_VISUAL_ENCODERS
    assert a["lab9_encoder"] in LAB9_ENCODERS
    assert a["lab9_p_drop"] in LAB9_P_DROPS
    assert a["lab9_gate"] in LAB9_GATES


def test_lab9_profile_does_not_store_student_id():
    sid = "TEST-LAB9-PRIVACY-0001"
    fields = generate_lab9_fields(sid)
    assert sid not in repr(fields)
    assert "student_id" not in fields


def test_lab9_fields_are_carried_into_resolved_profile_section():
    fields = generate_lab9_fields("TEST-LAB9-0003")
    config = {
        "experiment": {"seed": 0},
        "data": {},
        "model": {"width": 48, "depth": 5},
        "train": {"batch_size": 64},
        "optimizer": {"name": "sgd"},
        "scheduler": {"name": "cosine"},
        "profile": {},
    }
    profile = {
        "profile": {
            "id": "Ptest01",
            "student_id_hash": "0" * 64,
            "base_seed": 7,
            **fields,
        }
    }
    apply_profile(config, profile)
    for key, value in fields.items():
        assert config["profile"][key] == value


def test_lab9_empty_student_id_is_rejected():
    with pytest.raises(ValueError):
        generate_lab9_fields("   ")


def test_lab9_encoder_and_visual_encoder_share_the_same_slice():
    # The PDF uses 0:2 for both fields; only the option lists differ.
    sid = "TEST-LAB9-0004"
    hk = hashlib.sha256(f"{sid}:lab9".encode("utf-8")).hexdigest()
    index = int(hk[0:2], 16)
    assert lab_pick(sid, 9, 0, 2, LAB9_VISUAL_ENCODERS) == LAB9_VISUAL_ENCODERS[index % 3]
    assert lab_pick(sid, 9, 0, 2, LAB9_ENCODERS) == LAB9_ENCODERS[index % 2]
