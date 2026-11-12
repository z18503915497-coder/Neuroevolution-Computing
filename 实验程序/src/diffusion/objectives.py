# -*- coding: utf-8 -*-
"""Training target and L_simple (7.6)."""
from __future__ import annotations

import torch
from torch import Tensor


def epsilon_mse(prediction: Tensor, target: Tensor) -> Tensor:
    return ((prediction - target) ** 2).flatten(1).mean()
