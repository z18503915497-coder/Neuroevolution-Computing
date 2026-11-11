# -*- coding: utf-8 -*-
"""Positional representation registry for Lab 3."""
from __future__ import annotations

import math

import torch
from torch import nn


class PositionOutOfRange(ValueError):
    pass


class PositionModule(nn.Module):
    mode = "none"

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        return x

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor | None = None):
        return q, k

    def describe(self) -> dict:
        return {"mode": self.mode}


class NoPosition(PositionModule):
    mode = "none"


class LearnedAbsolute(PositionModule):
    mode = "learned"

    def __init__(self, max_len: int, d: int, rule: str = "P2", seed: int = 0):
        super().__init__()
        if max_len <= 0:
            raise ValueError("max_len must be positive")
        self.max_len = int(max_len)
        self.d = int(d)
        self.rule = str(rule).upper()
        if self.rule not in {"P1", "P2", "P3"}:
            raise ValueError(f"unknown learned position rule: {rule}")
        self.weight = nn.Parameter(torch.empty(self.max_len, self.d))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        extra = torch.empty(self.max_len, self.d)
        generator = torch.Generator().manual_seed(int(seed) + 911)
        extra.normal_(mean=0.0, std=0.02, generator=generator)
        self.register_buffer("extra", extra, persistent=True)

    def _positions(self, length: int, positions: torch.Tensor | None, device) -> torch.Tensor:
        if positions is None:
            return torch.arange(length, device=device, dtype=torch.long)
        return positions.to(device=device, dtype=torch.long)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        length = x.shape[1]
        positions = self._positions(length, positions, x.device)
        if length <= self.max_len:
            table = self.weight[:length]
            return x + table[positions]
        if self.rule == "P3":
            raise PositionOutOfRange(f"learned table has only {self.max_len} rows")
        if self.rule == "P1":
            if length > 2 * self.max_len:
                raise PositionOutOfRange("P1 extension supports only L <= 2*Lmax")
            table = torch.cat([self.weight, self.extra], dim=0)
            return x + table[positions]
        # P2 interpolation into the trained range; L == max_len is handled above
        t = positions.to(dtype=torch.float32) * (self.max_len - 1) / (length - 1)
        lower = torch.floor(t).to(dtype=torch.long)
        upper = torch.clamp(torch.ceil(t).to(dtype=torch.long), max=self.max_len - 1)
        alpha = (t - lower.to(dtype=torch.float32)).unsqueeze(-1)
        table = (1.0 - alpha) * self.weight[lower] + alpha * self.weight[upper]
        return x + table

    def describe(self) -> dict:
        return {"mode": self.mode, "table_size": self.max_len, "rule": self.rule}


class Sinusoidal(PositionModule):
    mode = "sinusoidal"

    def __init__(self, d: int):
        super().__init__()
        if d % 2 != 0:
            raise ValueError("sinusoidal encoding requires an even width")
        self.d = int(d)

    def _encoding(self, positions: torch.Tensor) -> torch.Tensor:
        positions = positions.to(dtype=torch.float64)
        index = torch.arange(0, self.d, 2, device=positions.device, dtype=torch.float64)
        div = torch.exp(-math.log(10000.0) * index / self.d)
        angles = positions.unsqueeze(1) * div.unsqueeze(0)
        pe = torch.zeros((positions.numel(), self.d), device=positions.device, dtype=torch.float64)
        pe[:, 0::2] = torch.sin(angles)
        pe[:, 1::2] = torch.cos(angles)
        return pe

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        length = x.shape[1]
        if positions is None:
            positions = torch.arange(length, device=x.device, dtype=torch.long)
        pe = self._encoding(positions.to(device=x.device, dtype=torch.long))
        return x + pe.unsqueeze(0).to(dtype=x.dtype)

    def describe(self) -> dict:
        return {"mode": self.mode, "base": 10000.0}


class Rotary(PositionModule):
    mode = "rope"

    def __init__(self, head_dim: int, max_len: int | None = None):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")
        self.head_dim = int(head_dim)
        self.max_len = None if max_len is None else int(max_len)
        index = torch.arange(0, self.head_dim // 2, dtype=torch.float32)
        self.register_buffer("inv_freq", 10000.0 ** (-2.0 * index / self.head_dim), persistent=True)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        even = x[..., 0::2]
        odd = x[..., 1::2]
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).reshape_as(x)

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor | None = None):
        length = q.shape[-2]
        if positions is None:
            positions = torch.arange(length, device=q.device, dtype=torch.long)
        else:
            positions = positions.to(device=q.device, dtype=torch.long)
        angles = positions.to(dtype=torch.float32).unsqueeze(1) * self.inv_freq.unsqueeze(0)
        cos = torch.cos(angles).to(dtype=q.dtype).view(1, 1, length, -1)
        sin = torch.sin(angles).to(dtype=q.dtype).view(1, 1, length, -1)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)

    def describe(self) -> dict:
        return {"mode": self.mode, "head_dim": self.head_dim, "max_len": self.max_len}


def build_position_module(
    mode: str,
    *,
    d: int,
    max_len: int,
    rule: str = "P2",
    seed: int = 0,
    head_dim: int | None = None,
) -> PositionModule:
    mode = str(mode).lower()
    if mode in {"none", "no_position", "identity"}:
        return NoPosition()
    if mode in {"learned", "absolute", "learned_absolute"}:
        return LearnedAbsolute(max_len=max_len, d=d, rule=rule, seed=seed)
    if mode in {"sinusoidal", "sin", "sine"}:
        return Sinusoidal(d=d)
    if mode in {"rope", "rotary"}:
        return Rotary(head_dim=head_dim or d, max_len=max_len)
    raise ValueError(f"unknown position mode: {mode}")
