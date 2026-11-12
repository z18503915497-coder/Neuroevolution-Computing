# -*- coding: utf-8 -*-
"""Langevin sampler (6.6) and replay buffer (6.8)."""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor


def reflect_into_domain(x: Tensor, domain: tuple[float, float]) -> Tensor:
    """Reflect coordinates into [low, high] with the triangle-wave map."""
    low, high = float(domain[0]), float(domain[1])
    width = high - low
    period = 2.0 * width
    t = torch.remainder(x - low, period)
    t = torch.where(t > width, period - t, t)
    return t + low


def langevin_sample(
    energy_fn,
    x0: Tensor,
    eta: float,
    temperature: float,
    steps: int,
    boundary: str | None = "reflect",
    domain: tuple[float, float] | None = None,
    generator: torch.Generator | None = None,
    record_trajectory: bool = True,
    keep_graph: bool = False,
) -> tuple[Tensor, list[Tensor]]:
    """(6.6) with sigma^2 = 2 eta T computed inside; no free sigma argument."""
    eta = float(eta)
    temperature = float(temperature)
    if eta <= 0.0:
        raise ValueError("eta must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    sigma = math.sqrt(2.0 * eta * temperature)
    x = x0.detach().clone()
    trajectory: list[Tensor] = [x.detach().clone()] if record_trajectory else []
    for _ in range(int(steps)):
        if keep_graph:
            x = x.detach().requires_grad_(True)
        else:
            x = x.detach().clone().requires_grad_(True)
        energy = energy_fn(x).sum()
        (grad,) = torch.autograd.grad(energy, x)
        noise = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
        x = x.detach() - eta * grad.detach() + sigma * noise
        if boundary == "reflect" and domain is not None:
            x = reflect_into_domain(x, domain)
        if record_trajectory:
            trajectory.append(x.detach().clone())
    return x.detach(), trajectory


@dataclass
class BufferState:
    points: Tensor
    size: int
    generator_state: Tensor


class ReplayBuffer:
    """Capacity-limited replay buffer with random-cell eviction and its own RNG."""

    def __init__(
        self,
        capacity: int = 10000,
        prestart: float = 0.05,
        *,
        dim: int = 2,
        seed: int = 0,
    ):
        self.capacity = int(capacity)
        self.prestart = float(prestart)
        self.dim = int(dim)
        self.points = torch.zeros((self.capacity, self.dim), dtype=torch.float32)
        self.size = 0
        self.generator = torch.Generator().manual_seed(int(seed))

    def _random_normal(self, n: int, dtype=torch.float32) -> Tensor:
        return torch.randn((int(n), self.dim), generator=self.generator, dtype=dtype)

    def sample_initial(self, batch_size: int, init_scale: float = 1.0) -> Tensor:
        """(6.8): uniform replay with probability 1 - prestart, fresh noise otherwise."""
        batch_size = int(batch_size)
        starts = self._random_normal(batch_size) * float(init_scale)
        if self.size == 0:
            return starts
        use_random = torch.rand(batch_size, generator=self.generator) < self.prestart
        if bool(use_random.all()):
            return starts
        indices = torch.randint(0, self.size, (batch_size,), generator=self.generator)
        replay = self.points[indices].clone()
        use_random = use_random.unsqueeze(-1)
        return torch.where(use_random, starts, replay)

    def push(self, values: Tensor) -> None:
        values = values.detach().to(self.points.dtype)
        n = int(values.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self.points.copy_(values[-self.capacity :])
            self.size = self.capacity
            return
        room = self.capacity - self.size
        if room > 0:
            take = min(room, n)
            self.points[self.size : self.size + take] = values[:take]
            self.size += take
            values = values[take:]
            n = int(values.shape[0])
        if n > 0:
            indices = torch.randint(0, self.capacity, (n,), generator=self.generator)
            self.points[indices] = values

    def state_dict(self) -> BufferState:
        return BufferState(
            points=self.points.clone(),
            size=int(self.size),
            generator_state=self.generator.get_state().clone(),
        )

    def load_state_dict(self, state: BufferState | dict) -> None:
        if isinstance(state, dict):
            state = BufferState(
                points=state["points"],
                size=int(state["size"]),
                generator_state=state["generator_state"],
            )
        self.points.copy_(state.points)
        self.size = int(state.size)
        self.generator.set_state(state.generator_state.clone())


def count_mode_switches(trajectory: list[Tensor], mode_fn) -> Tensor:
    """Number of mode-id changes along each chain (trajectory includes x0)."""
    labels = torch.stack([mode_fn(point) for point in trajectory], dim=0)
    changes = (labels[1:] != labels[:-1]).sum(dim=0)
    return changes.to(torch.long)


def trajectory_diagnostics(trajectory: list[Tensor], energy_fn, mode_fn) -> dict:
    """DK, energy along the trajectory and mode-switch counts required by Task 2.6."""
    x0 = trajectory[0]
    xk = trajectory[-1]
    dk = float(((xk - x0) ** 2).sum(dim=-1).mean().item())
    with torch.no_grad():
        energies = torch.stack([energy_fn(point) for point in trajectory], dim=0)
    switches = count_mode_switches(trajectory, mode_fn)
    return {
        "dk": dk,
        "energy_mean": float(energies.mean().item()),
        "energy_final_mean": float(energies[-1].mean().item()),
        "energy_initial_mean": float(energies[0].mean().item()),
        "mode_switches_mean": float(switches.to(torch.float64).mean().item()),
        "mode_switches_max": int(switches.max().item()),
        "mode_switch_fraction": float((switches > 0).to(torch.float64).mean().item()),
    }


def clone_buffer_state(state: BufferState) -> BufferState:
    return copy.deepcopy(state)
