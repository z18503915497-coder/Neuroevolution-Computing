# -*- coding: utf-8 -*-
"""Affine coupling flow from Lab 6 (6.9)-(6.11)."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class CouplingLayer(nn.Module):
    """(6.10)-(6.11): y_a = x_a, y_b = x_b * exp(s(x_a)) + t(x_a)."""

    def __init__(
        self,
        dim: int = 2,
        width: int = 64,
        hidden_layers: int = 2,
        scale_limit: float | None = 4.0,
        fixed_s: float | None = None,
        fixed_t: float | None = None,
    ):
        super().__init__()
        if int(dim) % 2 != 0:
            raise ValueError("coupling dim must be even for the equal split")
        self.dim = int(dim)
        self.half = self.dim // 2
        self.scale_limit = None if scale_limit is None else float(scale_limit)
        self.fixed_s = None if fixed_s is None else float(fixed_s)
        self.fixed_t = None if fixed_t is None else float(fixed_t)
        self.s_net = self._mlp(self.half, 1, width, hidden_layers)
        self.t_net = self._mlp(self.half, 1, width, hidden_layers)

    @staticmethod
    def _mlp(input_dim: int, output_dim: int, width: int, hidden_layers: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        last = int(input_dim)
        for _ in range(int(hidden_layers)):
            layers.append(nn.Linear(last, int(width)))
            layers.append(nn.ReLU())
            last = int(width)
        layers.append(nn.Linear(last, int(output_dim)))
        return nn.Sequential(*layers)

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return x[..., : self.half], x[..., self.half :]

    def scale_shift(self, xa: Tensor) -> tuple[Tensor, Tensor]:
        if self.fixed_s is not None:
            s = torch.full_like(xa, self.fixed_s)
        else:
            s = self.s_net(xa)
            if self.scale_limit is not None:
                s = self.scale_limit * torch.tanh(s / self.scale_limit)
        if self.fixed_t is not None:
            t = torch.full_like(xa, self.fixed_t)
        else:
            t = self.t_net(xa)
        return s, t

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        xa, xb = self._split(x)
        s, t = self.scale_shift(xa)
        yb = xb * torch.exp(s) + t
        return torch.cat([xa, yb], dim=-1), s.sum(dim=-1)

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        ya, yb = self._split(y)
        s, t = self.scale_shift(ya)
        xb = (yb - t) * torch.exp(-s)
        return torch.cat([ya, xb], dim=-1), -s.sum(dim=-1)


class Swap(nn.Module):
    """Fixed coordinate swap: invertible, log|det J| = 0."""

    def __init__(self, dim: int = 2):
        super().__init__()
        self.dim = int(dim)
        self.register_buffer("perm", torch.arange(self.dim - 1, -1, -1))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return x[..., self.perm], torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        return y[..., self.perm], torch.zeros(y.shape[:-1], dtype=y.dtype, device=y.device)


class NormalizingFlow(nn.Module):
    """K_f coupling layers with K_f - 1 swaps between them."""

    supports_exact_log_prob = True

    def __init__(
        self,
        dim: int = 2,
        num_layers: int = 8,
        width: int = 64,
        hidden_layers: int = 2,
        scale_limit: float = 4.0,
        swap_between: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.num_layers = int(num_layers)
        self.swap_between = bool(swap_between)
        modules: list[nn.Module] = []
        for index in range(self.num_layers):
            modules.append(
                CouplingLayer(
                    dim=self.dim,
                    width=width,
                    hidden_layers=hidden_layers,
                    scale_limit=scale_limit,
                )
            )
            if self.swap_between and index < self.num_layers - 1:
                modules.append(Swap(self.dim))
        self.modules_list = nn.ModuleList(modules)

    def coupling_layers(self) -> list[CouplingLayer]:
        return [module for module in self.modules_list if isinstance(module, CouplingLayer)]

    def base_distribution(self, z: Tensor) -> torch.distributions.Distribution:
        return torch.distributions.Independent(
            torch.distributions.Normal(torch.zeros_like(z), torch.ones_like(z)), 1
        )

    def forward_transform(self, x: Tensor) -> tuple[Tensor, Tensor]:
        z = x
        logdet = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        for module in self.modules_list:
            z, term = module(z)
            logdet = logdet + term
        return z, logdet

    def inverse_transform(self, z: Tensor) -> Tensor:
        x = z
        for module in reversed(self.modules_list):
            x, _ = module.inverse(x)
        return x

    def log_prob(self, x: Tensor) -> Tensor:
        z, logdet = self.forward_transform(x)
        return self.base_distribution(z).log_prob(z) + logdet

    def sample(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        reference = next(self.parameters())
        z = torch.randn(
            (int(n), self.dim),
            generator=generator,
            dtype=reference.dtype,
            device=reference.device,
        )
        return self.inverse_transform(z)

    def coupling_logdet_sum(self, x: Tensor) -> Tensor:
        """Sum of s_theta values along the forward pass (the analytic log-determinant)."""
        z = x
        total = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        for module in self.modules_list:
            z, term = module(z)
            if isinstance(module, CouplingLayer):
                total = total + term
        return total

    def logdet_autograd(self, x: Tensor) -> Tensor:
        """Per-point log|det J| built column-wise with torch.autograd.grad."""
        single = x.dim() == 1
        points = x.unsqueeze(0) if single else x
        values = []
        for point in points:
            base = point.detach().clone().requires_grad_(True)
            columns = []
            for output_index in range(self.dim):
                y, _ = self.forward_transform(base.unsqueeze(0))
                (grad,) = torch.autograd.grad(y[0, output_index], base, retain_graph=True)
                columns.append(grad)
            jacobian = torch.stack(columns, dim=0)
            values.append(torch.log(torch.abs(torch.linalg.det(jacobian))))
        result = torch.stack(values)
        return result[0] if single else result

    def num_parameters(self) -> int:
        return int(sum(parameter.numel() for parameter in self.parameters()))
