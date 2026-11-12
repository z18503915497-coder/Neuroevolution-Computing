# -*- coding: utf-8 -*-
"""Grid density estimator for energy models (6.12)."""
from __future__ import annotations

import torch
from torch import Tensor

from .ebm import tail_bound


def grid_centers(step: float = 0.25, low: float = -15.0, high: float = 15.0) -> Tensor:
    """Cell centers covering [low, high]^2; 120 x 120 with step 0.25."""
    count = int(round((high - low) / step))
    axis = low + step * (torch.arange(count, dtype=torch.float64) + 0.5)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


class GridDensityEstimator:
    """Normalized-on-Omega density: p_hat = exp(-E) / Z_hat with Z_hat from the grid."""

    normalized_on_omega = True
    exact_log_prob = False

    def __init__(self, step: float = 0.25, low: float = -15.0, high: float = 15.0):
        self.step = float(step)
        self.low = float(low)
        self.high = float(high)
        self.area = self.step * self.step
        self.centers = grid_centers(self.step, self.low, self.high)

    @staticmethod
    def _model_dtype(energy_fn) -> torch.dtype:
        try:
            return next(energy_fn.parameters()).dtype
        except (AttributeError, StopIteration):
            return torch.float64

    def energy_on_grid(self, energy_fn) -> Tensor:
        centers = self.centers.to(dtype=self._model_dtype(energy_fn))
        with torch.no_grad():
            values = energy_fn(centers)
        return values.to(torch.float64)

    def partition(self, energy_fn) -> tuple[Tensor, Tensor]:
        energies = self.energy_on_grid(energy_fn)
        weights = torch.exp(-energies)
        z_hat = weights.sum() * self.area
        return z_hat, energies

    def density_on_grid(self, energy_fn) -> dict:
        z_hat, energies = self.partition(energy_fn)
        p_hat = torch.exp(-energies) / z_hat
        return {"z_hat": z_hat, "energy": energies, "p_hat": p_hat}

    def log_prob_hat_omega(self, energy_fn, x: Tensor) -> Tensor:
        dtype = self._model_dtype(energy_fn)
        x = torch.as_tensor(x).to(dtype=dtype)
        with torch.no_grad():
            energies = energy_fn(x)
        z_hat, _ = self.partition(energy_fn)
        return -energies.to(torch.float64) - torch.log(z_hat)

    def grid_error(self, energy_fn, target) -> dict:
        """D_grid = (1/M) sum |p_hat(x_j) - p(x_j)| on the grid (6.12)."""
        data = self.density_on_grid(energy_fn)
        true_p = torch.exp(target.log_prob(self.centers))
        dgrid = float((data["p_hat"] - true_p).abs().mean().item())
        return {
            "z_hat": float(data["z_hat"].item()),
            "dgrid": dgrid,
            "grid_points": int(self.centers.shape[0]),
            "area": self.area,
            "normalized_on_omega": True,
        }

    def tail_mass(self, energy_fn, radius: float = 14.0) -> dict:
        """Empirical grid mass outside ||x|| <= R plus the analytic bound (6.3)."""
        data = self.density_on_grid(energy_fn)
        norms = self.centers.norm(dim=-1)
        outside = norms > float(radius)
        weight_total = torch.exp(-data["energy"]).sum()
        mass = float((torch.exp(-data["energy"])[outside].sum() / weight_total).item())
        return {
            "radius": float(radius),
            "empirical_grid_mass_outside": mass,
            "analytic_bound": tail_bound(scale=3.0, rmin=-1.0, radius=float(radius)),
            "note": "analytic bound uses s=3, r_min=-1 in (6.3)",
        }
