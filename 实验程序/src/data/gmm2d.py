# -*- coding: utf-8 -*-
"""2D Gaussian-mixture target for Lab 7 (section 6)."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import torch
from torch import Tensor

TRAIN_SEED = 701
VAL_SEED = 702
TEST_SEED = 703
TRAIN_SIZE = 20000
VAL_SIZE = 5000
TEST_SIZE = 5000


@dataclass(frozen=True)
class Standardizer:
    mean: float
    std: float

    def standardize(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    def unstandardize(self, x: Tensor) -> Tensor:
        return x * self.std + self.mean

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std}


@dataclass(frozen=True)
class GMM2DTarget:
    num_modes: int
    rho: float
    rare_weight: float

    @property
    def centers(self) -> Tensor:
        angles = 2.0 * math.pi * torch.arange(self.num_modes, dtype=torch.float64) / self.num_modes
        return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)

    @property
    def weights(self) -> Tensor:
        other = (1.0 - self.rare_weight) / (self.num_modes - 1)
        weights = torch.full((self.num_modes,), other, dtype=torch.float64)
        weights[0] = self.rare_weight
        return weights

    def sample(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        modes = torch.multinomial(
            self.weights, int(n), replacement=True, generator=generator
        )
        noise = torch.randn((int(n), 2), generator=generator, dtype=torch.float64)
        return self.centers[modes] + self.rho * noise

    def log_prob(self, x: Tensor) -> Tensor:
        x = torch.as_tensor(x, dtype=torch.float64)
        diff = x.unsqueeze(-2) - self.centers
        sq = (diff**2).sum(-1)
        log_component = -0.5 * sq / (self.rho**2) - math.log(2.0 * math.pi * self.rho**2)
        log_weights = torch.log(self.weights)
        return torch.logsumexp(log_component + log_weights, dim=-1)

    def mode_id(self, x: Tensor) -> Tensor:
        """Nearest center if distance < 3 rho, otherwise the external category M."""
        x = torch.as_tensor(x, dtype=torch.float64)
        diff = x.unsqueeze(-2) - self.centers
        dist = (diff**2).sum(-1).sqrt()
        best_dist, best = dist.min(dim=-1)
        return torch.where(
            best_dist < 3.0 * self.rho,
            best,
            torch.full_like(best, self.num_modes),
        ).to(torch.long)

    def _log_pt_standardized(
        self, x: Tensor, alpha_bar: Tensor, standardizer: Standardizer
    ) -> Tensor:
        """log p_t for the noised standardized mixture (7.15)."""
        ab = torch.as_tensor(alpha_bar, dtype=torch.float64).reshape(-1, 1)
        centers_std = (self.centers - standardizer.mean) / standardizer.std
        rho_std = self.rho / standardizer.std
        means = ab.sqrt().unsqueeze(-1) * centers_std.unsqueeze(0)
        var = ab * rho_std**2 + (1.0 - ab)
        diff = x.unsqueeze(-2) - means
        log_component = -0.5 * (diff**2).sum(-1) / var - torch.log(2.0 * math.pi * var)
        log_weights = torch.log(self.weights).unsqueeze(0)
        return torch.logsumexp(log_component + log_weights, dim=-1)

    def exact_score_standardized(
        self, x: Tensor, alpha_bar: Tensor, standardizer: Standardizer
    ) -> Tensor:
        """Gradient of log p_t in standardized coordinates (7.15)."""
        with torch.enable_grad():
            point = x.detach().clone().requires_grad_(True)
            log_p = self._log_pt_standardized(point, alpha_bar, standardizer)
            (grad,) = torch.autograd.grad(log_p.sum(), point)
        return grad.detach()

    def pt_density_standardized(
        self, x: Tensor, alpha_bar: Tensor, standardizer: Standardizer
    ) -> Tensor:
        with torch.no_grad():
            return torch.exp(self._log_pt_standardized(x, alpha_bar, standardizer))


def _fingerprint(x: Tensor) -> str:
    return hashlib.sha256(x.double().contiguous().numpy().tobytes()).hexdigest()


def make_datasets(target: GMM2DTarget) -> dict:
    splits = {}
    for role, seed, size in (
        ("train", TRAIN_SEED, TRAIN_SIZE),
        ("val", VAL_SEED, VAL_SIZE),
        ("test", TEST_SEED, TEST_SIZE),
    ):
        generator = torch.Generator().manual_seed(int(seed))
        splits[role] = target.sample(size, generator)
    train = splits["train"]
    standardizer = Standardizer(
        mean=float(train.mean().item()), std=float(train.std(unbiased=False).item())
    )
    payload = {
        "target": "gmm2d",
        "num_modes": target.num_modes,
        "rho": target.rho,
        "rare_weight": target.rare_weight,
        "centers": target.centers.tolist(),
        "weights": target.weights.tolist(),
        "generator_seeds": {"train": TRAIN_SEED, "val": VAL_SEED, "test": TEST_SEED},
        "counts": {"train": TRAIN_SIZE, "val": VAL_SIZE, "test": TEST_SIZE},
        "standardizer": standardizer.to_dict(),
        "sha256": {role: _fingerprint(values) for role, values in splits.items()},
    }
    payload["data_fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"target": target, "splits": splits, "standardizer": standardizer, "meta": payload}


def load_or_create_datasets(target: GMM2DTarget, root) -> dict:
    from pathlib import Path

    import numpy as np

    datasets = make_datasets(target)
    signature = f"M{target.num_modes}_rho{target.rho:g}_p{target.rare_weight:g}"
    root = Path(root) / signature
    root.mkdir(parents=True, exist_ok=True)
    for role, values in datasets["splits"].items():
        path = root / f"gmm2d_{role}_seed{datasets['meta']['generator_seeds'][role]}.npz"
        if path.is_file():
            cached = torch.from_numpy(np.load(path)["x"]).double()
            if cached.shape != values.shape or not torch.equal(cached, values):
                raise RuntimeError(f"cached Lab 7 data does not match regenerated data: {path}")
        else:
            np.savez_compressed(path, x=values.numpy())
    return datasets
