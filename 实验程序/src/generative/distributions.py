# -*- coding: utf-8 -*-
"""2D Gaussian-mixture targets from Lab 6 section 7 (equal weights, no standardization)."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

import torch
from torch import Tensor

DOMAIN_LOW = -15.0
DOMAIN_HIGH = 15.0
MODES_OUTSIDE = -1


def _eight_gaussian_centers() -> list[tuple[float, float]]:
    return [
        (
            3.0 * math.cos(2.0 * math.pi * m / 8.0),
            3.0 * math.sin(2.0 * math.pi * m / 8.0),
        )
        for m in range(8)
    ]


TARGET_SPECS: dict[str, dict] = {
    "two_blobs": {"centers": [(-2.0, 0.0), (2.0, 0.0)], "sigma": 0.3},
    "eight_gaussians": {"centers": _eight_gaussian_centers(), "sigma": 0.2},
    "four_corners": {
        "centers": [(-2.5, -2.5), (-2.5, 2.5), (2.5, -2.5), (2.5, 2.5)],
        "sigma": 0.3,
    },
    "three_blobs": {
        "centers": [(0.0, 2.5), (-2.2, -1.3), (2.2, -1.3)],
        "sigma": 0.25,
    },
}

TRAIN_SEED = 601
VAL_SEED = 602
TEST_SEED = 603
TRAIN_SIZE = 20000
VAL_SIZE = 5000
TEST_SIZE = 5000


@dataclass(frozen=True)
class MixtureTarget:
    name: str
    centers: Tensor
    sigma: float
    domain_low: float = DOMAIN_LOW
    domain_high: float = DOMAIN_HIGH

    @property
    def num_modes(self) -> int:
        return int(self.centers.shape[0])

    @property
    def domain(self) -> tuple[float, float]:
        return (self.domain_low, self.domain_high)

    def log_prob(self, x: Tensor) -> Tensor:
        """Exact log density of the equal-weight mixture."""
        x = torch.as_tensor(x, dtype=torch.float64)
        diff = x.unsqueeze(-2) - self.centers.double()
        sq = (diff**2).sum(-1)
        log_component = -0.5 * sq / (self.sigma**2) - math.log(2.0 * math.pi * self.sigma**2)
        return torch.logsumexp(log_component, dim=-1) - math.log(self.num_modes)

    def sample(self, n: int, generator: torch.Generator | None = None) -> Tensor:
        """Draw n points: uniform mode index followed by isotropic Gaussian noise."""
        g = generator
        modes = torch.randint(0, self.num_modes, (int(n),), generator=g)
        noise = torch.randn((int(n), 2), generator=g, dtype=torch.float64)
        x = self.centers.double()[modes] + self.sigma * noise
        return x

    def mode_id(self, x: Tensor) -> Tensor:
        """Nearest center if the distance is <= 3 sigma, otherwise -1."""
        x = torch.as_tensor(x, dtype=torch.float64)
        diff = x.unsqueeze(-2) - self.centers.double()
        dist = (diff**2).sum(-1).sqrt()
        best_dist, best = dist.min(dim=-1)
        labels = torch.where(best_dist <= 3.0 * self.sigma, best, torch.full_like(best, MODES_OUTSIDE))
        return labels.to(torch.long)

    def true_mode_proportions(self, x: Tensor) -> Tensor:
        """Empirical mode shares including the external label as the last category."""
        labels = self.mode_id(x)
        mapped = torch.where(labels < 0, torch.full_like(labels, self.num_modes), labels)
        counts = torch.bincount(mapped, minlength=self.num_modes + 1).to(torch.float64)
        return counts / counts.sum()


def get_target(name: str) -> MixtureTarget:
    if name not in TARGET_SPECS:
        raise ValueError(f"unknown Lab 6 target: {name}")
    spec = TARGET_SPECS[name]
    return MixtureTarget(
        name=name,
        centers=torch.tensor(spec["centers"], dtype=torch.float64),
        sigma=float(spec["sigma"]),
    )


def _fingerprint(x: Tensor) -> str:
    return hashlib.sha256(x.double().contiguous().numpy().tobytes()).hexdigest()


def make_datasets(target: MixtureTarget) -> dict:
    """Create train/val/test with the PDF generator seeds 601/602/603."""
    splits = {}
    for role, seed, size in (
        ("train", TRAIN_SEED, TRAIN_SIZE),
        ("val", VAL_SEED, VAL_SIZE),
        ("test", TEST_SEED, TEST_SIZE),
    ):
        generator = torch.Generator().manual_seed(int(seed))
        splits[role] = target.sample(size, generator)
    payload = {
        "target": target.name,
        "centers": target.centers.tolist(),
        "sigma": target.sigma,
        "domain": [target.domain_low, target.domain_high],
        "generator_seeds": {"train": TRAIN_SEED, "val": VAL_SEED, "test": TEST_SEED},
        "counts": {"train": TRAIN_SIZE, "val": VAL_SIZE, "test": TEST_SIZE},
        "sha256": {role: _fingerprint(values) for role, values in splits.items()},
    }
    payload["data_fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"target": target, "splits": splits, "meta": payload}


def save_datasets(datasets: dict, root) -> dict:
    """Persist the generated tensors (ignored by Git) and return their paths."""
    from pathlib import Path

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    written = {}
    for role, values in datasets["splits"].items():
        path = root / f"{datasets['target'].name}_{role}_seed{datasets['meta']['generator_seeds'][role]}.npz"
        import numpy as np

        np.savez_compressed(path, x=values.numpy())
        written[role] = str(path)
    return written


def load_or_create_datasets(name: str, root) -> dict:
    """Regenerate deterministically; the on-disk copy is a traceable cache."""
    from pathlib import Path

    import numpy as np

    target = get_target(name)
    datasets = make_datasets(target)
    root = Path(root)
    for role, values in datasets["splits"].items():
        path = root / f"{target.name}_{role}_seed{datasets['meta']['generator_seeds'][role]}.npz"
        if path.is_file():
            cached = torch.from_numpy(np.load(path)["x"]).double()
            if cached.shape != values.shape or not torch.equal(cached, values):
                raise RuntimeError(f"cached Lab 6 data does not match regenerated data: {path}")
        else:
            save_datasets(datasets, root)
    return datasets


def midpoint_log_prob(target: MixtureTarget, center_a: int = 0, center_b: int = 1) -> dict:
    """True mixture log density at the midpoint of the two nearest centers."""
    centers = target.centers.double()
    midpoint = 0.5 * (centers[center_a] + centers[center_b])
    log_p = float(target.log_prob(midpoint.unsqueeze(0))[0])
    return {
        "center_a": centers[center_a].tolist(),
        "center_b": centers[center_b].tolist(),
        "midpoint": midpoint.tolist(),
        "distance": float((centers[center_b] - centers[center_a]).norm()),
        "log_p": log_p,
    }
