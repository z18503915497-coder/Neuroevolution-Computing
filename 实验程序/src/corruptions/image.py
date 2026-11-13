# -*- coding: utf-8 -*-
"""Five image corruptions with severity 0..5 on [0,1] CHW tensors.

Severity 0 returns the untouched image.  Severity levels follow the
CIFAR-10-C convention (0 clean, 1..5 increasingly strong).  Gaussian noise
and contrast use the standard CIFAR-10-C parameter values; blur, brightness
and occlusion use the fixed monotone tables below, which are recorded in the
Lab 8 configuration.  Labels and spatial size are never changed.
"""
from __future__ import annotations

import math

import torch
import torchvision.transforms.functional as TF

CORRUPTIONS = ("gaussian_noise", "gaussian_blur", "brightness", "contrast", "occlusion")

PARAMETERS = {
    "gaussian_noise": {1: 0.08, 2: 0.12, 3: 0.18, 4: 0.26, 5: 0.38},
    "gaussian_blur": {1: 0.4, 2: 0.6, 3: 0.8, 4: 1.0, 5: 1.2},
    "brightness": {1: 1.1, 2: 1.2, 3: 1.3, 4: 1.4, 5: 1.5},
    "contrast": {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1, 5: 0.05},
    "occlusion": {1: 6, 2: 8, 3: 10, 4: 12, 5: 14},
}


def _generator(seed: int, index: int, severity: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed) * 1_000_003 + int(index) * 97 + int(severity))
    return generator


def apply_corruption(image: torch.Tensor, name: str, severity: int, *, seed: int,
                     index: int) -> torch.Tensor:
    """Apply one corruption to a [0,1] CHW image; deterministic per index."""
    name = str(name)
    severity = int(severity)
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {name}")
    if severity == 0:
        return image.clone()
    if severity not in PARAMETERS[name]:
        raise ValueError("severity must be 0..5")
    value = PARAMETERS[name][severity]
    generator = _generator(seed, index, severity)

    if name == "gaussian_noise":
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * float(value)
        return torch.clamp(image + noise, 0.0, 1.0)

    if name == "gaussian_blur":
        sigma = float(value)
        kernel = 2 * math.ceil(3 * sigma) + 1
        return TF.gaussian_blur(image, kernel_size=[kernel, kernel], sigma=[sigma, sigma])

    if name == "brightness":
        return torch.clamp(image * float(value), 0.0, 1.0)

    if name == "contrast":
        mean = image.mean(dim=(1, 2), keepdim=True)
        return torch.clamp(mean + float(value) * (image - mean), 0.0, 1.0)

    # occlusion: one square patch filled with mid-grey
    side = int(value)
    max_y = image.shape[1] - side
    max_x = image.shape[2] - side
    y = int(torch.randint(0, max_y + 1, (1,), generator=generator).item())
    x = int(torch.randint(0, max_x + 1, (1,), generator=generator).item())
    out = image.clone()
    out[:, y:y + side, x:x + side] = 0.5
    return out


def corruption_spec(name: str, severity: int, seed: int) -> dict:
    return {
        "name": str(name),
        "severity": int(severity),
        "parameter": PARAMETERS[str(name)].get(int(severity)) if int(severity) else 0,
        "seed": int(seed),
        "note": (
            "applied to [0,1] CHW tensors before model normalization; "
            "labels and size unchanged"
        ),
    }
