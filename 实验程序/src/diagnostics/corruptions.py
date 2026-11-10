from __future__ import annotations

import math

import torch
import torchvision.transforms.functional as TF


CORRUPTIONS = (
    "gaussian_noise",
    "blur",
    "contrast",
    "occlusion",
    "translation",
    "patch_shuffle",
)

PARAMETERS = {
    "gaussian_noise": {1: 0.04, 2: 0.08, 3: 0.12},
    "blur": {1: 0.5, 2: 1.0, 3: 1.5},
    "contrast": {1: 0.6, 2: 0.4, 3: 0.2},
    "occlusion": {1: 6, 2: 10, 3: 14},
    "translation": {1: 2, 2: 4, 3: 8},
    "patch_shuffle": {1: 16, 2: 8, 3: 4},
}


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def apply_corruption(image: torch.Tensor, name: str, severity: int, *, seed: int, index: int) -> torch.Tensor:
    """Apply a Lab 2 corruption to a [0,1] CHW tensor. Labels are never touched."""
    name = str(name)
    severity = int(severity)
    if name not in CORRUPTIONS:
        raise ValueError(f"unknown corruption: {name}")
    if severity == 0:
        return image.clone()
    if severity not in (1, 2, 3):
        raise ValueError("severity must be 0..3")
    value = PARAMETERS[name][severity]
    generator = _generator(int(seed) * 1_000_003 + index * 97 + severity)

    if name == "gaussian_noise":
        noise = torch.randn(image.shape, generator=generator, dtype=image.dtype) * float(value)
        return torch.clamp(image + noise, 0.0, 1.0)
    if name == "blur":
        sigma = float(value)
        kernel = 2 * math.ceil(3 * sigma) + 1
        return TF.gaussian_blur(image, kernel_size=[kernel, kernel], sigma=[sigma, sigma])
    if name == "contrast":
        factor = float(value)
        mean = image.mean()
        return torch.clamp(mean + factor * (image - mean), 0.0, 1.0)
    if name == "occlusion":
        side = int(value)
        max_y = image.shape[1] - side
        max_x = image.shape[2] - side
        y = int(torch.randint(0, max_y + 1, (1,), generator=generator).item())
        x = int(torch.randint(0, max_x + 1, (1,), generator=generator).item())
        out = image.clone()
        out[:, y : y + side, x : x + side] = 0.5
        return out
    if name == "translation":
        shift = int(value)
        axis = int(torch.randint(0, 2, (1,), generator=generator).item())
        sign = 1 if float(torch.rand(1, generator=generator).item()) < 0.5 else -1
        out = torch.zeros_like(image)
        if axis == 0:
            dy = sign * shift
            if dy > 0:
                out[:, dy:, :] = image[:, :-dy, :]
            else:
                out[:, :dy, :] = image[:, -dy:, :]
        else:
            dx = sign * shift
            if dx > 0:
                out[:, :, dx:] = image[:, :, :-dx]
            else:
                out[:, :, :dx] = image[:, :, -dx:]
        return out
    # patch_shuffle: one fixed permutation per (seed, severity)
    side = int(value)
    if 32 % side != 0:
        raise ValueError("patch side must divide 32")
    grid = 32 // side
    perm_generator = _generator(int(seed) * 7_919 + severity * 1_009)
    permutation = torch.randperm(grid * grid, generator=perm_generator)
    blocks = image.reshape(3, grid, side, grid, side).permute(1, 3, 0, 2, 4)
    flat = blocks.reshape(grid * grid, 3, side, side)
    shuffled = flat[permutation].reshape(grid, grid, 3, side, side)
    out = shuffled.permute(2, 0, 3, 1, 4).reshape(3, 32, 32)
    return out.clone()


def corruption_spec(name: str, severity: int, seed: int) -> dict:
    return {
        "name": name,
        "severity": int(severity),
        "parameter": PARAMETERS[name].get(int(severity)) if severity else 0,
        "seed": int(seed),
        "note": "applied to [0,1] tensors before normalization; labels unchanged",
    }
