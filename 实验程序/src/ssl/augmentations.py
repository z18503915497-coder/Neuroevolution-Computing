# -*- coding: utf-8 -*-
"""Config-driven SimCLR augmentation pipelines (Lab 4 section 8.1)."""
from __future__ import annotations

from torchvision import transforms

DEFAULT_MEAN = (0.4914, 0.4822, 0.4465)
DEFAULT_STD = (0.2023, 0.1994, 0.2010)


def _operation(spec: dict):
    name = str(spec["name"]).lower()
    probability = float(spec.get("p", 1.0))
    if name == "random_resized_crop":
        operation = transforms.RandomResizedCrop(
            size=int(spec.get("size", 32)),
            scale=tuple(spec.get("scale", (0.08, 1.0))),
            ratio=tuple(spec.get("ratio", (3.0 / 4.0, 4.0 / 3.0))),
            antialias=True,
        )
    elif name == "color_jitter":
        operation = transforms.ColorJitter(
            brightness=float(spec.get("brightness", 0.4)),
            contrast=float(spec.get("contrast", 0.4)),
            saturation=float(spec.get("saturation", 0.4)),
            hue=float(spec.get("hue", 0.1)),
        )
    elif name == "flip":
        operation = transforms.RandomHorizontalFlip(p=1.0)
    elif name == "grayscale":
        operation = transforms.RandomGrayscale(p=1.0)
    elif name == "blur":
        operation = transforms.GaussianBlur(
            kernel_size=int(spec.get("kernel_size", 3)),
            sigma=tuple(spec.get("sigma", (0.1, 2.0))),
        )
    else:
        raise ValueError(f"unknown augmentation: {name}")
    if probability < 1.0:
        operation = transforms.RandomApply([operation], p=probability)
    return operation


def build_view_transform(
    specs: list[dict],
    *,
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
) -> transforms.Compose:
    operations = [_operation(spec) for spec in specs]
    return transforms.Compose(
        [*operations, transforms.ToTensor(), transforms.Normalize(list(mean), list(std))]
    )


def build_eval_transform(
    *,
    mean: tuple[float, ...] = DEFAULT_MEAN,
    std: tuple[float, ...] = DEFAULT_STD,
) -> transforms.Compose:
    return transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(list(mean), list(std))]
    )


def remove_operation(specs: list[dict], name: str) -> list[dict]:
    target = str(name).lower()
    return [dict(spec) for spec in specs if str(spec["name"]).lower() != target]
