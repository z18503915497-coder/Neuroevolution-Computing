from __future__ import annotations

import math

import numpy as np
import torch
from torchvision import transforms


A0 = "A0"
A1 = "A1"
A2 = "A2"


def compute_train_stats(dataset, indices: list[int]) -> dict:
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    count = 0
    for index in indices:
        image, _ = dataset[index]
        array = np.asarray(image, dtype=np.float64) / 255.0
        total += array.reshape(-1, 3).sum(axis=0)
        total_sq += (array.reshape(-1, 3) ** 2).sum(axis=0)
        count += array.shape[0] * array.shape[1]
    mean = total / count
    var = total_sq / count - mean ** 2
    return {"mean": mean.tolist(), "std": np.sqrt(np.maximum(var, 1e-12)).tolist(), "pixels": int(count)}


def build_train_transform(policy: str, mean: list[float], std: list[float], strong_policy: str | None = None):
    policy = str(policy).upper()
    if policy == A0:
        return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    if policy == A1:
        return transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    if policy == A2:
        strong = str(strong_policy or "").lower()
        if strong == "randaugment+cutmix":
            augmentation = transforms.RandAugment(num_ops=2, magnitude=9)
        elif strong == "trivialaugment+mixup":
            augmentation = transforms.TrivialAugmentWide()
        else:
            raise ValueError(f"unknown strong policy: {strong_policy}")
        return transforms.Compose(
            [augmentation, transforms.ToTensor(), transforms.Normalize(mean, std)]
        )
    raise ValueError(f"unknown augmentation policy: {policy}")


def build_eval_transform(mean: list[float], std: list[float]):
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


class TransformSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices: list[int], transform):
        self.dataset = dataset
        self.indices = [int(i) for i in indices]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        image, target = self.dataset[self.indices[position]]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(target)


def mixup_batch(inputs: torch.Tensor, targets: torch.Tensor, generator: torch.Generator):
    lam = float(torch.distributions.Beta(1.0, 1.0).sample().item())
    perm = torch.randperm(inputs.size(0), generator=generator)
    mixed = lam * inputs + (1.0 - lam) * inputs[perm]
    return mixed, targets, targets[perm], lam, "mixup"


def cutmix_batch(inputs: torch.Tensor, targets: torch.Tensor, generator: torch.Generator):
    lam = float(torch.distributions.Beta(1.0, 1.0).sample().item())
    perm = torch.randperm(inputs.size(0), generator=generator)
    b, c, h, w = inputs.shape
    cut_ratio = math.sqrt(1.0 - lam)
    cut_h = int(h * cut_ratio)
    cut_w = int(w * cut_ratio)
    cy = int(torch.randint(0, h, (1,), generator=generator).item())
    cx = int(torch.randint(0, w, (1,), generator=generator).item())
    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
    mixed = inputs.clone()
    mixed[:, :, y1:y2, x1:x2] = inputs[perm, :, y1:y2, x1:x2]
    actual = 1.0 - ((y2 - y1) * (x2 - x1) / (h * w))
    return mixed, targets, targets[perm], actual, "cutmix"
