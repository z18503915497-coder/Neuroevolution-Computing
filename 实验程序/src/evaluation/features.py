# -*- coding: utf-8 -*-
"""Frozen-feature extraction for Lab 4."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..ssl.views import worker_init


def extract_features(
    model,
    dataset,
    *,
    batch_size: int = 256,
    device: torch.device,
    num_workers: int = 0,
) -> dict:
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        worker_init_fn=worker_init if int(num_workers) > 0 else None,
        pin_memory=False,
    )
    model.eval()
    h_parts = []
    z_parts = []
    label_parts = []
    index_parts = []
    with torch.no_grad():
        for images, labels, indices in loader:
            images = images.to(device)
            h = model.forward_features(images)
            h_parts.append(h.detach().cpu())
            head = getattr(model, "head", None)
            if head is not None:
                z_parts.append(head(h).detach().cpu())
            label_parts.append(torch.as_tensor(labels).cpu())
            index_parts.append(torch.as_tensor(indices).cpu())
    result = {
        "h": torch.cat(h_parts, dim=0),
        "labels": torch.cat(label_parts, dim=0),
        "indices": torch.cat(index_parts, dim=0),
    }
    if z_parts:
        result["z"] = torch.cat(z_parts, dim=0)
    return result
