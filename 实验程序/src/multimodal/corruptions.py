# -*- coding: utf-8 -*-
"""Audio SNR noise, spectrogram time masking and Lab 8 video corruptions."""
from __future__ import annotations

import math

import torch
import torchvision.transforms.functional as TF

from ..corruptions.image import apply_corruption


def _as_waveform(waveform: torch.Tensor) -> torch.Tensor:
    waveform = torch.as_tensor(waveform, dtype=torch.float32)
    if waveform.ndim not in {1, 2}:
        raise ValueError("waveform must be [L] or [B, L]")
    return waveform


def measure_snr_db(clean: torch.Tensor, noisy: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    clean = _as_waveform(clean)
    noisy = _as_waveform(noisy)
    signal = clean.pow(2).sum(dim=-1)
    noise = (noisy - clean).pow(2).sum(dim=-1)
    return 10.0 * torch.log10(signal.clamp_min(eps) / noise.clamp_min(eps))


def add_audio_noise(
    waveform: torch.Tensor,
    snr_db: float,
    *,
    seed: int,
    noise: torch.Tensor | None = None,
) -> dict:
    """Add white noise with the requested SNR using equation (9.12).

    Severity 0 (or ``snr_db=None``) is the identity and returns the clean
    waveform.  The measured SNR is computed from the actual noise realization.
    """
    waveform = _as_waveform(waveform)
    if snr_db is None:
        return {"waveform": waveform.clone(), "target_snr_db": None,
                "measured_snr_db": None, "gamma": 0.0, "identity": True}
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if noise is None:
        noise = torch.randn(waveform.shape, generator=generator, dtype=waveform.dtype)
    else:
        noise = _as_waveform(noise)
        if noise.shape != waveform.shape:
            raise ValueError("noise must have the same shape as the waveform")
    signal_power = waveform.pow(2).sum(dim=-1)
    noise_power = noise.pow(2).sum(dim=-1).clamp_min(1e-12)
    gamma = torch.sqrt(signal_power / (10.0 ** (float(snr_db) / 10.0) * noise_power))
    if waveform.ndim == 1:
        gamma_value = float(gamma)
    else:
        gamma_value = gamma
    noisy = waveform + gamma * noise
    return {
        "waveform": noisy,
        "target_snr_db": float(snr_db),
        "measured_snr_db": measure_snr_db(waveform, noisy),
        "gamma": gamma_value,
        "identity": False,
    }


def time_mask_spectrogram(
    spectrogram: torch.Tensor,
    *,
    num_masks: int,
    max_width: int,
    seed: int,
    fill: str = "mean",
) -> dict:
    """SpecAugment-style time masking; level 0 is the identity."""
    spectrogram = torch.as_tensor(spectrogram, dtype=torch.float32)
    if spectrogram.ndim < 2:
        raise ValueError("spectrogram must have a time axis")
    if int(num_masks) == 0 or int(max_width) == 0:
        return {"spectrogram": spectrogram.clone(), "masks": [], "identity": True}
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    output = spectrogram.clone()
    time_steps = int(spectrogram.shape[-1])
    masks = []
    for _ in range(int(num_masks)):
        width = int(torch.randint(1, int(max_width) + 1, (1,), generator=generator).item())
        width = min(width, time_steps)
        start = int(torch.randint(0, time_steps - width + 1, (1,), generator=generator).item())
        if fill == "mean":
            replacement = output[..., start:start + width].mean(dim=-1, keepdim=True)
        elif fill == "zero":
            replacement = torch.zeros_like(output[..., start:start + width])
        else:
            raise ValueError("fill must be 'mean' or 'zero'")
        output[..., start:start + width] = replacement
        masks.append({"start": start, "width": width})
    return {"spectrogram": output, "masks": masks, "identity": False}


def blur_video_frames(
    frames: torch.Tensor,
    *,
    severity: int,
    seed: int,
    index: int = 0,
) -> torch.Tensor:
    """Apply Lab 8 Gaussian blur to each [0,1] CHW frame; severity 0 is identity."""
    frames = torch.as_tensor(frames, dtype=torch.float32)
    if frames.ndim != 4:
        raise ValueError("frames must be [T, C, H, W]")
    if int(severity) == 0:
        return frames.clone()
    return torch.stack(
        [
            apply_corruption(frame, "gaussian_blur", int(severity), seed=int(seed), index=int(index) + position)
            for position, frame in enumerate(frames)
        ],
        dim=0,
    )


def drop_video_frames(
    frames: torch.Tensor,
    *,
    drop_prob: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return frames unchanged plus a keep mask; dropped frames are not averaged."""
    frames = torch.as_tensor(frames, dtype=torch.float32)
    if frames.ndim != 4:
        raise ValueError("frames must be [T, C, H, W]")
    if not 0.0 <= float(drop_prob) < 1.0:
        raise ValueError("drop_prob must be in [0, 1)")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    keep = torch.rand(frames.shape[0], generator=generator) >= float(drop_prob)
    if not bool(keep.any()):
        keep[0] = True
    return frames.clone(), keep


def apply_video_corruption(
    frames: torch.Tensor,
    *,
    name: str,
    severity: int,
    seed: int,
    index: int = 0,
) -> dict:
    name = str(name).lower()
    if int(severity) == 0:
        keep = torch.ones(frames.shape[0], dtype=torch.bool)
        return {"frames": frames.clone(), "keep_mask": keep, "name": name,
                "severity": 0, "identity": True}
    if name in {"gaussian_blur", "blur"}:
        corrupted = blur_video_frames(frames, severity=severity, seed=seed, index=index)
        return {"frames": corrupted, "keep_mask": torch.ones(frames.shape[0], dtype=torch.bool),
                "name": "gaussian_blur", "severity": int(severity), "identity": False}
    if name in {"frame_drop", "drop_frames"}:
        # The PDF's frame-drop level is a probability; severity is mapped to
        # the Lab 9 configuration values by the caller.
        raise ValueError("frame_drop needs an explicit drop_prob; call drop_video_frames")
    raise ValueError(f"unknown video corruption: {name}")


def frame_drop_probability(severity: int, table: dict[int, float]) -> float:
    if int(severity) not in table:
        raise ValueError(f"no frame-drop probability for severity {severity}")
    return float(table[int(severity)])
