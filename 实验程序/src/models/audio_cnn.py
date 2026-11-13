# -*- coding: utf-8 -*-
"""Log-mel front end and audio CNN for Lab 9.

The PDF fixes ``Nmel=64``, ``nfft=400``, ``nhop=160`` and ``fs=16 kHz`` with
``center=True``.  The CNN compresses time by ``r=4``, so one audio feature
frame advances by ``r*nhop`` samples.  No torchaudio dependency is required.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def hz_to_mel(frequency: float) -> float:
    return 2595.0 * math.log10(1.0 + float(frequency) / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (float(mel) / 2595.0) - 1.0)


def build_mel_filterbank(
    *,
    n_mels: int = 64,
    n_fft: int = 400,
    fs: int = 16000,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """HTK mel filterbank matching torchaudio's default ``mel_scale='htk'``."""
    if f_max is None:
        f_max = fs / 2.0
    mel_points = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), int(n_mels) + 2)
    hz_points = torch.tensor([mel_to_hz(float(value)) for value in mel_points], dtype=torch.float64)
    frequencies = torch.linspace(0.0, fs / 2.0, int(n_fft) // 2 + 1, dtype=torch.float64)
    bank = torch.zeros(int(n_mels), int(n_fft) // 2 + 1, dtype=torch.float32)
    for index in range(int(n_mels)):
        left, centre, right = hz_points[index], hz_points[index + 1], hz_points[index + 2]
        rising = (frequencies - left) / (centre - left).clamp_min(1e-12)
        falling = (right - frequencies) / (right - centre).clamp_min(1e-12)
        bank[index] = torch.clamp(torch.minimum(rising, falling), min=0.0).to(torch.float32)
    return bank


class LogMelSpectrogram(nn.Module):
    def __init__(
        self,
        *,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        sample_rate: int = 16000,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n_mels = int(n_mels)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.sample_rate = int(sample_rate)
        self.eps = float(eps)
        self.register_buffer(
            "mel_filterbank",
            build_mel_filterbank(
                n_mels=self.n_mels,
                n_fft=self.n_fft,
                fs=self.sample_rate,
            ),
        )
        self.register_buffer("window", torch.hann_window(self.n_fft))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim != 2:
            raise ValueError("waveform must be [B, L] or [L]")
        spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        power = spectrum.abs().pow(2)
        mel = torch.matmul(self.mel_filterbank, power)
        return torch.log(mel + self.eps).unsqueeze(1)


class AudioCNN(nn.Module):
    """Small time-frequency CNN; output is a sequence of frame features."""

    def __init__(
        self,
        *,
        num_classes: int = 8,
        visual_dim: int = 128,
        n_mels: int = 64,
        n_fft: int = 400,
        hop_length: int = 160,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.time_reduction = 4
        self.feature_step_samples = self.time_reduction * self.hop_length
        self.log_mel = LogMelSpectrogram(
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            sample_rate=sample_rate,
        )
        self.register_buffer("mel_mean", torch.zeros(1, int(n_mels), 1))
        self.register_buffer("mel_std", torch.ones(1, int(n_mels), 1))
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, int(visual_dim), kernel_size=3, padding=1),
            nn.BatchNorm2d(int(visual_dim)),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = nn.Linear(int(visual_dim), int(num_classes))
        self.out_dim = int(visual_dim)

    def _valid_frames(self, lengths: torch.Tensor, total_frames: int) -> torch.Tensor:
        valid = torch.div(
            lengths + self.feature_step_samples - 1,
            self.feature_step_samples,
            rounding_mode="floor",
        ).clamp(min=1, max=int(total_frames))
        positions = torch.arange(int(total_frames), device=lengths.device)[None, :]
        return positions < valid[:, None]

    def set_mel_stats(self, mean, std) -> None:
        self.mel_mean.copy_(torch.as_tensor(mean, dtype=self.mel_mean.dtype).view(1, -1, 1))
        self.mel_std.copy_(torch.as_tensor(std, dtype=self.mel_std.dtype).view(1, -1, 1).clamp_min(1e-6))

    def forward_features(
        self,
        waveform: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mel = (self.log_mel(waveform) - self.mel_mean) / self.mel_std
        hidden = self.conv1(mel)
        hidden = self.pool(hidden)
        hidden = self.conv2(hidden)
        hidden = self.pool(hidden)
        hidden = self.conv3(hidden)
        # Collapse frequency, keep time: [B, d, T'] -> [B, T', d].
        frames = hidden.mean(dim=2).transpose(1, 2)
        if lengths is None:
            mask = torch.ones(frames.shape[:2], dtype=torch.bool, device=frames.device)
        else:
            mask = self._valid_frames(lengths.to(frames.device), frames.shape[1])
        return frames, mask

    def forward(self, waveform: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        frames, mask = self.forward_features(waveform, lengths)
        weights = mask.to(frames.dtype).unsqueeze(-1)
        pooled = (frames * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)
