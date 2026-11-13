# -*- coding: utf-8 -*-
"""Audio/video timestamp alignment from Lab 9 equation (9.4).

All comparisons are done in integer samples, never in floating-point seconds.
The window is half-open so adjacent video frames cannot claim the same audio
frame twice and no audio frame is left unassigned.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AlignmentConfig:
    fs: int = 16000
    nhop: int = 160
    video_fps: float = 5.0
    window_sec: float = 0.2
    av_offset_ms: float = 0.0

    @property
    def window_samples(self) -> int:
        return int(round(self.window_sec * self.fs))

    @property
    def half_window_samples(self) -> int:
        return self.window_samples // 2

    @property
    def offset_samples(self) -> int:
        return int(round(self.av_offset_ms * self.fs / 1000.0))


def video_frame_times(num_frames: int, video_fps: float) -> np.ndarray:
    if num_frames < 0:
        raise ValueError("num_frames must be non-negative")
    return np.arange(int(num_frames), dtype=np.float64) / float(video_fps)


def audio_frame_times(
    num_frames: int,
    *,
    nhop: int = 160,
    fs: int = 16000,
    offset_samples: int = 0,
) -> np.ndarray:
    if num_frames < 0:
        raise ValueError("num_frames must be non-negative")
    return (np.arange(int(num_frames), dtype=np.float64) * int(nhop) + int(offset_samples)) / float(fs)


def alignment_windows(
    video_times: np.ndarray,
    audio_times: np.ndarray,
    *,
    fs: int = 16000,
    window_sec: float = 0.2,
) -> list[np.ndarray]:
    """Return K(t) for every video frame; indices are integer and half-open."""
    video_samples = np.rint(np.asarray(video_times, dtype=np.float64) * fs).astype(np.int64)
    audio_samples = np.rint(np.asarray(audio_times, dtype=np.float64) * fs).astype(np.int64)
    half = int(round(float(window_sec) * fs)) // 2
    windows: list[np.ndarray] = []
    for sample in video_samples:
        delta = audio_samples - sample
        windows.append(np.flatnonzero((delta >= -half) & (delta < half)))
    return windows


def verify_no_overlap_or_gap(windows: list[np.ndarray], num_audio_frames: int) -> None:
    """Raise if half-open windows double-claim or skip an audio frame."""
    claimed = np.zeros(int(num_audio_frames), dtype=np.int64)
    for window in windows:
        if window.size:
            claimed[window] += 1
    if np.any(claimed > 1):
        raise ValueError("alignment windows overlap")
    # A gap is allowed only at the two ends of the clip, never between two
    # consecutive windows that both fall inside the audio span.
    for left, right in zip(windows[:-1], windows[1:]):
        if left.size == 0 or right.size == 0:
            continue
        if int(right[0]) != int(left[-1]) + 1:
            raise ValueError("alignment windows leave an interior gap")


def alignment_metadata(
    num_video_frames: int,
    num_audio_frames: int,
    config: AlignmentConfig,
) -> dict:
    video_times = video_frame_times(num_video_frames, config.video_fps)
    audio_times = audio_frame_times(
        num_audio_frames,
        nhop=config.nhop,
        fs=config.fs,
        offset_samples=config.offset_samples,
    )
    windows = alignment_windows(
        video_times,
        audio_times,
        fs=config.fs,
        window_sec=config.window_sec,
    )
    return {
        "fs": int(config.fs),
        "nhop": int(config.nhop),
        "video_fps": float(config.video_fps),
        "window_sec": float(config.window_sec),
        "window_samples": int(config.window_samples),
        "half_window_samples": int(config.half_window_samples),
        "av_offset_ms": float(config.av_offset_ms),
        "offset_samples": int(config.offset_samples),
        "video_times": video_times.tolist(),
        "audio_times": audio_times.tolist(),
        "windows": [window.astype(int).tolist() for window in windows],
    }


def sequence_mask(lengths, max_length: int | None = None) -> np.ndarray:
    lengths = np.asarray(lengths, dtype=np.int64)
    if lengths.ndim != 1 or np.any(lengths < 0):
        raise ValueError("lengths must be a non-negative 1-D array")
    if max_length is None:
        max_length = int(lengths.max()) if lengths.size else 0
    positions = np.arange(int(max_length), dtype=np.int64)[None, :]
    return positions < lengths[:, None]
