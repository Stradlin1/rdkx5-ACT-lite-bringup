"""Keep model-coordinate outputs separate from physical /cmd_vel units."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class AffineNormalizer:
    """Affine per-channel normalizer (ACT MEAN_STD mode only).

    mean/std are model-training normalization statistics. DO NOT substitute
    arbitrary constants or compare an unnormalized action to motor limits.
    """
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def from_npy(cls, mean_path: str | Path, std_path: str | Path, channels: int = 2):
        mean = np.asarray(np.load(mean_path), dtype=np.float32).reshape(-1)
        std = np.asarray(np.load(std_path), dtype=np.float32).reshape(-1)
        if mean.shape != (channels,) or std.shape != (channels,):
            raise ValueError(f"Expected normalizer stats with {channels} channels")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Nonfinite mean or non-positive std; check actual training stats")
        return cls(mean, std)

    def normalize(self, x) -> np.ndarray:
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.std

    def unnormalize(self, x) -> np.ndarray:
        return np.asarray(x, dtype=np.float32) * self.std + self.mean
