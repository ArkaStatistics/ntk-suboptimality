"""
Shared utilities for experiments: sampling, error metrics, seed handling.

Sampling convention (locked 2026-06-01):
  - All experiments sample z ~ Uniform([0, 1]).
  - For the NTK, z is lifted to S^1 via theta = pi * z, i.e., to the point
    (cos(pi*z), sin(pi*z)) on the unit circle.
  - For the ERM network, z is fed directly as a scalar input.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np


@dataclass
class DataConfig:
    """Configuration for a regression dataset."""
    n: int                  # number of samples
    L: int                  # sawtooth depth (target = g_L)
    noise_std: float = 0.0  # Gaussian noise standard deviation (0 = noiseless)
    seed: int = 0


def set_seed(seed: int) -> None:
    """Set seeds for numpy, random, and (if available) torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sample_uniform(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample n points uniformly from [0, 1]. Returns shape (n,)."""
    return rng.uniform(0.0, 1.0, size=n)


def lift_to_circle(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lift z in [0, 1] (or [0, 2]) to S^1 via theta = pi * z.

    Returns (cos_theta, sin_theta) as separate arrays of the same shape as z.
    Convention: angle theta = pi * z.
    """
    theta = np.pi * z
    return np.cos(theta), np.sin(theta)


def theta_of(z: np.ndarray) -> np.ndarray:
    """Convert z in [0, 1] to angle theta = pi * z."""
    return np.pi * z


def generate_dataset(target_fn, config: DataConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a noiseless or noisy regression dataset on [0, 1].

    Args:
        target_fn: callable z -> g(z) (vectorized).
        config: DataConfig with n, L, noise_std, seed.

    Returns:
        (z_train, y_train, theta_train) where theta = pi * z (for NTK convenience).
    """
    rng = np.random.default_rng(config.seed)
    z = sample_uniform(config.n, rng)
    g = target_fn(z)
    if config.noise_std > 0:
        noise = rng.normal(0.0, config.noise_std, size=z.shape)
        y = g + noise
    else:
        y = g
    theta = theta_of(z)
    return z, y, theta


def l2_error(pred: np.ndarray, true: np.ndarray) -> float:
    """L^2 error: mean squared difference."""
    return float(np.mean((pred - true) ** 2))


def evaluate_on_grid(predict_fn, target_fn, n_grid: int = 10000) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute L^2 test error of predict_fn against target_fn on a uniform grid in [0, 1].

    Args:
        predict_fn: callable z -> prediction (vectorized).
        target_fn: callable z -> ground truth (vectorized).
        n_grid: grid resolution.

    Returns:
        (l2_error, z_grid, predictions).
    """
    z_grid = np.linspace(0.0, 1.0, n_grid)
    pred = predict_fn(z_grid)
    true = target_fn(z_grid)
    err = l2_error(pred, true)
    return err, z_grid, pred


# ===== Sample-complexity utilities =====

def find_threshold_n(errors_by_n: dict, threshold: float) -> int | None:
    """Given a dict {n: error}, find the smallest n with error <= threshold.

    Args:
        errors_by_n: mapping from sample size to L^2 error.
        threshold: error threshold.

    Returns:
        Smallest n meeting the threshold, or None if no n in the dict does.
    """
    ns_sorted = sorted(errors_by_n.keys())
    for n in ns_sorted:
        if errors_by_n[n] <= threshold:
            return n
    return None


def make_dir(path: str) -> None:
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


if __name__ == "__main__":
    # Sanity checks
    print("== utils.py sanity checks ==")

    rng = np.random.default_rng(0)
    z = sample_uniform(100, rng)
    print(f"sample_uniform(100): min = {z.min():.3f}, max = {z.max():.3f}, mean = {z.mean():.3f}")
    print(f"  expected: min near 0, max near 1, mean near 0.5")

    z_test = np.array([0.0, 0.5, 1.0])
    cos_th, sin_th = lift_to_circle(z_test)
    print(f"lift_to_circle([0, 0.5, 1]):")
    print(f"  cos(theta) = {cos_th}")
    print(f"  sin(theta) = {sin_th}")
    print(f"  expected: cos = [1, 0, -1], sin = [0, 1, 0]")
