"""
Telgarsky sawtooth construction.

Exact construction of g_L = tau^L where tau(z) = 2*ReLU(z) - 4*ReLU(z - 1/2).
By Telgarsky 2016 Lemma 3.11, g_L|_{[0,1]} is a triangle wave with 2^{L-1} peaks.

This is the witness function for our paper's Corollary 3.
"""

from __future__ import annotations

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def tau(z: np.ndarray) -> np.ndarray:
    """The basic triangle wave: tau(z) = 2*ReLU(z) - 4*ReLU(z - 1/2).

    On [0, 1/2]: tau(z) = 2z.
    On [1/2, 1]: tau(z) = 2(1 - z).
    Outside [0, 1]: tau(z) <= 0 (the unclipped triangle).
    """
    return 2.0 * relu(z) - 4.0 * relu(z - 0.5)


def g_L(z: np.ndarray, L: int) -> np.ndarray:
    """The Telgarsky sawtooth g_L = tau composed L times.

    Args:
        z: input array (any shape).
        L: depth (number of compositions). L >= 1.

    Returns:
        g_L(z) evaluated pointwise.
    """
    if L < 1:
        raise ValueError(f"L must be >= 1, got {L}")
    y = z.copy()
    for _ in range(L):
        y = tau(y)
    return y


def g_L_circle(theta: np.ndarray, L: int) -> np.ndarray:
    """The sawtooth embedded on the unit circle S^1.

    Identifies S^1 with [0, 2pi) via theta = pi*z for z in [0, 2].
    Even-extends g_L from [0, 1] to [0, 2] by reflection: g_L(2 - z) = g_L(z).

    Args:
        theta: angular coordinate(s) in [0, 2*pi).
        L: depth.

    Returns:
        tilde g_L(theta).
    """
    z = theta / np.pi  # z in [0, 2]
    # Even reflection: for z > 1, use 2 - z
    z_reduced = np.where(z > 1.0, 2.0 - z, z)
    return g_L(z_reduced, L)


def telgarsky_network_weights(L: int) -> dict:
    """Return the exact weights of a depth-L, width-2 ReLU network realizing g_L.

    This is the "smart initialization" for ERM training. The network has layers
        f^(ell)(z) = tau(z) = 2*ReLU(z) - 4*ReLU(z - 1/2)
    for ell = 1, ..., L. Output of layer L is the final scalar.

    Returns a dict with keys 'W1', 'b1', ..., 'WL', 'bL', 'v1', ..., 'vL'
    in PyTorch-compatible shapes.
    """
    weights = {}
    for ell in range(1, L + 1):
        # Hidden layer: 1 -> 2 (or 1 -> 2 for first layer, 1 -> 2 for subsequent)
        # Each layer maps R -> R via tau(input) = 2*ReLU(input) - 4*ReLU(input - 0.5)
        # In standard NN form:
        #   h = ReLU(W @ x + b),  W = [[1], [1]], b = [0, -0.5]
        #   out = v @ h,           v = [2, -4]
        weights[f"W{ell}"] = np.array([[1.0], [1.0]])  # shape (2, 1)
        weights[f"b{ell}"] = np.array([0.0, -0.5])     # shape (2,)
        weights[f"v{ell}"] = np.array([[2.0, -4.0]])   # shape (1, 2)
        weights[f"c{ell}"] = np.array([0.0])           # bias on output
    return weights


def rbv_norm_of_g_L(L: int) -> float:
    """Compute the deep RBV^2 norm of g_L by direct application of Theorem 2.

    Each tau layer has RBV^2 norm = |2|*1 + |-4|*1 + |tau(0)| + |tau(1) - tau(0)|
                                  = 2 + 4 + 0 + 0 = 6.
    Total = 6L.
    """
    return 6.0 * L


def dominant_frequency(L: int) -> int:
    """Dominant Fourier frequency of tilde g_L on S^1: 2^L.

    g_L has 2^{L-1} peaks on [0,1]; even reflection onto S^1 (theta = pi z)
    doubles this, so the dominant angular frequency on the circle is 2^L.
    """
    return 2 ** L


def expected_dominant_coefficient() -> float:
    """Expected magnitude of the dominant Fourier coefficient: 4/pi^2."""
    return 4.0 / (np.pi ** 2)


# ----------------------------------------------------------------------
# Smooth iterated witness
# ----------------------------------------------------------------------

def tau_smooth(z: np.ndarray) -> np.ndarray:
    """Smooth iterator: tau(z) = sin^2(pi z), maps [0,1] -> [0,1].

    Unlike the Telgarsky tau (piecewise linear with hard ReLU kinks),
    this is C-infinity smooth. Iterating produces a function with the
    same period-doubling structure (2^{L-1} peaks at depth L) but
    smooth gradients everywhere. This makes the empirical-risk loss
    landscape under ReLU-network regression much more tractable for
    SGD: there are no hard kinks in the target for the network to
    memorize, eliminating the combinatorial local-minima structure
    that makes Telgarsky's witness pathologically hard to learn.
    """
    return np.sin(np.pi * z) ** 2


def g_L_smooth(z: np.ndarray, L: int) -> np.ndarray:
    """Smooth iterated witness g_L = tau_smooth composed L times.

    Args:
        z: input array (any shape).
        L: depth (number of compositions).

    Returns:
        g_L(z) evaluated pointwise; has 2^(L-1) peaks on [0, 1].
    """
    if L < 1:
        raise ValueError(f"L must be >= 1, got {L}")
    y = z.copy() if hasattr(z, 'copy') else np.array(z, dtype=float)
    for _ in range(L):
        y = tau_smooth(y)
    return y


if __name__ == "__main__":
    # Sanity checks
    print("== Telgarsky sawtooth sanity checks ==")

    # tau evaluated at key points
    z_test = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, -0.5])
    print(f"tau evaluated at {z_test}:")
    print(f"  = {tau(z_test)}")
    print(f"  expected: [0, 0.5, 1, 0.5, 0, -1, 0]")

    # g_L peaks count
    for L in [1, 2, 3, 4]:
        n_eval = 10000
        z = np.linspace(0, 1, n_eval)
        y = g_L(z, L)
        # Count peaks (local maxima at value 1)
        peaks = np.sum((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] > 0.99))
        expected_peaks = 2 ** (L - 1)
        print(f"L={L}: counted peaks = {peaks}, expected = {expected_peaks}")

    # RBV norm
    for L in [2, 4, 8]:
        print(f"RBV norm of g_{L} <= {rbv_norm_of_g_L(L)}")
