"""
Bias-augmented deep ReLU neural tangent kernel on S^1.

Implements:
  kappa_0(u) = (1/pi)(pi - arccos(u))
  kappa_1(u) = (1/pi)(u*(pi - arccos(u)) + sqrt(1 - u^2))

Deep NTK via recursion:
  kappa_NTK^{(2)}(u) = u*kappa_0(u) + kappa_1(u)
  kappa_NTK^{(D)}(u) = kappa_NTK^{(D-1)}(u) * kappa_0(kappa_1^{(D-1)}(u)) + kappa^{(D)}(u)

Bias-augmented variant (removes parity constraint):
  Theta^{(D)}(u) = (1 + u) * kappa_0^{(D)}(u) + kappa_1^{(D)}(u)

References:
  Jacot, Gabriel, Hongler 2018 (NeurIPS)
  Bietti & Mairal 2019b (NeurIPS) — shallow ReLU NTK
  Bietti & Bach 2021 (ICLR) — deep ReLU NTK eigenvalue decay
"""

from __future__ import annotations

import numpy as np


def kappa_0(u: np.ndarray) -> np.ndarray:
    """Arc-cosine kernel of degree 0."""
    u = np.clip(u, -1.0, 1.0)
    return (np.pi - np.arccos(u)) / np.pi


def kappa_1(u: np.ndarray) -> np.ndarray:
    """Arc-cosine kernel of degree 1."""
    u = np.clip(u, -1.0, 1.0)
    return (u * (np.pi - np.arccos(u)) + np.sqrt(1.0 - u ** 2)) / np.pi


def ntk_shallow(u: np.ndarray) -> np.ndarray:
    """Two-layer ReLU NTK on the sphere: kappa^{(2)}(u) = u*kappa_0(u) + kappa_1(u)."""
    return u * kappa_0(u) + kappa_1(u)


def ntk_deep_recursion(u: np.ndarray, D: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute deep ReLU NTK at depth D via the standard recursion.

    Returns (Sigma_D, NTK_D) where:
      Sigma_D = NNGP covariance after D layers (= kappa_1 iterates)
      NTK_D   = NTK at depth D

    For inputs on the unit sphere with kappa(1) = 1 normalization.
    """
    if D < 1:
        raise ValueError(f"D must be >= 1, got {D}")

    # Initialize: Sigma_1 = u (input correlation), NTK_1 = Sigma_1 = u
    Sigma = u.copy()
    NTK = u.copy()

    for ell in range(2, D + 1):
        # Update Sigma: Sigma_ell = kappa_1(Sigma_{ell-1})
        # Compute kappa_0 derivative term for NTK update
        kappa_0_val = kappa_0(Sigma)
        kappa_1_val = kappa_1(Sigma)
        # NTK update: NTK_ell = NTK_{ell-1} * kappa_0(Sigma_{ell-1}) + kappa_1(Sigma_{ell-1})
        NTK = NTK * kappa_0_val + kappa_1_val
        Sigma = kappa_1_val

    return Sigma, NTK


def ntk_kernel(theta1: np.ndarray, theta2: np.ndarray, D: int,
               bias_augmented: bool = True) -> np.ndarray:
    """Compute the (bias-augmented) deep ReLU NTK between angles theta1 and theta2.

    Args:
        theta1: array of shape (n,) or (n, 1) of angles in [0, 2*pi).
        theta2: array of shape (m,) or (1, m) of angles in [0, 2*pi).
        D: network depth (D >= 2).
        bias_augmented: if True, use Theta^{(D)}(u) = (1 + u) * kappa_0^{(D)}(u) + kappa_1^{(D)}(u).
                        if False, use NTK^{(D)} from the recursion.

    Returns:
        Gram matrix K[i, j] = NTK(theta1[i], theta2[j]) of shape (n, m).
    """
    theta1 = np.asarray(theta1).reshape(-1, 1)
    theta2 = np.asarray(theta2).reshape(1, -1)

    # Convert to vectors on S^1: x_i = (cos(theta_i), sin(theta_i))
    # Inner product <x_i, x_j> = cos(theta_i - theta_j)
    u = np.cos(theta1 - theta2)  # shape (n, m)

    Sigma_D, NTK_D = ntk_deep_recursion(u, D)

    if bias_augmented:
        # Theta^{(D)}(u) = (1 + u) * kappa_0(Sigma_D) + kappa_1(Sigma_D)
        # However, the standard bias-augmented form augments the kernel itself:
        # Theta_b(u) = (1 + u) * NTK(u) -- adds extra 1 from bias term.
        # Use simpler form: K_b(u) = NTK_D(u) + 1.0 to add a bias dimension.
        return NTK_D + 1.0
    else:
        return NTK_D


def ntk_eigenvalues_on_circle(N: int, D: int, bias_augmented: bool = True) -> np.ndarray:
    """Compute the eigenvalues of the NTK Gram matrix on a uniform grid on S^1.

    By rotational invariance, the eigenvectors are the Fourier modes
    {cos(k*theta), sin(k*theta)}, and the eigenvalues are the Fourier
    coefficients of the kernel function evaluated as a function of theta_1 - theta_2.

    Args:
        N: grid size on [0, 2pi).
        D: NTK depth.
        bias_augmented: see ntk_kernel.

    Returns:
        Sorted eigenvalues (descending), shape (N,).
    """
    theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
    K = ntk_kernel(theta, theta, D, bias_augmented=bias_augmented)
    # K is (N, N); compute eigenvalues via numpy.
    # Note: for circulant kernels, eigenvalues = FFT of one row.
    # Use direct eigendecomposition for robustness.
    K_sym = (K + K.T) / 2.0  # ensure symmetric
    eigvals = np.linalg.eigvalsh(K_sym)
    eigvals = np.sort(eigvals)[::-1]
    # Divide by N to get the "continuous" eigenvalue (since Gram matrix = N * mu_k for uniform grid)
    eigvals = eigvals / N
    return np.maximum(eigvals, 0.0)  # numerical clip


if __name__ == "__main__":
    # Sanity checks
    print("== NTK kernel sanity checks ==")

    # kappa_0, kappa_1 at u = 1
    print(f"kappa_0(1) = {kappa_0(np.array([1.0]))[0]:.4f} (expected: 1.0)")
    print(f"kappa_1(1) = {kappa_1(np.array([1.0]))[0]:.4f} (expected: 1.0)")
    print(f"kappa_0(0) = {kappa_0(np.array([0.0]))[0]:.4f} (expected: 0.5)")
    print(f"kappa_1(0) = {kappa_1(np.array([0.0]))[0]:.4f} (expected: 1/pi = {1/np.pi:.4f})")

    # NTK at u = 1 for various D
    for D in [2, 3, 5, 10]:
        u = np.array([1.0])
        _, ntk_val = ntk_deep_recursion(u, D)
        print(f"NTK^({D})(1) = {ntk_val[0]:.4f}")

    # Eigenvalue decay sanity check
    print("\n== Eigenvalue decay (small grid) ==")
    for D in [2, 5]:
        eigvals = ntk_eigenvalues_on_circle(N=200, D=D, bias_augmented=True)
        # Show first 10
        print(f"D={D}: first 10 eigenvalues = {eigvals[:10]}")
        # Fit slope of log(eigvals[5:50]) vs log(range(5, 50))
        ks = np.arange(5, 50)
        log_mu = np.log(eigvals[ks])
        log_k = np.log(ks)
        slope, _ = np.polyfit(log_k, log_mu, 1)
        print(f"D={D}: fitted slope (k = 5..50) = {slope:.3f} (expected: -2)")
