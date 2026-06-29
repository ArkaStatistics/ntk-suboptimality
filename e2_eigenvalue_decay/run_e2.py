"""
E2: NTK eigenvalue decay on S^1.

Validates Theorem 1: for the bias-augmented deep ReLU NTK on S^1, eigenvalues
satisfy mu_k ~ k^{-2}, with the exponent independent of network depth D.

Outputs:
  - eigenvalues.csv (one column per depth)
  - figure_2_eigenvalue_decay.pdf
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.ntk import ntk_eigenvalues_on_circle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=2000, help="grid size on S^1")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 3, 5, 10])
    parser.add_argument("--bias-augmented", action="store_true", default=True)
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "../results"))
    parser.add_argument("--figures-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "../figures"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    print(f"E2: NTK eigenvalue decay")
    print(f"  N = {args.N}")
    print(f"  depths = {args.depths}")
    print(f"  bias-augmented = {args.bias_augmented}")

    eigvals_by_D = {}
    timings = {}
    for D in args.depths:
        t0 = time.time()
        eigvals = ntk_eigenvalues_on_circle(N=args.N, D=D, bias_augmented=args.bias_augmented)
        timings[D] = time.time() - t0
        eigvals_by_D[D] = eigvals
        print(f"  D = {D:3d}: {timings[D]:.2f}s, top eigvals = {eigvals[:5]}")

    # Save CSV
    df = pd.DataFrame({f"D={D}": eigvals_by_D[D] for D in args.depths})
    df.index.name = "rank"
    csv_path = os.path.join(args.output_dir, "e2_eigenvalues.csv")
    df.to_csv(csv_path)
    print(f"  Saved eigenvalues to {csv_path}")

    # Fit slopes in the *asymptotic-clean* window k in [N/40, N/8].
    # Rationale: below N/40 the eigenvalues have preasymptotic O(1/k) corrections
    # that bias the slope steeper than -2; above N/8 spectral leakage / aliasing
    # near Nyquist (k ~ N/2) biases the slope shallower than -2. The middle
    # window k in [N/40, N/8] is the clean asymptotic regime.
    k_fit_min = max(10, args.N // 40)
    k_fit_max = args.N // 8
    print(f"\nFitted slopes (asymptotic window k = {k_fit_min}..{k_fit_max}, expected: -2):")
    slopes = {}
    intercepts = {}
    for D in args.depths:
        eigvals = eigvals_by_D[D]
        ks = np.arange(k_fit_min, k_fit_max + 1)
        mu = eigvals[ks]
        mask = mu > 1e-15
        ks_use = ks[mask]
        mu_use = mu[mask]
        log_k = np.log(ks_use.astype(float))
        log_mu = np.log(mu_use)
        slope, intercept = np.polyfit(log_k, log_mu, 1)
        slopes[D] = slope
        intercepts[D] = intercept
        print(f"  D = {D:3d}: slope = {slope:+.4f}, intercept = {intercept:+.4f}")

    # Also report raw slope on the wider range for transparency
    print(f"\nFor comparison, raw slopes on k = 10..{args.N // 4} (includes preasymptotic + edge):")
    for D in args.depths:
        eigvals = eigvals_by_D[D]
        ks_raw = np.arange(10, args.N // 4 + 1)
        mu_raw = eigvals[ks_raw]
        mask = mu_raw > 1e-15
        slope_raw, _ = np.polyfit(np.log(ks_raw[mask].astype(float)), np.log(mu_raw[mask]), 1)
        print(f"  D = {D:3d}: raw slope = {slope_raw:+.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(6.5, 4.8), dpi=120)

    # Plot eigenvalue decay on log-log
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(args.depths)))
    ks_plot = np.arange(1, args.N // 2)

    for D, color in zip(args.depths, colors):
        eigvals = eigvals_by_D[D]
        mu = eigvals[ks_plot]
        mask = mu > 1e-15
        ax.loglog(ks_plot[mask], mu[mask], "o-", color=color, label=f"D = {D}", markersize=2.5, linewidth=1)

    # Reference line k^{-2}
    k_ref = np.array([ks_plot[0], ks_plot[-1] // 2])
    ref_val = eigvals_by_D[args.depths[0]][ks_plot[0]]
    ax.loglog(k_ref, ref_val * (k_ref / k_ref[0]) ** -2, "k--", alpha=0.5, label=r"$k^{-2}$ reference")

    ax.set_xlabel(r"Eigenvalue rank $k$", fontsize=11)
    ax.set_ylabel(r"$\mu_k(D)$", fontsize=11)
    ax.set_title(r"NTK eigenvalue decay on $\mathbb{S}^1$ (bias-augmented)", fontsize=12)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(args.figures_dir, "figure_2_eigenvalue_decay.pdf")
    plt.savefig(fig_path)
    plt.close()
    print(f"\n  Saved figure to {fig_path}")

    # Save slopes summary
    slopes_df = pd.DataFrame({"D": list(slopes.keys()), "slope": list(slopes.values())})
    slopes_path = os.path.join(args.output_dir, "e2_slopes.csv")
    slopes_df.to_csv(slopes_path, index=False)
    print(f"  Saved slopes to {slopes_path}")

    print("\n=== E2 done ===")
    print(f"Verdict: theory predicts slope = -2 for all D. Measured slopes:")
    for D, s in slopes.items():
        ok = "OK" if abs(s + 2) < 0.15 else "OFF"
        print(f"  D = {D:3d}: slope = {s:+.3f} [{ok}]")


if __name__ == "__main__":
    main()
