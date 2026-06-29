"""
E3: Bandlimited compositional targets have no exponential gap.

Sanity check / non-vacuity test for Corollary 4. Targets with bandlimited
Fourier support (e.g., low-frequency cosines) and bounded architectural
complexity should be learnable by both NTK and ERM at polynomial rates.

For each frequency k in {1, 2, 3, 4, 5}, train both methods on f_k(z) = cos(k*pi*z)
(which is bandlimited at frequency k on S^1) and verify that test error
decreases comparably with n for both methods.

Outputs:
  - e3_results.csv
  - figure_3_no_gap.pdf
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
import torch

from src.ntk import ntk_kernel
from src.erm import ERMConfig, train_erm_best_of_K, predict_with_model
from src.utils import l2_error, theta_of, set_seed


def make_bandlimited_target(k: int):
    """Return target_fn(z) = cos(k * pi * z) for z in [0, 1].

    On the embedding theta = pi * z, this is cos(k * theta) — Fourier mass
    is concentrated at integer frequency k, hence bandlimited at frequency k.
    """
    def target_fn(z):
        return np.cos(k * np.pi * z)
    return target_fn


def ntk_krr_predict(z_train, y_train, z_test, D, lambda_reg):
    """Same as in run_e1.py — duplicated for self-containment."""
    theta_train = theta_of(np.asarray(z_train))
    theta_test = theta_of(np.asarray(z_test))
    K_train = ntk_kernel(theta_train, theta_train, D=D, bias_augmented=True)
    K_test = ntk_kernel(theta_test, theta_train, D=D, bias_augmented=True)
    n = len(z_train)
    K_reg = K_train + lambda_reg * np.eye(n)
    alpha = np.linalg.solve(K_reg, y_train)
    return K_test @ alpha


def best_lambda_krr(z_train, y_train, D, lambdas=(1e-6, 1e-4, 1e-2)):
    n = len(z_train)
    n_val = max(20, n // 5)
    perm = np.random.permutation(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    z_tr, y_tr = z_train[tr_idx], y_train[tr_idx]
    z_val, y_val = z_train[val_idx], y_train[val_idx]
    best_lam, best_err = lambdas[0], float("inf")
    for lam in lambdas:
        pred = ntk_krr_predict(z_tr, y_tr, z_val, D, lam)
        err = l2_error(pred, y_val)
        if err < best_err:
            best_err, best_lam = err, lam
    return best_lam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                        help="Bandlimit frequencies to test")
    parser.add_argument("--ns", type=int, nargs="+",
                        default=[50, 100, 200, 500, 1000, 2000, 5000],
                        help="Sample sizes to sweep")
    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--D-ntk", type=int, default=4)
    parser.add_argument("--L-arch", type=int, default=3,
                        help="ERM architecture depth (held fixed; small)")
    parser.add_argument("--w-arch", type=int, default=8,
                        help="ERM architecture width (held fixed; small)")
    parser.add_argument("--K-seeds", type=int, default=3)
    parser.add_argument("--n-epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "../results"))
    parser.add_argument("--figures-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "../figures"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    print("=" * 60)
    print(f"E3: Bandlimited targets — no exponential gap")
    print(f"  Frequencies k: {args.ks}")
    print(f"  Sample sizes n: {args.ns}")
    print(f"  Runs per (k, n): {args.n_runs}")
    print(f"  NTK depth D: {args.D_ntk}")
    print(f"  ERM arch: depth {args.L_arch}, width {args.w_arch}")
    print(f"  CUDA: {torch.cuda.is_available()}")
    print("=" * 60)

    rows = []
    for k in args.ks:
        target_fn = make_bandlimited_target(k)
        for n in args.ns:
            if n > 5000:
                methods_this = ["erm"]
            else:
                methods_this = ["ntk", "erm"]

            for run in range(args.n_runs):
                seed = 100 * k + n + run
                rng = np.random.default_rng(seed)
                z_train = rng.uniform(0, 1, size=n)
                y_train = target_fn(z_train)
                z_test = np.linspace(0, 1, 5000)
                y_test = target_fn(z_test)

                for method in methods_this:
                    set_seed(seed)
                    t0 = time.time()
                    if method == "ntk":
                        lam = best_lambda_krr(z_train, y_train, D=args.D_ntk)
                        pred = ntk_krr_predict(z_train, y_train, z_test,
                                              D=args.D_ntk, lambda_reg=lam)
                    else:
                        config = ERMConfig(
                            L=args.L_arch, w=args.w_arch,
                            weight_decay=1e-5, learning_rate=args.lr,
                            n_epochs=args.n_epochs, K_seeds=args.K_seeds,
                            use_telgarsky_init=False,
                            device="cuda" if torch.cuda.is_available() else "cpu",
                        )
                        model, _ = train_erm_best_of_K(z_train, y_train, config)
                        pred = predict_with_model(model, z_test)
                    err = l2_error(pred, y_test)
                    rows.append({
                        "k": k, "n": n, "method": method, "run": run,
                        "test_error": err, "time_s": time.time() - t0,
                    })
                    print(f"  k={k}, n={n:5d}, run={run}, {method:3s}: "
                          f"err={err:.4e}, t={time.time()-t0:.1f}s")

    df = pd.DataFrame(rows)
    suffix = f"_{args.tag}" if args.tag else ""
    csv_path = os.path.join(args.output_dir, f"e3_results{suffix}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved to {csv_path}")

    # ===== Plot =====
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(args.ks)))
    for k, color in zip(args.ks, colors):
        for method, linestyle, marker in [("ntk", "--", "x"), ("erm", "-", "o")]:
            df_km = df[(df["k"] == k) & (df["method"] == method)]
            if len(df_km) == 0:
                continue
            median = df_km.groupby("n")["test_error"].median()
            ax.loglog(median.index, median.values, linestyle=linestyle,
                     color=color, marker=marker, markersize=5,
                     label=f"k={k}, {method.upper()}" if method == "erm" else None)
    ax.set_xlabel(r"Sample size $n$", fontsize=11)
    ax.set_ylabel(r"Test $L^2$ error", fontsize=11)
    ax.set_title(r"Bandlimited targets $\cos(k\pi z)$: both methods converge",
                fontsize=12)
    ax.legend(fontsize=8, loc="lower left", ncol=2,
              title="solid: ERM, dashed: NTK")
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(args.figures_dir, "figure_3_no_gap.pdf")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved figure to {fig_path}")

    print("\n=== E3 done ===")
    print("Verdict: bandlimited targets should show similar convergence rates")
    print("         for both methods, validating Corollary 4.")


if __name__ == "__main__":
    main()
