"""
E1: Sample complexity scaling with depth L (the headline experiment).

Validates Corollary 3:
  - NTK kernel ridge regression on g_L: n_NTK ~ 4^L (exponential).
  - Fixed-architecture ERM on g_L:      n_ERM ~ L^c (polynomial).

For each L in {2, ..., 8}, sweep sample size n on a log-spaced grid and
measure test L^2 error for both estimators. Find threshold n*(L) for each
method, plot log(n*) vs L.

Outputs:
  - e1_results.csv: rows of (L, n, method, run_id, test_error, train_loss)
  - figure_1_sample_complexity.pdf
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

from src.sawtooth import g_L_circle, g_L, g_L_smooth
from src.ntk import ntk_kernel
from src.erm import ERMConfig, train_erm_best_of_K, predict_with_model
from src.utils import (
    DataConfig, sample_uniform, lift_to_circle, l2_error, theta_of, set_seed
)


def ntk_krr_predict(z_train, y_train, z_test, D, lambda_reg):
    """Closed-form NTK kernel ridge regression.

    z_train, z_test in [0, 1]. We lift to S^1 via theta = pi * z.
    """
    theta_train = theta_of(np.asarray(z_train))
    theta_test = theta_of(np.asarray(z_test))

    K_train = ntk_kernel(theta_train, theta_train, D=D, bias_augmented=True)
    K_test = ntk_kernel(theta_test, theta_train, D=D, bias_augmented=True)

    # Solve (K + lambda I) alpha = y
    n = len(z_train)
    K_reg = K_train + lambda_reg * np.eye(n)
    alpha = np.linalg.solve(K_reg, y_train)
    pred = K_test @ alpha
    return pred


def best_lambda_krr(z_train, y_train, D, lambdas=(1e-6, 1e-4, 1e-2)):
    """Pick best lambda via held-out validation (80/20 split)."""
    n = len(z_train)
    n_val = max(20, n // 5)
    perm = np.random.permutation(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    z_tr, y_tr = z_train[tr_idx], y_train[tr_idx]
    z_val, y_val = z_train[val_idx], y_train[val_idx]
    best_lambda, best_err = None, float("inf")
    for lam in lambdas:
        pred = ntk_krr_predict(z_tr, y_tr, z_val, D, lam)
        err = l2_error(pred, y_val)
        if err < best_err:
            best_err, best_lambda = err, lam
    return best_lambda


def evaluate_method(method, z_train, y_train, target_fn, L_witness, D_ntk,
                   K_seeds=5, n_grid_test=10000, w_erm=2, use_telg_init=True,
                   L_erm=None, optimizer="adam", arch="mlp", n_epochs=5000):
    """Train and evaluate a single method.

    Returns dict with keys: test_error, train_loss, time_seconds.
    """
    z_test = np.linspace(0.0, 1.0, n_grid_test)
    y_test = target_fn(z_test)

    t0 = time.time()
    if method == "ntk":
        lam = best_lambda_krr(z_train, y_train, D=D_ntk)
        pred = ntk_krr_predict(z_train, y_train, z_test, D=D_ntk, lambda_reg=lam)
        train_pred = ntk_krr_predict(z_train, y_train, z_train, D=D_ntk, lambda_reg=lam)
        train_loss = l2_error(train_pred, y_train)
        info = {"lambda": lam}
    elif method == "erm":
        # Determine device: prefer GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # Network depth: independent of sawtooth depth (L_erm default = L_witness)
        L_network = L_erm if L_erm is not None else L_witness
        # Telgarsky init only meaningful when network depth == sawtooth depth AND width matches
        telg_init_effective = use_telg_init and (L_network == L_witness) and (w_erm == 2)
        # For resmlp, Telgarsky init doesn't apply (architecture is different)
        telg_init_safe = telg_init_effective and arch == "mlp"
        config = ERMConfig(
            L=L_network, w=w_erm,
            weight_decay=1e-5,
            learning_rate=5e-3 if optimizer == "adam" else 1.0,
            n_epochs=n_epochs,
            K_seeds=K_seeds,
            use_telgarsky_init=telg_init_safe,
            device=device,
            optimizer=optimizer,
            arch=arch,
        )
        model, run_info = train_erm_best_of_K(z_train, y_train, config)
        pred = predict_with_model(model, z_test)
        train_loss = run_info["best_loss"]
        info = run_info
    else:
        raise ValueError(f"Unknown method: {method}")

    err = l2_error(pred, y_test)
    elapsed = time.time() - t0
    return {"test_error": err, "train_loss": train_loss, "time_seconds": elapsed, "info": info}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8],
                        help="Sawtooth depths L to sweep")
    parser.add_argument("--ns", type=int, nargs="+",
                        default=[100, 200, 500, 1000, 2000, 5000, 10000],
                        help="Sample sizes to sweep")
    parser.add_argument("--n-runs", type=int, default=3, help="Independent runs per (L, n)")
    parser.add_argument("--D-ntk", type=int, default=4, help="NTK network depth (held fixed)")
    parser.add_argument("--K-seeds", type=int, default=5, help="Random seeds for ERM best-of-K")
    parser.add_argument("--w-erm", type=int, default=2,
                        help="ERM network width (default 2 = minimal Telgarsky; use 16+ for overparameterized)")
    parser.add_argument("--L-mult", type=int, default=1,
                        help="ERM network depth = L_mult * sawtooth depth L (default 1 = matched depth)")
    parser.add_argument("--use-telgarsky-init", action="store_true", default=False,
                        help="Whether to include Telgarsky init as one of K_seeds. Default False (overparam regime works from random init)")
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "lbfgs"],
                        help="Optimizer for ERM (default adam; lbfgs uses second-order info for small non-convex problems)")
    parser.add_argument("--arch", type=str, default="mlp", choices=["mlp", "resmlp"],
                        help="ERM architecture (default mlp; resmlp adds skip connections per Parhi-Nowak Thm 3.2)")
    parser.add_argument("--n-epochs", type=int, default=5000,
                        help="Number of Adam epochs (or L-BFGS outer steps in scaled form)")
    parser.add_argument("--witness", type=str, default="telgarsky", choices=["telgarsky", "smooth"],
                        help="Witness function: 'telgarsky' (piecewise-linear iterator) or 'smooth' (sin^2(pi z) iterator)")
    parser.add_argument("--noise-std", type=float, default=0.0,
                        help="Gaussian noise std (0 = noiseless headline)")
    parser.add_argument("--threshold", type=float, default=0.01,
                        help="L^2 error threshold for n*(L)")
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "../results"))
    parser.add_argument("--figures-dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "../figures"))
    parser.add_argument("--tag", type=str, default="noiseless",
                        help="Tag to append to output filenames (e.g. 'noiseless', 'noisy')")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.figures_dir, exist_ok=True)

    print("=" * 60)
    print(f"E1: Sample complexity scaling [tag={args.tag}]")
    print(f"  Depths L: {args.depths}")
    print(f"  Sample sizes n: {args.ns}")
    print(f"  Runs per (L, n): {args.n_runs}")
    print(f"  NTK network depth D: {args.D_ntk}")
    print(f"  ERM best-of-K: K = {args.K_seeds}")
    print(f"  Noise std: {args.noise_std}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    rows = []
    methods = ["ntk", "erm"]
    # Select witness function
    if args.witness == "telgarsky":
        witness_fn = g_L
    elif args.witness == "smooth":
        witness_fn = g_L_smooth
    else:
        raise ValueError(f"Unknown witness: {args.witness}")
    print(f"  Witness: {args.witness}")
    for L in args.depths:
        target_fn = lambda z, L=L: witness_fn(z, L)
        for n in args.ns:
            # NTK Gram matrix is n^2 — skip if too large
            if n > 5000:
                print(f"  L={L}, n={n}: skipping NTK (Gram matrix too large)")
                methods_this = ["erm"]
            else:
                methods_this = methods

            for run in range(args.n_runs):
                seed = 1000 * L + n + run
                rng = np.random.default_rng(seed)
                z_train = rng.uniform(0, 1, size=n)
                y_train = target_fn(z_train)
                if args.noise_std > 0:
                    y_train = y_train + rng.normal(0, args.noise_std, size=n)

                for method in methods_this:
                    set_seed(seed)
                    result = evaluate_method(method, z_train, y_train,
                                            target_fn, L_witness=L,
                                            D_ntk=args.D_ntk, K_seeds=args.K_seeds,
                                            w_erm=args.w_erm,
                                            use_telg_init=args.use_telgarsky_init,
                                            L_erm=args.L_mult * L,
                                            optimizer=args.optimizer,
                                            arch=args.arch,
                                            n_epochs=args.n_epochs)
                    row = {
                        "L": L, "n": n, "method": method, "run": run,
                        "test_error": result["test_error"],
                        "train_loss": result["train_loss"],
                        "time_s": result["time_seconds"],
                    }
                    rows.append(row)
                    print(f"  L={L}, n={n:6d}, run={run}, {method:3s}: "
                          f"err={result['test_error']:.4e}, "
                          f"train={result['train_loss']:.4e}, "
                          f"t={result['time_seconds']:.1f}s")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.output_dir, f"e1_results_{args.tag}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to {csv_path}")

    # ===== Plot Figure 1 =====
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=120)

    # Panel A: Sample complexity scaling (the headline plot)
    ax = axes[0]
    threshold = args.threshold
    for method, marker, color in [("ntk", "o", "tab:red"), ("erm", "s", "tab:blue")]:
        df_method = df[df["method"] == method]
        n_stars = []
        Ls_with_data = []
        for L in args.depths:
            df_L = df_method[df_method["L"] == L]
            # Aggregate (median) over runs
            median_err = df_L.groupby("n")["test_error"].median()
            # Smallest n meeting threshold
            below = median_err[median_err <= threshold]
            if len(below) > 0:
                n_star = below.index.min()
                n_stars.append(n_star)
                Ls_with_data.append(L)
        if len(n_stars) >= 2:
            ax.semilogy(Ls_with_data, n_stars, marker=marker, color=color,
                       label=f"{method.upper()}", linewidth=2, markersize=7)
    # Reference lines
    Ls_arr = np.array(args.depths, dtype=float)
    ax.semilogy(Ls_arr, 4.0 ** Ls_arr, "k--", alpha=0.4, label=r"$4^L$ reference")
    ax.semilogy(Ls_arr, Ls_arr ** 4, "k:", alpha=0.4, label=r"$L^4$ reference")
    ax.set_xlabel(r"Sawtooth depth $L$", fontsize=11)
    ax.set_ylabel(r"$n^\star$ to achieve test error $\le %g$" % threshold, fontsize=11)
    ax.set_title("(a) Sample complexity vs depth", fontsize=12)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)

    # Panel B: Test error vs n, faceted by L
    ax = axes[1]
    colors_L = plt.cm.plasma(np.linspace(0.1, 0.85, len(args.depths)))
    for L, color in zip(args.depths, colors_L):
        for method, linestyle in [("ntk", "--"), ("erm", "-")]:
            df_Lm = df[(df["L"] == L) & (df["method"] == method)]
            if len(df_Lm) == 0:
                continue
            median = df_Lm.groupby("n")["test_error"].median()
            ax.loglog(median.index, median.values, linestyle=linestyle, color=color,
                     marker="o" if method == "erm" else "x", markersize=4,
                     label=f"L={L}, {method.upper()}" if method == "erm" else None)
    ax.axhline(args.threshold, color="k", linestyle=":", alpha=0.4)
    ax.set_xlabel(r"Sample size $n$", fontsize=11)
    ax.set_ylabel(r"Test $L^2$ error", fontsize=11)
    ax.set_title(r"(b) Test error vs $n$ (solid: ERM, dashed: NTK)", fontsize=12)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(args.figures_dir, f"figure_1_sample_complexity_{args.tag}.pdf")
    plt.savefig(fig_path)
    plt.close()
    print(f"Saved figure to {fig_path}")

    print("\n=== E1 done ===")


if __name__ == "__main__":
    main()
