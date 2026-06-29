#!/usr/bin/env python3
"""Regenerate the four figures in the paper from the saved result CSVs.

    python make_paper_figures.py

Writes into ``figures/``:

    figure_0_sawtooth.pdf          Telgarsky sawtooth g_L for L = 1, 2, 3   (analytic)
    figure_2_eigenvalue_decay.pdf  NTK eigenvalue decay on S^1  (from E2 results)
    figure_3_no_gap.pdf            Bandlimited targets, ERM vs NTK  (from E3 results)
    figure_4_parity.pdf            Sparse parity, ERM vs NTK  (from E4 results)

Figures 2-4 are reproduced from the CSVs in ``results/`` (no re-training needed);
figure 0 is computed directly from the analytic construction in ``src/sawtooth.py``.
To re-run the underlying experiments instead, see the ``run_*.py`` scripts in each
``eN_*`` directory and the README.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from src.sawtooth import g_L

mpl.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "figure.dpi": 130,
    "savefig.bbox": "tight",
})

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)


def figure_0_sawtooth():
    """The Telgarsky sawtooth g_L for L = 1, 2, 3 (2^{L-1} peaks)."""
    z = np.linspace(0.0, 1.0, 4000)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.7), sharey=True)
    for ax, L in zip(axes, [1, 2, 3]):
        ax.plot(z, g_L(z, L), color="tab:blue", linewidth=1.6)
        ax.set_title(rf"$g_{{{L}}}$  ($2^{{{L - 1}}}$ peaks)")
        ax.set_xlabel(r"$z$")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"$g_L(z)$")
    fig.tight_layout()
    out = f"{FIGURES_DIR}/figure_0_sawtooth.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


def figure_2_eigenvalue_decay():
    """NTK eigenvalue decay mu_k(D) ~ D^2 / k^2 on S^1 (bias-augmented kernel)."""
    df = pd.read_csv(f"{RESULTS_DIR}/e2_eigenvalues.csv", index_col="rank")
    depths = [int(c.split("=")[1]) for c in df.columns]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(depths)))
    N = len(df)
    ks = np.arange(1, N // 2)
    for D, color in zip(depths, colors):
        mu = df[f"D={D}"].values[ks]
        mask = mu > 1e-15
        ax.loglog(ks[mask], mu[mask], "o-", color=color, label=f"D = {D}",
                  markersize=2.5, linewidth=1)
    k_ref = np.array([10, 1000])
    mu0 = df[f"D={depths[0]}"].values[k_ref[0]]
    ax.loglog(k_ref, mu0 * (k_ref / k_ref[0]) ** -2.0, "k--", alpha=0.5,
              label=r"$k^{-2}$ reference")
    ax.axvspan(N // 40, N // 8, alpha=0.07, color="gray",
               label=f"fit window [{N // 40}, {N // 8}]")
    ax.set_xlabel(r"Eigenvalue rank $k$")
    ax.set_ylabel(r"$\mu_k(D)$")
    ax.set_title(r"NTK eigenvalue decay on $\mathbb{S}^1$ (bias-augmented)")
    ax.legend(loc="lower left", ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    out = f"{FIGURES_DIR}/figure_2_eigenvalue_decay.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


def figure_3_no_gap():
    """Bandlimited (smooth) targets: ERM and NTK track each other, no exp. gap.

    Uses the wide width-2048 ReLU + L-BFGS E3 run (the configuration in the paper);
    falls back to the default E3 run if that CSV is absent.
    """
    path = f"{RESULTS_DIR}/e3_results_fast_relu_w2048.csv"
    if not os.path.exists(path):
        path = f"{RESULTS_DIR}/e3_results.csv"
    df = pd.read_csv(path)
    ks = sorted(df["k"].unique())
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(ks)))
    for k, color in zip(ks, colors):
        for method, ls, marker in [("ntk", "--", "x"), ("erm", "-", "o")]:
            d = df[(df["k"] == k) & (df["method"] == method)]
            if len(d) == 0:
                continue
            median = d.groupby("n")["test_error"].median()
            ax.loglog(median.index, median.values, linestyle=ls, color=color,
                      marker=marker, markersize=5,
                      label=f"k={k}, {method.upper()}" if method == "erm" else None)
    ax.set_xlabel(r"Sample size $n$")
    ax.set_ylabel(r"Test $L^2$ error")
    ax.set_title(r"Bandlimited targets $\cos(k\pi z)$ on $\mathbb{S}^1$ "
                 "(solid = ERM, dashed = NTK)")
    ax.legend(loc="lower left", ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    out = f"{FIGURES_DIR}/figure_3_no_gap.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out} (from {os.path.basename(path)})")


def figure_4_parity(d=30, k=4):
    """Sparse parity: 2-layer ReLU ERM beats NTK by orders of magnitude."""
    df = pd.read_csv(f"{RESULTS_DIR}/e4_results_parity_d30d50_k3k4.csv")
    sub = df[(df["d"] == d) & (df["k"] == k)]
    agg = sub.groupby(["method", "n"])["test_error"].agg(["median", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=120)
    for method, color, marker, label in [
        ("ntk", "tab:red", "o", "NTK kernel ridge regression"),
        ("erm", "tab:blue", "s", "2-layer ReLU ERM (Adam)"),
    ]:
        m = agg[agg["method"] == method].sort_values("n")
        if len(m) == 0:
            continue
        ax.errorbar(m["n"], m["median"],
                    yerr=[m["median"] - m["min"], m["max"] - m["median"]],
                    color=color, marker=marker, lw=2, markersize=9, capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Sample size $n$", fontsize=12)
    ax.set_ylabel(r"Test $L^2$ error", fontsize=12)
    ax.set_title(rf"Sparse parity $f^\star(x)=\prod_{{i=1}}^{{{k}}} x_i$, $d={d}$", fontsize=12)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(bottom=1e-6)
    fig.tight_layout()
    out = f"{FIGURES_DIR}/figure_4_parity.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


if __name__ == "__main__":
    print("Regenerating paper figures into figures/ ...")
    figure_0_sawtooth()
    figure_2_eigenvalue_decay()
    figure_3_no_gap()
    figure_4_parity()
    print("Done.")
