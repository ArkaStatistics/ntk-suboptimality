#!/usr/bin/env python3
"""Regenerate the four figures in the paper from the saved result CSVs.

    python make_paper_figures.py

Writes into ``figures/``:

    figure_0_sawtooth.pdf          Telgarsky sawtooth g_L for L = 1, 2, 3   (analytic)
    figure_2_eigenvalue_decay.pdf  NTK eigenvalue decay on S^1  (from E2 results)
    figure_3_no_gap.pdf            Bandlimited targets, ERM vs NTK  (from E3 results)
    figure_4_parity.pdf            Sparse parity: NTK/Gaussian/Laplace KRR vs ERM  (E4)
    figure_5_scaling.pdf           Parity gap as a scaling law, d,k sweep  (E4)
    figure_6_control.pdf           Continuous smooth-vs-compositional control  (E3c)

Figures 2-6 are reproduced from the CSVs in ``results/`` (no re-training needed);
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
    """Sparse parity: NTK, Gaussian, Laplace KRR all stall; 2-layer ReLU ERM learns it.

    Kernel baselines (NTK/Gaussian/Laplace) come from e4_kernels_d30_k4.csv if present
    (see e4_parity/kernels_baseline.py); ERM comes from the parity sweep CSV.
    """
    df = pd.read_csv(f"{RESULTS_DIR}/e4_results_parity_d30d50_k3k4.csv")
    erm = df[(df["d"] == d) & (df["k"] == k) & (df["method"] == "erm")]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=120)
    ker_path = f"{RESULTS_DIR}/e4_kernels_d30_k4.csv"
    if os.path.exists(ker_path):
        ker = pd.read_csv(ker_path)
        for col, color, marker, label in [
            ("ntk", "tab:red", "o", "NTK KRR"),
            ("gaussian", "tab:orange", "^", "Gaussian KRR"),
            ("laplace", "tab:green", "v", "Laplace KRR"),
        ]:
            m = ker.groupby("n")[col].median()
            ax.plot(m.index, m.values, color=color, marker=marker, lw=2, markersize=8, label=label)
    else:
        agg = df[(df["d"] == d) & (df["k"] == k) & (df["method"] == "ntk")].groupby("n")["test_error"].median()
        ax.plot(agg.index, agg.values, color="tab:red", marker="o", lw=2, markersize=8, label="NTK KRR")
    e = erm.groupby("n")["test_error"].median()
    ax.plot(e.index, e.values, color="tab:blue", marker="s", lw=2, markersize=9, label="2-layer ReLU ERM (Adam)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Sample size $n$", fontsize=12)
    ax.set_ylabel(r"Test $L^2$ error", fontsize=12)
    ax.set_title(rf"Sparse parity $f^\star(x)=\prod_{{i=1}}^{{{k}}} x_i$, $d={d}$", fontsize=12)
    ax.legend(loc="center left", fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(bottom=1e-7)
    fig.tight_layout()
    out = f"{FIGURES_DIR}/figure_4_parity.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"  saved {out}")


def figure_5_scaling():
    """Parity gap as a scaling law (from results/e4_scaling_sweep.csv).

    (a) ERM MSE vs n at d=30 for k=2..5 (transition marches right with k) with the
    best kernel (dashed) pinned at baseline; (b) ERM transition size n* vs k per d.
    """
    path = f"{RESULTS_DIR}/e4_scaling_sweep.csv"
    if not os.path.exists(path):
        print(f"  skip figure_5 (missing {path})")
        return
    df = pd.read_csv(path)
    df["kbest"] = df[["ntk", "gaussian", "laplace"]].min(axis=1)
    ds = sorted(df["d"].unique()); ks = sorted(df["k"].unique())
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.2, 4.0))
    sub = df[df["d"] == 30]
    for k, c in zip(ks, plt.cm.viridis(np.linspace(0.05, 0.9, len(ks)))):
        g = sub[sub["k"] == k]
        erm = g.groupby("n")["erm"].median()
        axA.plot(erm.index, erm.values, "-o", color=c, markersize=4, lw=1.8, label=f"$k={k}$")
        ker = g.groupby("n")["kbest"].median().dropna()
        axA.plot(ker.index, ker.values, "--x", color=c, markersize=5, lw=1.0, alpha=0.7)
    axA.axhline(0.5, color="gray", ls=":", lw=1)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel(r"Sample size $n$"); axA.set_ylabel(r"Test $L^2$ error (MSE)")
    axA.set_title(r"$d=30$: ERM (solid) vs best kernel (dashed)")
    axA.grid(True, which="both", alpha=0.3)
    axA.legend(title="parity order", ncol=2, loc="lower left")
    NMAX = int(df["n"].max())
    for d, c in zip(ds, plt.cm.plasma(np.linspace(0.1, 0.8, len(ds)))):
        g = df[df["d"] == d]; erm_star = []
        for k in ks:
            em = g[g["k"] == k].groupby("n")["erm"].median()
            et = em.index[em < 0.5]
            erm_star.append(int(et.min()) if len(et) else np.nan)
        axB.plot(ks, erm_star, "-o", color=c, lw=1.8, markersize=6, label=f"$d={d}$")
    axB.axvspan(3.5, ks[-1] + 0.3, color="gray", alpha=0.10)
    axB.text(4.4, 340, "kernels:\nno transition\n(MSE$\\approx$1)", ha="center", va="center",
             fontsize=8, color="dimgray")
    axB.set_yscale("log"); axB.set_xticks(ks)
    axB.set_xlabel(r"Parity order $k$"); axB.set_ylabel(r"ERM transition size $n^\star$ (MSE $<0.5$)")
    axB.set_title(r"ERM sample complexity grows with $(d,k)$")
    axB.grid(True, which="both", alpha=0.3); axB.legend(loc="upper left")
    fig.tight_layout()
    out = f"{FIGURES_DIR}/figure_5_scaling.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"  saved {out}")


def figure_6_control():
    """Continuous smooth-vs-compositional control pair (from
    results/e3c_continuous_control_v2.csv): kernels track ERM on the smooth additive
    target but stall at baseline on the compositional product of the same sparsity."""
    path = f"{RESULTS_DIR}/e3c_continuous_control_v2.csv"
    if not os.path.exists(path):
        print(f"  skip figure_6 (missing {path})")
        return
    df = pd.read_csv(path)
    d = int(df["d"].iloc[0]); K = int(df["k"].max())
    series = [("ntk", "tab:red", "o", "NTK KRR"),
              ("gaussian", "tab:orange", "^", "Gaussian KRR"),
              ("laplace", "tab:green", "v", "Laplace KRR"),
              ("erm", "tab:blue", "s", "2-layer ReLU (Adam)")]
    fig, axes = plt.subplots(2, 1, figsize=(4.3, 5.4), sharex=True)
    panels = [("smooth", rf"Smooth additive  $\sum_{{j\leq {K}}}\cos(\omega x_j)$"),
              ("comp", rf"Compositional  $\prod_{{j\leq {K}}}\tanh(\alpha x_j)$")]
    for ax, (kind, title) in zip(axes, panels):
        g = df[(df["kind"] == kind) & (df["k"] == K)].sort_values("n")
        for col, color, marker, label in series:
            y = g[col].values; sd = g[col + "_sd"].values; m = ~np.isnan(y)
            ax.errorbar(g["n"].values[m], y[m], yerr=sd[m], color=color, marker=marker,
                        lw=1.8, markersize=6, capsize=2, label=label)
        ax.axhline(1.0, color="gray", ls=":", lw=1)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(400, 26000)
        ax.set_ylabel(r"Test $L^2$ (MSE)"); ax.set_title(title, fontsize=10.5)
        ax.grid(True, which="both", alpha=0.3)
    axes[1].set_xlabel(r"Sample size $n$")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    out = f"{FIGURES_DIR}/figure_6_control.pdf"
    fig.savefig(out); plt.close(fig)
    print(f"  saved {out}  (d={d}, k={K})")


if __name__ == "__main__":
    print("Regenerating paper figures into figures/ ...")
    figure_0_sawtooth()
    figure_2_eigenvalue_decay()
    figure_5_scaling()
    # Figures 3, 4 and 6 in the exact style used in the paper (same CSVs as the
    # figure_3/4/6 functions above, which give a quick alternative layout).
    import runpy, sys
    for script in ("e3_bandlimited/make_fig_e3.py", "e4_parity/make_fig_parity_kernels.py",
                   "e4_parity/make_fig_control.py"):
        sys.argv = [script]
        plt.close("all"); mpl.rcdefaults()   # each script sets its own style
        runpy.run_path(script, run_name="__main__")
        print(f"  ran {script}")
    print("Done.")
