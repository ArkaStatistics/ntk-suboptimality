"""Regenerate figure_3_no_gap.pdf from a given e3 results CSV."""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str,
                    default="results/e3_results_fast_relu_w2048.csv")
    ap.add_argument("--out", type=str,
                    default="figures/figure_3_no_gap.pdf")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    ks = sorted(df["k"].unique())

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    colors_k = plt.cm.viridis(np.linspace(0.05, 0.9, len(ks)))
    for k, color in zip(ks, colors_k):
        for method, ls, marker in [("ntk", "--", "x"), ("erm", "-", "o")]:
            sub = df[(df["k"] == k) & (df["method"] == method)]
            if len(sub) == 0:
                continue
            median = sub.groupby("n")["test_error"].median()
            label = f"k={k}, {method.upper()}" if method == "erm" else None
            ax.loglog(median.index, median.values, linestyle=ls, color=color,
                      marker=marker, markersize=5, label=label)

    ax.set_xlabel(r"Sample size $n$")
    ax.set_ylabel(r"Test $L^2$ error")
    ax.set_title(r"Bandlimited targets $\cos(k\pi z)$ on $\mathbb{S}^1$ "
                 "(solid = ERM, dashed = NTK)")
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved: {args.out}")

    print()
    summary = df.groupby(["k", "n", "method"])["test_error"].median().unstack()
    print(summary.to_string())


if __name__ == "__main__":
    main()
