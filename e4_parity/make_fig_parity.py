"""Generate figure_4_parity.pdf from e4 results CSV."""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str,
                    default="results/e4_results_parity_d30d50_k3k4.csv")
    ap.add_argument("--out", type=str,
                    default="figures/figure_4_parity.pdf")
    ap.add_argument("--d", type=int, default=30)
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    sub = df[(df["d"] == args.d) & (df["k"] == args.k)].copy()
    if len(sub) == 0:
        raise SystemExit(f"No rows for d={args.d}, k={args.k}")

    agg = sub.groupby(["method", "n"])["test_error"].agg(["median", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=120)

    for method, color, marker, label in [
        ("ntk", "tab:red",  "o", "NTK kernel ridge regression"),
        ("erm", "tab:blue", "s", "2-layer ReLU ERM (Adam)"),
    ]:
        sub_m = agg[agg["method"] == method].sort_values("n")
        if len(sub_m) == 0:
            continue
        ax.errorbar(sub_m["n"], sub_m["median"],
                    yerr=[sub_m["median"] - sub_m["min"], sub_m["max"] - sub_m["median"]],
                    color=color, marker=marker, lw=2, markersize=9, capsize=3, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Sample size $n$", fontsize=12)
    ax.set_ylabel("Test $L^2$ error", fontsize=12)
    ax.set_title(rf"Sparse parity $f^\star(x) = \prod_{{i=1}}^{{{args.k}}} x_i$, $d={args.d}$", fontsize=12)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_ylim(bottom=1e-6)
    plt.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    print(f"Saved: {args.out}")

    # Also print numeric summary
    print()
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
