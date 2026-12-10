"""Figure: continuous smooth-vs-compositional control pair (from
results/e3c_continuous_control_v2.csv). Two C^infty targets on [-1,1]^d, same k
coordinates, differing only in interaction order.

Left  (smooth, additive sum of cosines): NTK/Gaussian/Laplace KRR track the trained
      network -- no gap; the kernels are competent.
Right (compositional, product of tanh): all three tuned kernels stay pinned at the
      baseline out to n=2e4, while the network learns it -- a large gap driven by
      interaction structure alone.

Writes figure_6_control.pdf into the manuscript directory (k = headline order).
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
    "legend.fontsize": 8.5, "figure.dpi": 130, "savefig.bbox": "tight",
})

HERE = os.path.dirname(__file__)
CSV = os.path.join(HERE, "..", "results", "e3c_continuous_control_v2.csv")
OUT = os.path.join(HERE, "..", "figures", "figure_6_control.pdf")

df = pd.read_csv(CSV)
d = int(df["d"].iloc[0])
K = int(df["k"].max())  # headline interaction order

SERIES = [
    ("ntk", "tab:red", "o", "NTK KRR"),
    ("gaussian", "tab:orange", "^", "Gaussian KRR"),
    ("laplace", "tab:green", "v", "Laplace KRR"),
    ("erm", "tab:blue", "s", "2-layer ReLU (Adam)"),
]

fig, axes = plt.subplots(2, 1, figsize=(5.7, 3.3), sharex=True)
panels = [("smooth", rf"Smooth additive  $\sum_{{j\leq {K}}}\cos(\omega x_j)$"),
          ("comp", rf"Compositional  $\prod_{{j\leq {K}}}\tanh(\alpha x_j)$")]

for ax, (kind, title) in zip(axes, panels):
    g = df[(df["kind"] == kind) & (df["k"] == K)].sort_values("n")
    for col, color, marker, label in SERIES:
        y = g[col].values
        sd = g[col + "_sd"].values
        m = ~np.isnan(y)
        ax.errorbar(g["n"].values[m], y[m], yerr=sd[m], color=color, marker=marker,
                    lw=1.8, markersize=6, capsize=2, label=label)
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(400, 26000)
    ax.set_ylabel(r"Test $L^2$ (MSE)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, which="both", alpha=0.3)
axes[1].set_xlabel(r"Sample size $n$")
axes[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT)
print("saved", OUT)

# headline gap numbers for the caption
for kind in ["smooth", "comp"]:
    g = df[(df["kind"] == kind) & (df["k"] == K)]
    r = g[g["n"] == g["n"].max()].iloc[0]
    kbest = min(r["ntk"], r["gaussian"], r["laplace"])
    print(f"{kind} k={K} @ n={int(r['n'])}: best kernel={kbest:.3f}  ERM={r['erm']:.4f}  "
          f"ratio={kbest/max(r['erm'],1e-9):.0f}x")
