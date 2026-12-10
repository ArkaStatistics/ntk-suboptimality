"""Regenerate figure_4_parity.pdf with NTK, Gaussian, Laplace KRR (all stall at
baseline) vs 2-layer ReLU ERM (learns it): the gap is generic to isotropic kernels."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams.update({"font.size": 10, "axes.labelsize": 11, "savefig.bbox": "tight"})

here = os.path.dirname(__file__)
res = os.path.join(here, "..", "results")
ker = pd.read_csv(os.path.join(res, "e4_kernels_d30_k4.csv"))
erm = pd.read_csv(os.path.join(res, "e4_results_parity_d30d50_k3k4.csv"))
erm = erm[(erm.d == 30) & (erm.k == 4) & (erm.method == "erm")]

fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=120)
for col, color, marker, label in [
    ("ntk",      "tab:red",    "o", "NTK KRR"),
    ("gaussian", "tab:orange", "^", "Gaussian KRR"),
    ("laplace",  "tab:green",  "v", "Laplace KRR"),
]:
    m = ker.groupby("n")[col].median()
    ax.plot(m.index, m.values, color=color, marker=marker, lw=2, markersize=8, label=label)
e = erm.groupby("n")["test_error"].median()
ax.plot(e.index, e.values, color="tab:blue", marker="s", lw=2, markersize=9, label="2-layer ReLU ERM (Adam)")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Sample size $n$", fontsize=12)
ax.set_ylabel("Test $L^2$ error", fontsize=12)
ax.set_title(r"Sparse parity $f^\star=\prod_{i=1}^{4} x_i$, $d=30$", fontsize=12)
ax.legend(loc="center left", fontsize=9)
ax.grid(True, which="both", alpha=0.3)
ax.set_ylim(bottom=1e-7)
out = os.path.join(here, "..", "figures", "figure_4_parity.pdf")
fig.savefig(out, bbox_inches="tight")
print("saved", out)
print("kernel medians (all ~1 baseline):")
for col in ["ntk", "gaussian", "laplace"]:
    print(f"  {col}: {ker.groupby('n')[col].median().round(3).to_dict()}")
print("ERM median:", e.round(6).to_dict())
