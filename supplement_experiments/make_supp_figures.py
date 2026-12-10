"""Supplementary figures for E6-E9 (figure_R1..R4). Reads results/supplement/*.csv; writes figures/figure_R*.pdf. Run from the repo root."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5, "figure.dpi": 130, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False})
R = "results/supplement/"; OUT = "figures/"
C = {"ntk": "#2a78d6", "gaussian": "#1baf7a", "laplace": "#eda100", "mlp": "#eb6834", "erm": "#eb6834", "equi": "#2a78d6", "jitter": "#1baf7a", "iid": "#eb6834"}
M = {"ntk": "o", "gaussian": "s", "laplace": "^", "mlp": "D", "erm": "D", "equi": "o", "jitter": "s", "iid": "^"}
NAME = {"ntk": "NTK KRR", "gaussian": "Gaussian KRR", "laplace": "Laplace KRR", "mlp": "2-layer ReLU (Adam)", "equi": "equispaced", "jitter": "jittered grid", "iid": "i.i.d. uniform"}
def save(fig, name): fig.savefig(OUT + name + ".pdf"); fig.savefig(OUT + name + ".png", dpi=160); plt.close(fig); print("wrote", name)

# ---- R1: sawtooth under three designs  ----
df = pd.read_csv(R + "sawtooth_design.csv")
g = df.groupby(["L", "kstar", "n", "design", "seed"]).agg(mse=("mse", "min"), coef=("coef_ratio", "max"), var=("var", "first")).reset_index()
m = g.groupby(["L", "kstar", "n", "design"]).agg(mse=("mse", "median"), coef=("coef", "median"), var=("var", "first")).reset_index()
m["rel"] = m.mse / m["var"]
thr = []
for (L, ks, des), sub in m.groupby(["L", "kstar", "design"]):
    sub = sub.sort_values("n"); n = sub.n.values; r = sub.rel.values; idx = np.where(r <= 0.5)[0]
    if len(idx) == 0: continue
    i = idx[0]; t = n[0] if i == 0 else np.exp(np.interp(np.log(0.5), [np.log(r[i]), np.log(r[i - 1])], [np.log(n[i]), np.log(n[i - 1])]))
    thr.append(dict(L=L, kstar=ks, design=des, n_half=t))
thr = pd.DataFrame(thr)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
ax = axes[0]
for des in ["equi", "jitter", "iid"]:
    s = thr[(thr.design == des) & (thr.L >= 4)]
    ax.plot(s.L, s.n_half, marker=M[des], color=C[des], lw=1.8, ms=5.5, label=NAME[des])
Ls = np.arange(4, 11); ax.plot(Ls, 2.0 * 2.0 ** Ls, color="gray", ls=":", lw=1, label=r"$2\cdot 2^L$")
ax.set_yscale("log", base=2); ax.set_xlabel(r"target depth $L$  ($k^\star=2^L$)"); ax.set_ylabel(r"$n$ for relative error $\leq 1/2$")
ax.set_title("Sample size doubles per layer, every design"); ax.legend(loc="upper left", frameon=False)
ax = axes[1]
for des in ["equi", "jitter", "iid"]:
    s = m[(m.design == des) & (m.L >= 6)]
    ax.scatter(s.n / s.kstar, s.coef, s=16, marker=M[des], color=C[des], alpha=0.8, label=NAME[des])
ax.set_xscale("log"); ax.set_xlabel(r"$n / k^\star$"); ax.set_ylabel(r"recovered energy at $k^\star$ (fraction)")
ax.axvline(1, color="gray", ls=":", lw=1); ax.set_title(r"Recovered energy at $k^\star$, $L=6..10$"); ax.legend(frameon=False, loc="upper left")
save(fig, "figure_R1_sawtooth_designs")

# ---- R2: MNIST compositional vs additive labels ----
mn = pd.read_csv(R + "real_mnist.csv"); big = pd.read_csv(R + "real_mnist_big.csv")
mn = pd.concat([mn[~((mn.n == 20000) & mn.k.isin([2, 3]))], big])
panels = [("2 images: product of parities", mn[(mn.k == 2) & (mn.label == "product")]), ("2 images: sum of parities", mn[(mn.k == 2) & (mn.label == "additive")]),
          ("3 images: product of parities", mn[(mn.k == 3) & (mn.label == "product")]), ("3 images: sum of parities", mn[(mn.k == 3) & (mn.label == "additive")])]
fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharex=True, constrained_layout=True)
for ax, (title, s) in zip(axes.ravel(), panels):
    a = s.groupby("n").agg(**{f"{c}_m": (c, "mean") for c in ["ntk", "gaussian", "laplace", "mlp"]}, **{f"{c}_s": (c, "std") for c in ["ntk", "gaussian", "laplace", "mlp"]}).reset_index()
    for c in ["ntk", "gaussian", "laplace", "mlp"]:
        ax.errorbar(a.n, a[f"{c}_m"], yerr=a[f"{c}_s"].fillna(0), marker=M[c], color=C[c], lw=1.6, ms=5, capsize=2, label=NAME[c])
    ax.axhline(1.0, color="gray", ls=":", lw=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title); ax.set_xlim(700, 7e4)
for ax in axes[:, 0]: ax.set_ylabel("test MSE")
for ax in axes[-1]: ax.set_xlabel(r"training samples $n$")
axes[0, 0].legend(frameon=False, loc="lower left")
save(fig, "figure_R2_mnist")

# ---- R3: MNIST label spectra in the empirical NTK eigenbasis (n = 20000) ----
sm = pd.read_csv(R + "real_mnist_spectrum.csv")
fig, ax = plt.subplots(1, 1, figsize=(3.7, 3.0), constrained_layout=True)
styles = {("1", "product"): ("#2a78d6", "-", "1 image: parity"), ("2", "additive"): ("#1baf7a", "-", "2 images: sum"), ("2", "product"): ("#1baf7a", "--", "2 images: product"),
          ("3", "additive"): ("#eb6834", "-", "3 images: sum"), ("3", "product"): ("#eb6834", "--", "3 images: product"), ("1", "random"): ("gray", ":", "random labels")}
for (k, lab), (col, ls, name) in styles.items():
    s = sm[(sm.k == int(k)) & (sm.label == lab)].sort_values("rank")
    ax.plot(s["rank"], s.cum_energy, color=col, ls=ls, lw=1.8, label=name)
ax.set_xscale("log"); ax.set_xlabel(r"NTK eigenmode rank ($n = 20000$)"); ax.set_ylabel("cumulative label energy"); ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=7.5, loc="upper left")
save(fig, "figure_R3_mnist_spectra")
print(sm.groupby(["k","label"])[["rank50","rank90"]].first())

# ---- R4: parity all inits + matched-factor control (kernels from the wide ridge grid; ERM from the paper protocol) ----
q = pd.read_csv(R + "parity_allseeds.csv"); c = pd.read_csv(R + "matched_control.csv"); cw = pd.read_csv(R + "matched_control_wide.csv")
for mm in ["ntk", "gaussian", "laplace"]:
    c = c.drop(columns=[mm, mm + "_sd"]).merge(cw[["kind", "n", mm, mm + "_sd"]], on=["kind", "n"], how="left")
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
ax = axes[0]
for n, s in q.groupby("n"):
    ax.scatter(np.full(len(s), n) * np.exp(np.random.default_rng(0).uniform(-0.06, 0.06, len(s))), s.test_mse, s=14, color="#2a78d6", alpha=0.6)
rate = q.groupby("n").success.mean()
for n, r in rate.items(): ax.annotate(f"{int(round(r*24))}/24", (n, 3.0), ha="center", fontsize=8, color="#52514e")
ax.axhline(0.1, color="gray", ls=":", lw=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-7, 6)
ax.set_xlabel(r"$n$"); ax.set_ylabel("test MSE, every run"); ax.set_title("Sparse parity ($d$=30, $k$=4): all 24 runs per $n$")
ax = axes[1]
for kind, ls, lab in [("add_tanh", "-", "sum"), ("comp", "--", "product")]:
    s = c[c.kind == kind].sort_values("n")
    for meth in ["ntk", "gaussian", "laplace", "erm"]:
        key = "mlp" if meth == "erm" else meth
        nm = "2-layer ReLU" if key == "mlp" else NAME[key].replace(" KRR", "")
        ax.plot(s.n, s[meth].clip(lower=1e-6), ls=ls, marker=M[key], color=C[key], lw=1.6, ms=4.5, label=f"{nm}, {lab}")
ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(1, color="gray", ls=":", lw=1); ax.set_xlabel(r"$n$"); ax.set_ylabel("test MSE")
ax.set_title(r"$\sum_j\tanh(\alpha x_j)$ vs $\prod_j\tanh(\alpha x_j)$, $d$=25, $k$=4"); ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower left")
save(fig, "figure_R4_parity_control")
c.to_csv(R + "matched_control_merged.csv", index=False)
print(c[["kind","n","ntk","gaussian","laplace","erm"]].round(5).to_string())
