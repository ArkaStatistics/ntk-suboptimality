"""Two supplementary checks.
(a) Sparse parity d=30, k=4, n=10000: Gaussian and Laplace KRR with the E3 protocol
    (sigma grid {0.5,1,2,4,8}sqrt d / {1,2,4,8,16}sqrt d, 80/20 bandwidth selection, lambda=1e-6,
    RMSE as in e4_parity/kernels_baseline.py), 3 runs; squared, these give the d=30, k=4, n=10^4 cell of the
    supplement's parity table.
(b) Matched control add_tanh (and add_cos) at n=20000, d=25, k=4: kernel accuracy with a wider ridge grid
    and a larger tuning subsample (the protocol of E8).
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from supplement_experiments.common import gram, krr_predict, tune_and_eval, to_t, device
from supplement_experiments.matched_control import target, ALPHA

dev = device(); print("device", dev, flush=True)
out_dir = "results/supplement"

# ---------- (a) parity kernels at n=10000 ----------
def parity(X, k): return np.prod(X[:, :k], axis=1)
def rmse(p, y): return float(torch.sqrt(((p - y) ** 2).mean()).item())

d, k, n, nte = 30, 4, 10000, 5000
rows = []
for run in range(3):
    rng = np.random.default_rng(1000 * d + 100 * k + n + run)
    Xtr = rng.choice([-1.0, 1.0], size=(n, d)); ytr = parity(Xtr, k)
    Xte = rng.choice([-1.0, 1.0], size=(nte, d)); yte = parity(Xte, k)
    # unit-norm rows so that common.gram's rbf (squared distance in [0,4]) matches ||x-y||^2/d
    Xtr_t, Xte_t = to_t(Xtr / math.sqrt(d), dev), to_t(Xte / math.sqrt(d), dev)
    ytr_t, yte_t = to_t(ytr, dev), to_t(yte, dev)
    rec = dict(d=d, k=k, n=n, run=run)
    for name, grid in [("gaussian", [0.5, 1, 2, 4, 8]), ("laplace", [1, 2, 4, 8, 16])]:
        # sigma in original units is s*sqrt(d); with rows scaled by 1/sqrt(d) the matching sigma is s
        ntr = int(0.8 * n); best = (float("inf"), None)
        for s in grid:
            Ktt = gram(name, Xtr_t[:ntr], Xtr_t[:ntr], s); Kvt = gram(name, Xtr_t[ntr:], Xtr_t[:ntr], s)
            e = rmse(krr_predict(Ktt, Kvt, ytr_t[:ntr], 1e-6), ytr_t[ntr:])
            if e < best[0]: best = (e, s)
        s = best[1]
        Ktr = gram(name, Xtr_t, Xtr_t, s); Kte = gram(name, Xte_t, Xtr_t, s)
        rec[name] = rmse(krr_predict(Ktr, Kte, ytr_t, 1e-6), yte_t); rec[name + "_sigma"] = s
        del Ktr, Kte
    Ktr = gram("ntk", Xtr_t, Xtr_t); Kte = gram("ntk", Xte_t, Xtr_t)
    rec["ntk"] = rmse(krr_predict(Ktr, Kte, ytr_t, 1e-4), yte_t)
    del Ktr, Kte
    rows.append(rec); print("parity", rec, flush=True)
pd.DataFrame(rows).to_csv(f"{out_dir}/parity_kernels_d30k4_n10000.csv", index=False)

# ---------- (b) matched control plateau check ----------
d, k = 25, 4
rng0 = np.random.default_rng(7); Xn = rng0.uniform(-1, 1, size=(300000, d))
rows = []
for kind in ["add_tanh", "add_cos"]:
    mu, sd = float(target(Xn, k, kind).mean()), float(target(Xn, k, kind).std())
    std_t = lambda X: (target(X, k, kind) - mu) / sd
    Xte = np.random.default_rng(42).uniform(-1, 1, size=(10000, d)); yte = std_t(Xte)
    Xte_t, yte_t = to_t(Xte / math.sqrt(d), dev), to_t(yte, dev)
    for n in [5000, 20000]:
        for seed in range(2):
            rng = np.random.default_rng(1000 * k + n + seed + hash(kind) % 1000)
            Xtr = rng.uniform(-1, 1, size=(n, d)); ytr = std_t(Xtr)
            Xtr_t, ytr_t = to_t(Xtr / math.sqrt(d), dev), to_t(ytr, dev)
            for name in ["ntk", "gaussian", "laplace"]:
                sig_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
                e0, s0, l0 = tune_and_eval(name, Xtr_t, ytr_t, Xte_t, yte_t, sig_grid)  # paper protocol
                e1, s1, l1 = tune_and_eval(name, Xtr_t, ytr_t, Xte_t, yte_t, sig_grid, tune_cap=min(n, 10000),
                                           lambdas=[1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-2])
                rec = dict(kind=kind, n=n, seed=seed, kernel=name, mse_paper=e0, sigma_paper=s0, lam_paper=l0,
                           mse_wide=e1, sigma_wide=s1, lam_wide=l1)
                rows.append(rec); print("control", rec, flush=True)
            pd.DataFrame(rows).to_csv(f"{out_dir}/matched_control_lamcheck.csv", index=False)
print("done", flush=True)
