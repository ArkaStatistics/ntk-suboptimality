"""Add Gaussian and Laplace KRR baselines to the sparse-parity experiment, alongside
the NTK, to show the gap is not NTK-specific but generic to isotropic kernels."""
import os, sys, csv, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.ntk import ntk_deep_recursion

def parity(X, k):
    return np.prod(X[:, :k], axis=1)

def ntk_gram(Xa, Xb, D=4):
    u = (Xa @ Xb.T) / Xa.shape[1]          # inputs on the sphere: <x,y>/d
    _, K = ntk_deep_recursion(np.clip(u, -1, 1), D)
    return K + 1.0                          # bias augmentation

def rbf_gram(Xa, Xb, sigma, laplace=False):
    # ||x-y||^2 = 2(d - <x,y>) on {-1,1}^d
    d2 = np.maximum(0.0, 2 * (Xa.shape[1] - Xa @ Xb.T))
    dist = np.sqrt(d2)
    return np.exp(-dist / sigma) if laplace else np.exp(-d2 / (2 * sigma ** 2))

def krr_err(Ktr, Kte, y_tr, y_te, lam=1e-6):
    n = len(y_tr)
    alpha = np.linalg.solve(Ktr + n * lam * np.eye(n), y_tr)
    pred = Kte @ alpha
    return math.sqrt(np.mean((pred - y_te) ** 2))

def best_rbf(Xtr, ytr, Xte, yte, laplace):
    # tune bandwidth on a small held-out split; sigma scale ~ sqrt(d)
    d = Xtr.shape[1]
    sig_grid = [0.5, 1, 2, 4, 8] if not laplace else [1, 2, 4, 8, 16]
    sig_grid = [s * math.sqrt(d) for s in sig_grid]
    n = len(ytr); ntr = max(1, int(0.8 * n))
    best = float("inf")
    for sig in sig_grid:
        Ktr = rbf_gram(Xtr[:ntr], Xtr[:ntr], sig, laplace)
        Kva = rbf_gram(Xtr[ntr:], Xtr[:ntr], sig, laplace)
        if len(ytr[ntr:]) == 0: continue
        e = krr_err(Ktr, Kva, ytr[:ntr], ytr[ntr:])
        if e < best:
            best, best_sig = e, sig
    Ktr = rbf_gram(Xtr, Xtr, best_sig, laplace)
    Kte = rbf_gram(Xte, Xtr, best_sig, laplace)
    return krr_err(Ktr, Kte, ytr, yte)

def main():
    d, k = 30, 4
    ns = [200, 500, 1000, 2000, 5000]
    runs = 3
    nte = 5000
    out = os.path.join(os.path.dirname(__file__), "..", "results", "e4_kernels_d30_k4.csv")
    rows = []
    print(f"parity d={d} k={k}; baseline: ||f||=1 (target +-1); trivial predictor err=1")
    for n in ns:
        for run in range(runs):
            rng = np.random.default_rng(1000 * d + 100 * k + n + run)
            Xtr = rng.choice([-1.0, 1.0], size=(n, d)); ytr = parity(Xtr, k)
            Xte = rng.choice([-1.0, 1.0], size=(nte, d)); yte = parity(Xte, k)
            e_ntk = krr_err(ntk_gram(Xtr, Xtr), ntk_gram(Xte, Xtr), ytr, yte)
            e_gau = best_rbf(Xtr, ytr, Xte, yte, laplace=False)
            e_lap = best_rbf(Xtr, ytr, Xte, yte, laplace=True)
            rows.append(dict(d=d, k=k, n=n, run=run, ntk=e_ntk, gaussian=e_gau, laplace=e_lap))
            print(f"  n={n:5d} run={run}: NTK={e_ntk:.4f}  Gaussian={e_gau:.4f}  Laplace={e_lap:.4f}", flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["d", "k", "n", "run", "ntk", "gaussian", "laplace"])
        w.writeheader(); w.writerows(rows)
    # medians
    import statistics as st
    for n in ns:
        for meth in ["ntk", "gaussian", "laplace"]:
            vals = [r[meth] for r in rows if r["n"] == n]
            print(f"  median n={n} {meth}: {st.median(vals):.4f}")
    print("saved", out)

if __name__ == "__main__":
    main()
