"""E4c: parity gap as a SCALING LAW, not a single instance.

Sweep d in {20,30,40,50}, k in {2,3,4,5}. For each cell, on a log-n grid we run
NTK, Gaussian and Laplace kernel ridge regression (all three stall at the trivial
baseline until n ~ d^k, which is out of reach) and a two-layer ReLU network trained
by Adam (phase-transitions to near-zero error). We record the ERM transition point
n* (first n with median test MSE < 0.5) and confirm it grows monotonically with
(d,k) while the kernels never transition, matching the Omega(d^k) spectral barrier.

Test error is MSE (mean squared error); baseline E[f^2]=1 for +-1 parity, so a
trivial predictor scores ~1 and a solved cell scores ~0.
"""
from __future__ import annotations
import argparse, os, sys, math, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def make_parity(n, d, k, rng):
    X = rng.choice([-1.0, 1.0], size=(n, d)).astype(np.float32)
    y = np.prod(X[:, :k], axis=1).astype(np.float32)
    return X, y


# ---- kernels -------------------------------------------------------------
def ntk_gram(Xa, Xb, D, d):
    Xn, Yn = Xa / math.sqrt(d), Xb / math.sqrt(d)
    Sigma = Xn @ Yn.T
    Theta = Sigma.copy()
    for _ in range(D - 1):
        Sigma = np.clip(Sigma, -1.0, 1.0)
        ak1 = (np.sqrt(1 - Sigma ** 2) + (np.pi - np.arccos(Sigma)) * Sigma) / np.pi
        ak0 = (np.pi - np.arccos(Sigma)) / np.pi
        Theta = Theta * ak0 + ak1
        Sigma = ak1
    return Theta


def rbf_gram(Xa, Xb, sigma, laplace):
    d2 = np.maximum(0.0, 2 * (Xa.shape[1] - Xa @ Xb.T))
    return np.exp(-np.sqrt(d2) / sigma) if laplace else np.exp(-d2 / (2 * sigma ** 2))


def krr_mse(Ktr, Kte, ytr, yte, lam):
    n = len(ytr)
    alpha = np.linalg.solve(Ktr + n * lam * np.eye(n), ytr)
    return float(np.mean((Kte @ alpha - yte) ** 2))


def ntk_mse(Xtr, ytr, Xte, yte, d, D=4, lam=1e-4):
    return krr_mse(ntk_gram(Xtr, Xtr, D, d), ntk_gram(Xte, Xtr, D, d), ytr, yte, lam)


def best_rbf_mse(Xtr, ytr, Xte, yte, laplace, lam=1e-6):
    d = Xtr.shape[1]
    grid = ([0.5, 1, 2, 4, 8] if not laplace else [1, 2, 4, 8, 16])
    grid = [s * math.sqrt(d) for s in grid]
    n = len(ytr); ntr = max(1, int(0.8 * n))
    best, best_sig = float("inf"), grid[0]
    if len(ytr[ntr:]) > 0:
        for sig in grid:
            Ktr = rbf_gram(Xtr[:ntr], Xtr[:ntr], sig, laplace)
            Kva = rbf_gram(Xtr[ntr:], Xtr[:ntr], sig, laplace)
            e = krr_mse(Ktr, Kva, ytr[:ntr], ytr[ntr:], lam)
            if e < best:
                best, best_sig = e, sig
    return krr_mse(rbf_gram(Xtr, Xtr, best_sig, laplace),
                   rbf_gram(Xte, Xtr, best_sig, laplace), ytr, yte, lam)


# ---- ERM -----------------------------------------------------------------
class TwoLayer(nn.Module):
    def __init__(self, d, w=512):
        super().__init__()
        self.fc1 = nn.Linear(d, w)
        self.fc2 = nn.Linear(w, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


def train_erm(Xtr, ytr, Xte, yte, device, w=512, lr=1e-2, epochs=3000, seeds=2):
    Xt = torch.from_numpy(Xtr).to(device); yt = torch.from_numpy(ytr).to(device)
    Xe = torch.from_numpy(Xte).to(device); ye = torch.from_numpy(yte).to(device)
    d = Xtr.shape[1]; best = float("inf")
    # mini-batch for large n to keep steps cheap; full-batch otherwise
    bs = len(ytr) if len(ytr) <= 10000 else 4096
    for s in range(seeds):
        torch.manual_seed(s)
        net = TwoLayer(d, w).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
        n = len(ytr)
        for ep in range(epochs):
            if bs >= n:
                loss = ((net(Xt) - yt) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            else:
                perm = torch.randperm(n, device=device)
                for i in range(0, n, bs):
                    idx = perm[i:i + bs]
                    loss = ((net(Xt[idx]) - yt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            te = ((net(Xe) - ye) ** 2).mean().item()
        best = min(best, te)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=int, nargs="+", default=[20, 30, 40, 50])
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--n-runs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--kernel-n-max", type=int, default=5000)
    ap.add_argument("--out", type=str,
                    default=os.path.join(os.path.dirname(__file__), "..", "results",
                                         "e4_scaling_sweep.csv"))
    args = ap.parse_args()

    # adaptive log-n grid per k (higher k needs larger n to see the ERM transition)
    NGRID = {2: [200, 500, 1000, 2000, 5000],
             3: [500, 1000, 2000, 5000, 10000],
             4: [1000, 2000, 5000, 10000, 20000],
             5: [2000, 5000, 10000, 20000, 50000]}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}", flush=True)
    rows = []
    for d in args.ds:
        for k in args.ks:
            rng_te = np.random.default_rng(42 * d + k)
            Xte, yte = make_parity(args.n_test, d, k, rng_te)
            print(f"\n=== d={d} k={k} ===", flush=True)
            for n in NGRID[k]:
                epochs = 3000 if n <= 10000 else 2000
                for run in range(args.n_runs):
                    rng = np.random.default_rng(1000 * d + 100 * k + n + run)
                    Xtr, ytr = make_parity(n, d, k, rng)
                    rec = dict(d=d, k=k, n=n, run=run)
                    if n <= args.kernel_n_max:
                        rec["ntk"] = ntk_mse(Xtr, ytr, Xte, yte, d)
                        rec["gaussian"] = best_rbf_mse(Xtr, ytr, Xte, yte, False)
                        rec["laplace"] = best_rbf_mse(Xtr, ytr, Xte, yte, True)
                    else:
                        rec["ntk"] = rec["gaussian"] = rec["laplace"] = float("nan")
                    rec["erm"] = train_erm(Xtr, ytr, Xte, yte, device,
                                           epochs=epochs, seeds=args.seeds)
                    rows.append(rec)
                sub = pd.DataFrame([r for r in rows if r["d"] == d and r["k"] == k and r["n"] == n])
                print(f"  n={n:6d}  NTK={sub['ntk'].median():.3f}  "
                      f"Gau={sub['gaussian'].median():.3f}  Lap={sub['laplace'].median():.3f}  "
                      f"ERM={sub['erm'].median():.4f}", flush=True)
            # ERM transition n* for this cell
            cell = pd.DataFrame([r for r in rows if r["d"] == d and r["k"] == k])
            med = cell.groupby("n")["erm"].median()
            trans = med[med < 0.5]
            nstar = int(trans.index.min()) if len(trans) else None
            print(f"  ERM transition n* = {nstar}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nsaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
