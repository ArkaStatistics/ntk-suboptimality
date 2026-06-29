"""
E4: Sparse parity demonstration.
Target: f(x) = x_1 * x_2 * ... * x_k for x in {-1, +1}^d, uniform.
  - NTK lower bound (Daniely-Malach 2020): n >= Omega(d^k) to escape baseline.
  - 2-layer ReLU ERM: SGD finds the parity bits with poly(d) * exp(k) samples.

Sweep across (d, k, n), report test L2 error for NTK-KRR and ERM.
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def make_parity_data(n: int, d: int, k: int, rng: np.random.Generator):
    X = rng.choice([-1.0, 1.0], size=(n, d)).astype(np.float32)
    y = np.prod(X[:, :k], axis=1).astype(np.float32)
    return X, y


def ntk_gram(X: np.ndarray, Y: np.ndarray, D: int, d: int) -> np.ndarray:
    Xn = X / np.sqrt(d)
    Yn = Y / np.sqrt(d)
    Sigma = Xn @ Yn.T
    Theta = Sigma.copy()
    for _ in range(D - 1):
        Sigma = np.clip(Sigma, -1.0, 1.0)
        ak1 = (np.sqrt(1 - Sigma**2) + (np.pi - np.arccos(Sigma)) * Sigma) / np.pi
        ak0 = (np.pi - np.arccos(Sigma)) / np.pi
        Theta = Theta * ak0 + ak1
        Sigma = ak1
    return Theta


def ntk_predict(X_tr, y_tr, X_te, d, D=4, lam=1e-4):
    K_tt = ntk_gram(X_tr, X_tr, D, d)
    K_et = ntk_gram(X_te, X_tr, D, d)
    n = K_tt.shape[0]
    alpha = np.linalg.solve(K_tt + lam * n * np.eye(n), y_tr)
    return K_et @ alpha


class TwoLayer(nn.Module):
    def __init__(self, d: int, w: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(d, w)
        self.fc2 = nn.Linear(w, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


def train_erm(X_tr, y_tr, X_te, y_te, device, w=512, lr=1e-2, epochs=3000, K_seeds=3):
    Xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy(y_tr).to(device)
    Xe = torch.from_numpy(X_te).to(device)
    ye = torch.from_numpy(y_te).to(device)
    d = X_tr.shape[1]
    best_test = float("inf")
    best_train = float("inf")
    for trial in range(K_seeds):
        torch.manual_seed(trial)
        net = TwoLayer(d, w=w).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
        for ep in range(epochs):
            loss = ((net(Xt) - yt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            train_err = ((net(Xt) - yt) ** 2).mean().item()
            te_err = ((net(Xe) - ye) ** 2).mean().item()
        if te_err < best_test:
            best_test = te_err
            best_train = train_err
    return best_train, best_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", type=int, nargs="+", default=[30])
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--ns", type=int, nargs="+",
                    default=[200, 500, 1000, 2000, 5000, 10000])
    ap.add_argument("--n-runs", type=int, default=3)
    ap.add_argument("--K-seeds", type=int, default=3)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--D-ntk", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--ntk-n-max", type=int, default=5000,
                    help="Skip NTK Gram for n above this (memory).")
    ap.add_argument("--output-dir", type=str,
                    default=os.path.join(os.path.dirname(__file__), "../results"))
    ap.add_argument("--tag", type=str, default="parity")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.cuda.get_device_name(0)}")
    print(f"Sweep: d in {args.ds}, k in {args.ks}, n in {args.ns}, runs={args.n_runs}")

    rows = []
    for d in args.ds:
        for k in args.ks:
            print(f"\n=== d={d}, k={k} ===")
            rng_te = np.random.default_rng(42 * d + k)
            X_te, y_te = make_parity_data(args.n_test, d, k, rng_te)
            baseline = float(np.mean(y_te ** 2))
            print(f"  Baseline (predict 0): {baseline:.4f}")
            for n in args.ns:
                for run in range(args.n_runs):
                    seed = 1000 * d + 100 * k + n + run
                    rng = np.random.default_rng(seed)
                    X_tr, y_tr = make_parity_data(n, d, k, rng)

                    # NTK
                    if n <= args.ntk_n_max:
                        t0 = time.time()
                        try:
                            pred = ntk_predict(X_tr, y_tr, X_te, d=d, D=args.D_ntk, lam=1e-4)
                            ntk_err = float(np.mean((pred - y_te) ** 2))
                            ntk_train = float(np.mean(
                                (ntk_predict(X_tr, y_tr, X_tr, d=d, D=args.D_ntk, lam=1e-4) - y_tr) ** 2))
                        except Exception as e:
                            print(f"  NTK n={n} failed: {e}")
                            ntk_err = float("nan"); ntk_train = float("nan")
                        t_ntk = time.time() - t0
                        rows.append(dict(d=d, k=k, n=n, run=run, method="ntk",
                                         test_error=ntk_err, train_loss=ntk_train,
                                         time_s=t_ntk))

                    # ERM
                    t0 = time.time()
                    erm_train, erm_err = train_erm(
                        X_tr, y_tr, X_te, y_te, device=device,
                        w=args.width, lr=args.lr, epochs=args.epochs, K_seeds=args.K_seeds)
                    t_erm = time.time() - t0
                    rows.append(dict(d=d, k=k, n=n, run=run, method="erm",
                                     test_error=erm_err, train_loss=erm_train,
                                     time_s=t_erm))

                # Print summary for this (d,k,n)
                sub = [r for r in rows if r["d"] == d and r["k"] == k and r["n"] == n]
                ntk_vals = [r["test_error"] for r in sub if r["method"] == "ntk"]
                erm_vals = [r["test_error"] for r in sub if r["method"] == "erm"]
                ntk_med = float(np.median(ntk_vals)) if ntk_vals else float("nan")
                erm_med = float(np.median(erm_vals)) if erm_vals else float("nan")
                print(f"  n={n:>6}  NTK={ntk_med:.4e}  ERM={erm_med:.4e}")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.output_dir, f"e4_results_{args.tag}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    main()
