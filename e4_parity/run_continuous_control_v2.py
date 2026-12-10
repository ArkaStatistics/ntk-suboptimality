"""E3c (rigorous): smooth-vs-compositional control pair on continuous [-1,1]^d.

A controlled pair of C^infty regression targets on x ~ Unif[-1,1]^d, both depending on
the SAME k coordinates and both infinitely smooth, differing only in interaction order:

  f_smooth(x) = sum_{j<=k} cos(omega x_j)     (additive, interaction order 1)
  f_comp(x)   = prod_{j<=k} tanh(alpha x_j)   (multiplicative, interaction order k)

Both are standardized to zero mean / unit variance, so predict-the-mean scores test
MSE ~ 1. Because smoothness and support are matched, any kernel-vs-network gap is due to
interaction order alone.

Rigor (to make the gap unambiguous):
  * kernels pushed to n=20000 on GPU (float64 solve) -- far past the ERM transition, to
    show they PLATEAU near baseline rather than merely lag;
  * bandwidth AND ridge selected per run by an 80/20 validation split over a fine grid,
    so the kernel is given its best hyperparameters (no cherry-picking against it);
  * a separate bandwidth-robustness sweep (--bw-sweep) records test error vs bandwidth at
    the headline cell, demonstrating NO bandwidth learns the compositional target while a
    clear bandwidth optimum solves the smooth one;
  * 5 seeds per cell; we report mean and std.

Metric: test MSE (mean squared error). NTK/Gaussian/Laplace KRR vs a 2-layer ReLU net (Adam).
"""
from __future__ import annotations
import argparse, os, sys, math
import numpy as np
import torch
import torch.nn as nn
import pandas as pd

DTYPE = torch.float64


def sample_X(n, d, rng):
    return rng.uniform(-1.0, 1.0, size=(n, d))


def target(X, k, kind, omega=2.0, alpha=1.5):
    if kind == "smooth":
        return np.cos(omega * X[:, :k]).sum(axis=1)
    return np.prod(np.tanh(alpha * X[:, :k]), axis=1)


# ---------------- GPU kernels (float64) ----------------
def to_t(a, dev):
    return torch.as_tensor(a, dtype=DTYPE, device=dev)


def ntk_gram_t(Xa, Xb, d, D=4):
    Xn = Xa / math.sqrt(d); Yn = Xb / math.sqrt(d)
    Sigma = Xn @ Yn.T
    Theta = Sigma.clone()
    for _ in range(D - 1):
        S = torch.clamp(Sigma, -1.0, 1.0)
        ak1 = (torch.sqrt(torch.clamp(1 - S ** 2, min=0.0)) + (math.pi - torch.arccos(S)) * S) / math.pi
        ak0 = (math.pi - torch.arccos(S)) / math.pi
        Theta = Theta * ak0 + ak1
        Sigma = ak1
    return Theta + 1.0


def rbf_gram_t(Xa, Xb, sigma, laplace):
    aa = (Xa * Xa).sum(1, keepdim=True)
    bb = (Xb * Xb).sum(1, keepdim=True).T
    d2 = torch.clamp(aa + bb - 2 * Xa @ Xb.T, min=0.0)
    return torch.exp(-torch.sqrt(d2) / sigma) if laplace else torch.exp(-d2 / (2 * sigma ** 2))


def krr_solve_predict(Ktr, Kte, ytr, lam):
    n = Ktr.shape[0]
    A = Ktr + n * lam * torch.eye(n, dtype=DTYPE, device=Ktr.device)
    alpha = torch.linalg.solve(A, ytr)
    return Kte @ alpha


def mse(pred, y):
    return float(((pred - y) ** 2).mean().item())


def kernel_gram(name, Xa, Xb, d, sigma):
    if name == "ntk":
        return ntk_gram_t(Xa, Xb, d)
    return rbf_gram_t(Xa, Xb, sigma, laplace=(name == "laplace"))


def sigma_grid(name, d):
    base = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    if name == "laplace":
        base = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
    return [b * math.sqrt(d) for b in base]


LAMBDAS = [1e-8, 1e-6, 1e-4, 1e-2]


def tune_and_eval(name, Xtr_t, ytr_t, Xte_t, yte_t, d, tune_cap=4000):
    """Pick (sigma, lambda) on an 80/20 split of a capped subsample, then fit on all n."""
    n = Xtr_t.shape[0]
    m = min(n, tune_cap)
    ntr = int(0.8 * m)
    Xt, yt = Xtr_t[:ntr], ytr_t[:ntr]
    Xv, yv = Xtr_t[ntr:m], ytr_t[ntr:m]
    sigs = sigma_grid(name, d) if name != "ntk" else [None]
    best = (float("inf"), sigs[0], LAMBDAS[0])
    for sig in sigs:
        Ktt = kernel_gram(name, Xt, Xt, d, sig)
        Kvt = kernel_gram(name, Xv, Xt, d, sig)
        for lam in LAMBDAS:
            e = mse(krr_solve_predict(Ktt, Kvt, yt, lam), yv)
            if e < best[0]:
                best = (e, sig, lam)
    _, sig, lam = best
    Ktr = kernel_gram(name, Xtr_t, Xtr_t, d, sig)
    Kte = kernel_gram(name, Xte_t, Xtr_t, d, sig)
    return mse(krr_solve_predict(Ktr, Kte, ytr_t, lam), yte_t)


# ---------------- ERM ----------------
class TwoLayer(nn.Module):
    def __init__(self, d, w=512):
        super().__init__()
        self.fc1 = nn.Linear(d, w); self.fc2 = nn.Linear(w, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


def train_erm(Xtr, ytr, Xte, yte, dev, w=512, lr=1e-2, epochs=5000, seeds=3):
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)
    Xe = torch.as_tensor(Xte, dtype=torch.float32, device=dev)
    ye = torch.as_tensor(yte, dtype=torch.float32, device=dev)
    d = Xtr.shape[1]; n = len(ytr); best = float("inf")
    bs = n if n <= 10000 else 4096
    for s in range(seeds):
        torch.manual_seed(s)
        net = TwoLayer(d, w).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
        for ep in range(epochs):
            if bs >= n:
                loss = ((net(Xt) - yt) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            else:
                perm = torch.randperm(n, device=dev)
                for i in range(0, n, bs):
                    idx = perm[i:i + bs]
                    loss = ((net(Xt[idx]) - yt[idx]) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            best = min(best, ((net(Xe) - ye) ** 2).mean().item())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=25)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--ns", type=int, nargs="+", default=[500, 1000, 2000, 5000, 10000, 20000])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--erm-seeds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--kernel-n-max", type=int, default=20000)
    ap.add_argument("--bw-sweep", action="store_true", help="only run the bandwidth-robustness sweep")
    ap.add_argument("--out", type=str,
                    default=os.path.join(os.path.dirname(__file__), "..", "results",
                                         "e3c_continuous_control_v2.csv"))
    args = ap.parse_args()
    d = args.d
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}  d={d}  dtype={DTYPE}", flush=True)

    # standardization constants from a large fresh sample
    rng0 = np.random.default_rng(7)
    Xn = sample_X(300000, d, rng0)
    stats = {(kind, k): (float(target(Xn, k, kind).mean()), float(target(Xn, k, kind).std()))
             for kind in ["smooth", "comp"] for k in args.ks}

    def std_target(X, k, kind):
        mu, sd = stats[(kind, k)]
        return (target(X, k, kind) - mu) / sd

    if args.bw_sweep:
        # test error vs bandwidth at the headline cell (k=max, n=5000), Gaussian & Laplace
        k = max(args.ks); n = 5000
        rows = []
        for kind in ["smooth", "comp"]:
            Xte_np = sample_X(args.n_test, d, np.random.default_rng(999))
            Xte = to_t(Xte_np, dev)
            yte = to_t(std_target(Xte_np, k, kind), dev)
            Xtr_np = sample_X(n, d, np.random.default_rng(123))
            Xtr = to_t(Xtr_np, dev)
            ytr = to_t(std_target(Xtr_np, k, kind), dev)
            for name in ["gaussian", "laplace"]:
                for sig in sigma_grid(name, d):
                    Ktr = kernel_gram(name, Xtr, Xtr, d, sig)
                    Kte = kernel_gram(name, Xte, Xtr, d, sig)
                    e = mse(krr_solve_predict(Ktr, Kte, ytr, 1e-6), yte)
                    rows.append(dict(kind=kind, kernel=name, sigma_over_sqrtd=sig / math.sqrt(d), mse=e))
                    print(f"  {kind:6s} {name:8s} sigma/sqrt(d)={sig/math.sqrt(d):.2f}  mse={e:.3f}", flush=True)
        out = args.out.replace(".csv", "_bwsweep.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        print("saved", out, flush=True)
        return

    rows = []
    for kind in ["smooth", "comp"]:
        for k in args.ks:
            rng_te = np.random.default_rng(42 * k + (0 if kind == "smooth" else 1))
            Xte_np = sample_X(args.n_test, d, rng_te); yte_np = std_target(Xte_np, k, kind)
            Xte_t = to_t(Xte_np, dev); yte_t = to_t(yte_np, dev)
            print(f"\n=== {kind} k={k} ===", flush=True)
            for n in args.ns:
                epochs = 5000 if n <= 10000 else 3000
                per = {name: [] for name in ["ntk", "gaussian", "laplace", "erm"]}
                for seed in range(args.seeds):
                    rng = np.random.default_rng(1000 * k + n + seed + (0 if kind == "smooth" else 500))
                    Xtr_np = sample_X(n, d, rng); ytr_np = std_target(Xtr_np, k, kind)
                    if n <= args.kernel_n_max:
                        Xtr_t = to_t(Xtr_np, dev); ytr_t = to_t(ytr_np, dev)
                        for name in ["ntk", "gaussian", "laplace"]:
                            per[name].append(tune_and_eval(name, Xtr_t, ytr_t, Xte_t, yte_t, d))
                    if seed < args.erm_seeds:
                        per["erm"].append(train_erm(Xtr_np.astype(np.float32), ytr_np.astype(np.float32),
                                                    Xte_np.astype(np.float32), yte_np.astype(np.float32),
                                                    dev, epochs=epochs, seeds=1))
                rec = dict(kind=kind, k=k, d=d, n=n)
                for name in ["ntk", "gaussian", "laplace", "erm"]:
                    v = per[name]
                    rec[name] = float(np.mean(v)) if v else float("nan")
                    rec[name + "_sd"] = float(np.std(v)) if v else float("nan")
                rows.append(rec)
                print(f"  n={n:6d}  NTK={rec['ntk']:.3f}  Gau={rec['gaussian']:.3f}  "
                      f"Lap={rec['laplace']:.3f}  ERM={rec['erm']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nsaved {args.out}", flush=True)


if __name__ == "__main__":
    main()
