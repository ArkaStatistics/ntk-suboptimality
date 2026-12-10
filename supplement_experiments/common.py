"""Shared pieces for the supplementary experiments E6-E9: float64 GPU kernels, tuned KRR, MLPs."""
from __future__ import annotations
import math, time
import numpy as np
import torch, torch.nn as nn

DT = torch.float64
LAMBDAS = [1e-8, 1e-6, 1e-4, 1e-2]


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_t(a, dev, dt=DT):
    return torch.as_tensor(np.asarray(a), dtype=dt, device=dev)


def ntk_from_inner(U, D=4):
    """Bias-augmented depth-D ReLU NTK from the matrix of inner products of unit vectors
    (same recursion as src/ntk.py: Theta_1 = u, D-1 updates, then +1 for the bias)."""
    Sigma = torch.clamp(U, -1.0, 1.0)
    Theta = Sigma.clone()
    for _ in range(D - 1):
        S = torch.clamp(Sigma, -1.0, 1.0)
        ak1 = (torch.sqrt(torch.clamp(1 - S * S, min=0.0)) + (math.pi - torch.arccos(S)) * S) / math.pi
        ak0 = (math.pi - torch.arccos(S)) / math.pi
        Theta = Theta * ak0 + ak1
        Sigma = ak1
    return Theta + 1.0


def rbf_gram(Xa, Xb, sigma, laplace):
    aa = (Xa * Xa).sum(1, keepdim=True)
    bb = (Xb * Xb).sum(1, keepdim=True).T
    d2 = torch.clamp(aa + bb - 2 * Xa @ Xb.T, min=0.0)
    return torch.exp(-torch.sqrt(d2 + 1e-30) / sigma) if laplace else torch.exp(-d2 / (2 * sigma ** 2))


def _gram_block(name, Xa, Xb, sigma, D):
    if name == "ntk":
        return ntk_from_inner(Xa @ Xb.T, D)
    return rbf_gram(Xa, Xb, sigma, laplace=(name == "laplace"))


def gram(name, Xa, Xb, sigma=None, D=4, block=4096):
    """Rows of Xa, Xb are unit vectors. Built in row blocks so that only one (block x m) set of
    temporaries is alive at a time (the full NTK recursion on a 50k x 50k matrix needs ~130 GB otherwise)."""
    n, m = Xa.shape[0], Xb.shape[0]
    if n <= block:
        return _gram_block(name, Xa, Xb, sigma, D)
    K = torch.empty((n, m), dtype=Xa.dtype, device=Xa.device)
    for i in range(0, n, block):
        K[i:i + block] = _gram_block(name, Xa[i:i + block], Xb, sigma, D)
    return K


def krr_predict(Ktr, Kte, ytr, lam):
    n = Ktr.shape[0]
    A = Ktr.clone()
    A.diagonal().add_(n * lam)          # in place: avoids a second n x n temporary for the identity
    alpha = torch.linalg.solve(A, ytr)
    del A
    return Kte @ alpha


def mse(p, y):
    return float(((p - y) ** 2).mean().item())


def tune_and_eval(name, Xtr, ytr, Xte, yte, sig_grid, tune_cap=4000, lambdas=LAMBDAS):
    """Pick (sigma, lambda) on an 80/20 split of a capped subsample, refit on all n.
    Returns (test_mse, sigma, lambda)."""
    n = Xtr.shape[0]
    m = min(n, tune_cap)
    ntr = int(0.8 * m)
    sigs = sig_grid if name != "ntk" else [None]
    best = (float("inf"), sigs[0], lambdas[0])
    for sig in sigs:
        Ktt = gram(name, Xtr[:ntr], Xtr[:ntr], sig)
        Kvt = gram(name, Xtr[ntr:m], Xtr[:ntr], sig)
        for lam in lambdas:
            e = mse(krr_predict(Ktt, Kvt, ytr[:ntr], lam), ytr[ntr:m])
            if e < best[0]:
                best = (e, sig, lam)
    _, sig, lam = best
    Ktr = gram(name, Xtr, Xtr, sig)
    Kte = gram(name, Xte, Xtr, sig)
    return mse(krr_predict(Ktr, Kte, ytr, lam), yte), sig, lam


# unit-sphere inputs: squared distances lie in [0, 4]
SPHERE_SIGMAS = [0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5, 2.0]


class MLP(nn.Module):
    def __init__(self, d, w=512, depth=2):
        super().__init__()
        layers, din = [], d
        for _ in range(depth):
            layers += [nn.Linear(din, w), nn.ReLU()]
            din = w
        layers.append(nn.Linear(din, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, Xte, yte, dev, w=512, depth=2, lr=1e-3, epochs=200, bs=256, wd=1e-5, seed=0):
    """Minibatch Adam, fixed budget, final test MSE (no test-set selection). Returns (test_mse, train_mse)."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)
    Xe = torch.as_tensor(Xte, dtype=torch.float32, device=dev)
    ye = torch.as_tensor(yte, dtype=torch.float32, device=dev)
    n = len(yt)
    net = MLP(Xt.shape[1], w, depth).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = ((net(Xt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        return ((net(Xe) - ye) ** 2).mean().item(), ((net(Xt) - yt) ** 2).mean().item()


def train_twolayer_fullbatch(Xtr, ytr, Xte, yte, dev, w=512, lr=1e-2, epochs=3000, seed=0):
    """The paper's E3/E4 ERM protocol (two-layer ReLU, Adam, full batch for n <= 10^4)."""
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)
    Xe = torch.as_tensor(Xte, dtype=torch.float32, device=dev)
    ye = torch.as_tensor(yte, dtype=torch.float32, device=dev)
    n = len(yt); bs = n if n <= 10000 else 4096
    net = MLP(Xt.shape[1], w, 1).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    for ep in range(epochs):
        if bs >= n:
            loss = ((net(Xt) - yt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        else:
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                loss = ((net(Xt[idx]) - yt[idx]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return ((net(Xe) - ye) ** 2).mean().item(), ((net(Xt) - yt) ** 2).mean().item()


def label_spectrum(K, ys: dict, top=None):
    """Cumulative energy of each label vector in the eigenbasis of Gram matrix K (descending eigenvalues).
    Returns dict label -> (cum_energy array, rank50, rank90)."""
    evals, evecs = torch.linalg.eigh(K)
    order = torch.argsort(evals, descending=True)
    evecs = evecs[:, order]
    out = {}
    for name, y in ys.items():
        c = (evecs.T @ y) ** 2
        cum = torch.cumsum(c, 0) / c.sum()
        cum_np = cum.cpu().numpy()
        r50 = int(np.searchsorted(cum_np, 0.5)) + 1
        r90 = int(np.searchsorted(cum_np, 0.9)) + 1
        out[name] = (cum_np, r50, r90)
    return out


def run_real_pipeline(make_split, label_names, ns, seeds, dev, out_csv, spec_csv, mlp_kw, k_list=(None,), log=print):
    """Generic driver for the real-data experiments.
    make_split(k, n, seed) -> (Xtr, ys_tr: dict, Xte, ys_te: dict) with unit-norm rows (numpy)."""
    import pandas as pd
    rows, spec_rows = [], []
    for k in k_list:
        for n in ns:
            for seed in range(seeds):
                t0 = time.time()
                Xtr, ytr_d, Xte, yte_d = make_split(k, n, seed)
                Xtr_t, Xte_t = to_t(Xtr, dev), to_t(Xte, dev)
                for lab in label_names:
                    ytr_t, yte_t = to_t(ytr_d[lab], dev), to_t(yte_d[lab], dev)
                    rec = dict(k=k, n=n, seed=seed, label=lab, trivial=float(((yte_t - yte_t.mean()) ** 2).mean()))
                    for name in ["ntk", "gaussian", "laplace"]:
                        e, sig, lam = tune_and_eval(name, Xtr_t, ytr_t, Xte_t, yte_t, SPHERE_SIGMAS)
                        rec[name] = e; rec[name + "_sigma"] = sig; rec[name + "_lambda"] = lam
                    e_te, e_tr = train_mlp(Xtr, ytr_d[lab], Xte, yte_d[lab], dev, seed=seed, **mlp_kw)
                    rec["mlp"] = e_te; rec["mlp_train"] = e_tr
                    rows.append(rec)
                    log(f"k={k} n={n} seed={seed} {lab:10s} NTK={rec['ntk']:.4f} Gau={rec['gaussian']:.4f} "
                        f"Lap={rec['laplace']:.4f} MLP={e_te:.4f} (train {e_tr:.4f}) [{time.time()-t0:.0f}s]")
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
                # label spectrum in the NTK eigenbasis at the largest n, first seed
                if n == max(n_ for n_ in ns if n_ <= 20000) and seed == 0:   # eigh above 20k does not fit beside the Gram
                    K = gram("ntk", Xtr_t, Xtr_t)
                    ys = {lab: to_t(ytr_d[lab], dev) for lab in label_names}
                    rng = np.random.default_rng(0)
                    ys["random"] = to_t(rng.choice([-1.0, 1.0], size=n), dev)
                    spec = label_spectrum(K, ys)
                    for lab, (cum, r50, r90) in spec.items():
                        log(f"   spectrum k={k} {lab:10s}: rank50={r50} rank90={r90} (n={n})")
                        idx = np.unique(np.concatenate([np.arange(1, 101), np.geomspace(100, n, 200).astype(int)]))
                        for r in idx:
                            spec_rows.append(dict(k=k, n=n, label=lab, rank=int(r), cum_energy=float(cum[r - 1]),
                                                  rank50=r50, rank90=r90))
                    pd.DataFrame(spec_rows).to_csv(spec_csv, index=False)
                    del K
    return rows
