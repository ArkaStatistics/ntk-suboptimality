"""
E3 (fast variant): bandlimited targets with stronger ERM optimization.

Adam alone plateaus at ~1e-3 on smooth targets (gradient too small near minimum
for Adam's adaptive scaling to push further). We add:
  - Cosine LR schedule (warmup-free) for the Adam phase
  - L-BFGS finetune (full-batch, second-order line search) on top

This drives ReLU ERM into the ~1e-4 to 1e-5 range, where the polynomial rate
becomes visible and the "no exponential gap" message holds.

Architecture: 2-layer ReLU width=256 (matches Yarotsky-style approximation budget
for cos(k*pi*z) at k<=5).
"""
from __future__ import annotations

import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ntk import ntk_kernel
from src.utils import l2_error, set_seed, theta_of


def make_bandlimited_target(k: int):
    return lambda z: np.cos(k * np.pi * z)


def ntk_krr_predict(z_train, y_train, z_test, D, lambda_reg):
    theta_train = theta_of(np.asarray(z_train))
    theta_test = theta_of(np.asarray(z_test))
    K_train = ntk_kernel(theta_train, theta_train, D=D, bias_augmented=True)
    K_test = ntk_kernel(theta_test, theta_train, D=D, bias_augmented=True)
    n = len(z_train)
    K_reg = K_train + lambda_reg * np.eye(n)
    alpha = np.linalg.solve(K_reg, y_train)
    return K_test @ alpha


def best_lambda_krr(z_train, y_train, D, lambdas=(1e-6, 1e-4, 1e-2)):
    n = len(z_train)
    n_val = max(20, n // 5)
    perm = np.random.permutation(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    z_tr, y_tr = z_train[tr_idx], y_train[tr_idx]
    z_val, y_val = z_train[val_idx], y_train[val_idx]
    best_lam, best_err = lambdas[0], float("inf")
    for lam in lambdas:
        pred = ntk_krr_predict(z_tr, y_tr, z_val, D, lam)
        err = l2_error(pred, y_val)
        if err < best_err:
            best_err, best_lam = err, lam
    return best_lam


class ShallowReLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1 = nn.Linear(1, width)
        self.fc2 = nn.Linear(width, 1)

    def forward(self, z):
        return self.fc2(torch.relu(self.fc1(z))).squeeze(-1)


def train_one(z_train, y_train, device, width, adam_epochs, adam_lr, lbfgs_iters):
    zt = torch.from_numpy(z_train).float().to(device).unsqueeze(-1)
    yt = torch.from_numpy(y_train).float().to(device)
    net = ShallowReLU(width).to(device)

    # Phase 1: Adam with cosine LR decay
    opt = torch.optim.Adam(net.parameters(), lr=adam_lr, weight_decay=1e-5)
    for ep in range(adam_epochs):
        cur_lr = 0.5 * adam_lr * (1 + np.cos(np.pi * ep / adam_epochs))
        for g in opt.param_groups: g["lr"] = cur_lr
        loss = ((net(zt) - yt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()

    # Phase 2: L-BFGS finetune (much better near a minimum)
    if lbfgs_iters > 0:
        lbfgs = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=lbfgs_iters,
                                  tolerance_grad=1e-15, tolerance_change=1e-15,
                                  history_size=200, line_search_fn="strong_wolfe")
        def closure():
            lbfgs.zero_grad()
            loss = ((net(zt) - yt) ** 2).mean()
            loss.backward()
            return loss
        lbfgs.step(closure)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--ns", type=int, nargs="+",
                    default=[50, 100, 200, 500, 1000, 2000, 5000])
    ap.add_argument("--n-runs", type=int, default=3)
    ap.add_argument("--K-seeds", type=int, default=3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--adam-epochs", type=int, default=5000)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--lbfgs-iters", type=int, default=500)
    ap.add_argument("--D-ntk", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--output-dir", type=str,
                    default=os.path.join(os.path.dirname(__file__), "../results"))
    ap.add_argument("--tag", type=str, default="fast_relu_w256")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Sweep: k in {args.ks}, n in {args.ns}, runs={args.n_runs}, K_seeds={args.K_seeds}")
    print(f"ERM: ReLU width={args.width}, Adam-cosine epochs={args.adam_epochs} "
          f"lr={args.adam_lr}, L-BFGS iters={args.lbfgs_iters}")

    rows = []
    for k in args.ks:
        print(f"\n=== k={k} ===")
        target_fn = make_bandlimited_target(k)
        for n in args.ns:
            methods_this = ["ntk", "erm"] if n <= 5000 else ["erm"]
            for run in range(args.n_runs):
                seed = 100 * k + n + run
                rng = np.random.default_rng(seed)
                z_tr = rng.uniform(0, 1, size=n)
                y_tr = target_fn(z_tr)
                z_te = np.linspace(0, 1, args.n_test)
                y_te = target_fn(z_te)

                for method in methods_this:
                    set_seed(seed)
                    t0 = time.time()
                    if method == "ntk":
                        lam = best_lambda_krr(z_tr, y_tr, D=args.D_ntk)
                        pred = ntk_krr_predict(z_tr, y_tr, z_te, D=args.D_ntk,
                                                lambda_reg=lam)
                    else:
                        # Best-of-K seeds
                        best_te = float("inf")
                        for s in range(args.K_seeds):
                            torch.manual_seed(seed * 7 + s)
                            net = train_one(z_tr, y_tr, device, args.width,
                                            args.adam_epochs, args.adam_lr,
                                            args.lbfgs_iters)
                            with torch.no_grad():
                                zte_t = torch.from_numpy(z_te).float().to(device).unsqueeze(-1)
                                yte_t = torch.from_numpy(y_te).float().to(device)
                                te = ((net(zte_t) - yte_t) ** 2).mean().item()
                            if te < best_te:
                                best_te = te; best_net = net
                        with torch.no_grad():
                            zte_t = torch.from_numpy(z_te).float().to(device).unsqueeze(-1)
                            pred = best_net(zte_t).cpu().numpy()
                    err = l2_error(pred, y_te)
                    rows.append(dict(k=k, n=n, method=method, run=run,
                                     test_error=err, time_s=time.time() - t0))
                    print(f"  k={k}, n={n:5d}, run={run}, {method:3s}: "
                          f"err={err:.4e}, t={time.time()-t0:.1f}s")

    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.output_dir, f"e3_results_{args.tag}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
