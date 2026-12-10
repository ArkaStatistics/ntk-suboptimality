"""NTK-KRR on the embedded sawtooth g_L under equispaced, jittered, and i.i.d. uniform designs.
Records test MSE and the recovered energy at k* = 2^L relative to the truth, for every (L, n, design, lambda)."""
import argparse, os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from supplement_experiments.common import ntk_from_inner, krr_predict, device, DT


def sawtooth_circle(theta, L):
    z = theta / np.pi
    z = np.where(z > 1.0, 2.0 - z, z)            # even reflection to [0,1]
    for _ in range(L):
        z = 2 * np.maximum(z, 0) - 4 * np.maximum(z - 0.5, 0)
    return z


def ntk_angles(t1, t2, D=4):
    return ntk_from_inner(torch.cos(t1[:, None] - t2[None, :]), D)


def design(kind, n, rng):
    eq = 2 * np.pi * np.arange(n) / n
    if kind == "equi":
        return eq
    if kind == "jitter":
        return np.sort((eq + rng.uniform(-0.3, 0.3, n) * 2 * np.pi / n) % (2 * np.pi))
    return np.sort(rng.uniform(0, 2 * np.pi, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", type=int, nargs="+", default=list(range(2, 11)))
    ap.add_argument("--ns", type=int, nargs="+", default=[50, 100, 200, 500, 1000, 2000, 5000])
    ap.add_argument("--designs", nargs="+", default=["equi", "jitter", "iid"])
    ap.add_argument("--lambdas", type=float, nargs="+", default=[1e-10, 1e-6, 1e-3])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--M", type=int, default=16384, help="equispaced test grid (>= 2 k*)")
    ap.add_argument("--D", type=int, default=4)
    ap.add_argument("--out", default="results/supplement/sawtooth_design.csv")
    args = ap.parse_args()
    dev = device(); print("device", dev, flush=True)
    grid = 2 * np.pi * np.arange(args.M) / args.M
    grid_t = torch.as_tensor(grid, dtype=DT, device=dev)
    rows = []
    for L in args.Ls:
        kstar = 2 ** L
        ytest = sawtooth_circle(grid, L)
        c_true = np.abs(np.fft.rfft(ytest) / args.M)[kstar]       # should be 2/pi^2
        var = float(np.var(ytest)); print(f"L={L} k*={kstar} |c(k*)|={c_true:.4f} (2/pi^2={2/np.pi**2:.4f}) var={var:.4f}", flush=True)
        yte_t = torch.as_tensor(ytest, dtype=DT, device=dev)
        for n in args.ns:
            Kte_cache = None
            for kind in args.designs:
                for seed in range(1 if kind == "equi" else args.seeds):
                    rng = np.random.default_rng(10000 * L + 10 * n + seed)
                    th = design(kind, n, rng)
                    th_t = torch.as_tensor(th, dtype=DT, device=dev)
                    y_t = torch.as_tensor(sawtooth_circle(th, L), dtype=DT, device=dev)
                    gaps = np.diff(np.append(th, th[0] + 2 * np.pi)); S_n = float((1 / gaps).sum())
                    Ktr = ntk_angles(th_t, th_t, args.D); Kte = ntk_angles(grid_t, th_t, args.D)
                    for lam in args.lambdas:
                        pred = krr_predict(Ktr, Kte, y_t, lam)
                        pred_np = pred.cpu().numpy()
                        c_hat = np.abs(np.fft.rfft(pred_np) / args.M)[kstar]
                        rows.append(dict(L=L, kstar=kstar, n=n, design=kind, seed=seed, lam=lam,
                                         mse=float(np.mean((pred_np - ytest) ** 2)), var=var,
                                         coef_ratio=float((c_hat / c_true) ** 2), S_n=S_n,
                                         S_n_over_n2logn=S_n / (n * n * math.log(n))))
                    r = rows[-1]
                    print(f"  n={n:5d} {kind:6s} s={seed} lam={r['lam']:.0e} mse={r['mse']:.3e} "
                          f"coef_ratio={r['coef_ratio']:.2e} S_n/(n^2 log n)={r['S_n_over_n2logn']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
