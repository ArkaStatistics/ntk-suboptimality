"""Continuous control with the SAME univariate factor: additive sum_j tanh(a x_j) vs multiplicative prod_j tanh(a x_j),
plus the paper's additive cosine for reference. Protocol identical to run_continuous_control_v2.py."""
import argparse, os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from supplement_experiments.common import tune_and_eval, train_twolayer_fullbatch, to_t, device

ALPHA, OMEGA = 1.5, 2.0


def target(X, k, kind):
    if kind == "add_cos":
        return np.cos(OMEGA * X[:, :k]).sum(1)
    if kind == "add_tanh":
        return np.tanh(ALPHA * X[:, :k]).sum(1)
    return np.prod(np.tanh(ALPHA * X[:, :k]), axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=25); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--kinds", nargs="+", default=["add_tanh", "comp", "add_cos"])
    ap.add_argument("--ns", type=int, nargs="+", default=[500, 1000, 2000, 5000, 10000, 20000])
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--erm-seeds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--out", default="results/supplement/matched_control.csv")
    ap.add_argument("--lambdas", type=float, nargs="+", default=None, help="ridge grid (default: common.LAMBDAS)")
    ap.add_argument("--tune-cap", type=int, default=4000)
    args = ap.parse_args(); d, k = args.d, args.k; dev = device(); print("device", dev, flush=True)
    rng0 = np.random.default_rng(7); Xn = rng0.uniform(-1, 1, size=(300000, d))
    stats = {kind: (float(target(Xn, k, kind).mean()), float(target(Xn, k, kind).std())) for kind in args.kinds}
    std_t = lambda X, kind: (target(X, k, kind) - stats[kind][0]) / stats[kind][1]
    # kernels on the cube: the paper's v2 script normalizes by sqrt(d) for the NTK and uses sigma ~ sqrt(d) for RBFs.
    # We feed unit-norm rows x/sqrt(d) (so ||x||<=1; NTK recursion clamps) and sigma grids scaled accordingly.
    sig_grid = [b for b in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]]
    rows = []
    for kind in args.kinds:
        Xte = np.random.default_rng(42).uniform(-1, 1, size=(args.n_test, d)); yte = std_t(Xte, kind)
        Xte_t, yte_t = to_t(Xte / math.sqrt(d), dev), to_t(yte, dev)
        for n in args.ns:
            per = {m: [] for m in ["ntk", "gaussian", "laplace", "erm"]}
            for seed in range(args.seeds):
                rng = np.random.default_rng(1000 * k + n + seed + hash(kind) % 1000)
                Xtr = rng.uniform(-1, 1, size=(n, d)); ytr = std_t(Xtr, kind)
                Xtr_t, ytr_t = to_t(Xtr / math.sqrt(d), dev), to_t(ytr, dev)
                for name in ["ntk", "gaussian", "laplace"]:
                    per[name].append(tune_and_eval(name, Xtr_t, ytr_t, Xte_t, yte_t, sig_grid, tune_cap=args.tune_cap, **({"lambdas": args.lambdas} if args.lambdas else {}))[0])
                if seed < args.erm_seeds:
                    per["erm"].append(train_twolayer_fullbatch(Xtr, ytr, Xte, yte, dev, epochs=(5000 if n <= 10000 else 3000), seed=seed)[0])
            rec = dict(kind=kind, k=k, d=d, n=n)
            for m, v in per.items():
                rec[m] = float(np.mean(v)) if v else float("nan"); rec[m + "_sd"] = float(np.std(v)) if v else float("nan"); rec[m + "_all"] = ";".join(f"{x:.5g}" for x in v)
            rows.append(rec); pd.DataFrame(rows).to_csv(args.out, index=False)
            print(f"{kind:8s} n={n:6d} NTK={rec['ntk']:.4f} Gau={rec['gaussian']:.4f} Lap={rec['laplace']:.4f} ERM={rec['erm']:.5f}", flush=True)
    print("saved", args.out)


if __name__ == "__main__":
    main()
