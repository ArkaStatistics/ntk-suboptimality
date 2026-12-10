"""Sparse parity d=30, k=4: report EVERY initialization (no best-of selection). Paper protocol otherwise."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch, pandas as pd
from supplement_experiments.common import train_twolayer_fullbatch, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=30); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--ns", type=int, nargs="+", default=[1000, 2000, 3000, 5000, 10000])
    ap.add_argument("--data-seeds", type=int, default=3); ap.add_argument("--inits", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3000); ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--out", default="results/supplement/parity_allseeds.csv")
    args = ap.parse_args(); dev = device(); d, k = args.d, args.k
    rows = []
    for n in args.ns:
        for ds in range(args.data_seeds):
            rng = np.random.default_rng(1000 * d + 100 * k + n + ds)
            Xtr = rng.choice([-1.0, 1.0], size=(n, d)); ytr = np.prod(Xtr[:, :k], 1)
            Xte = rng.choice([-1.0, 1.0], size=(args.n_test, d)); yte = np.prod(Xte[:, :k], 1)
            for init in range(args.inits):
                t0 = time.time()
                te, tr = train_twolayer_fullbatch(Xtr, ytr, Xte, yte, dev, epochs=args.epochs, seed=1000 * ds + init)
                rows.append(dict(d=d, k=k, n=n, data_seed=ds, init=init, test_mse=te, train_mse=tr, success=int(te < 0.1)))
                print(f"n={n} ds={ds} init={init} test={te:.3e} train={tr:.3e} [{time.time()-t0:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    df = pd.DataFrame(rows)
    print(df.groupby("n").agg(success_rate=("success", "mean"), median=("test_mse", "median"), best=("test_mse", "min"), worst=("test_mse", "max")))


if __name__ == "__main__":
    main()
