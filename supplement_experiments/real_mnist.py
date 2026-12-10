"""Real inputs, compositional labels. Inputs: k MNIST images concatenated (real pixels, unit-normalized).
Labels from per-image parity bits b_j = +1 (even digit) / -1 (odd): 'product' = prod_j b_j, 'additive' = sum_j b_j / sqrt(k).
Same inputs, same per-image factor, interaction order k vs 1."""
import argparse, os, sys, gzip
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from supplement_experiments.common import run_real_pipeline, device

HERE = os.path.dirname(os.path.abspath(__file__))


def load_idx(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = int.from_bytes(data[:4], "big"); ndim = magic & 0xFF
    shape = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data[4 + 4 * ndim:], dtype=np.uint8).reshape(shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--ns", type=int, nargs="+", default=[1000, 2000, 5000, 10000, 20000])
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--n-test", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", default="results/supplement/real_mnist.csv")
    args = ap.parse_args(); dev = device(); print("device", dev, flush=True)
    dd = os.path.join(HERE, "data", "mnist")
    Xp = load_idx(os.path.join(dd, "train-images-idx3-ubyte.gz")).reshape(-1, 784).astype(np.float64) / 255.0
    yp = load_idx(os.path.join(dd, "train-labels-idx1-ubyte.gz")).astype(int)
    Xq = load_idx(os.path.join(dd, "t10k-images-idx3-ubyte.gz")).reshape(-1, 784).astype(np.float64) / 255.0
    yq = load_idx(os.path.join(dd, "t10k-labels-idx1-ubyte.gz")).astype(int)
    mu = Xp.mean(0, keepdims=True); sd = Xp.std()
    Xp = (Xp - mu) / sd; Xq = (Xq - mu) / sd
    bp = np.where(yp % 2 == 0, 1.0, -1.0); bq = np.where(yq % 2 == 0, 1.0, -1.0)
    print("pool", Xp.shape, "test pool", Xq.shape, flush=True)

    def build(Ximg, b, k, m, rng):
        idx = rng.integers(0, len(Ximg), size=(m, k))
        X = Ximg[idx].reshape(m, -1)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        B = b[idx]
        return X, {"product": np.prod(B, 1), "additive": B.sum(1) / np.sqrt(k)}

    def make_split(k, n, seed):
        rng = np.random.default_rng(100 * k + seed)
        Xte, yte = build(Xq, bq, k, args.n_test, rng)
        rng = np.random.default_rng(100000 + 1000 * k + 10 * n + seed)
        Xtr, ytr = build(Xp, bp, k, n, rng)
        return Xtr, ytr, Xte, yte

    run_real_pipeline(make_split, ["product", "additive"], args.ns, args.seeds, dev, args.out,
                      args.out.replace(".csv", "_spectrum.csv"), dict(epochs=args.epochs), k_list=args.ks,
                      log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
