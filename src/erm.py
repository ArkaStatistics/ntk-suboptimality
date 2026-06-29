"""
Depth-L, width-w ReLU network for fixed-architecture ERM.

Implements:
  - Standard depth-L MLP with ReLU activations and width-w hidden layers.
  - Training loop with Adam + weight decay (proxy for R-BV^2 regularization).
  - "Smart" warm-start initialization from the Telgarsky construction
    (relevant when the target is g_L itself).
  - Best-of-K-seeds wrapper to mitigate the non-convex optimization landscape.

Theorem 3 of the paper gives the statistical guarantee; this module provides
the algorithmic implementation. Note that even if SGD does not find the global
minimum, the statistical content of Theorem 3 (excess risk bound) still holds
for the empirical risk minimizer in principle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class ERMConfig:
    """Training configuration for the ERM network."""
    L: int                            # depth
    w: int = 2                        # width per hidden layer
    weight_decay: float = 1e-4        # L2 regularization on weights
    learning_rate: float = 1e-2
    n_epochs: int = 5000
    batch_size: int = -1              # -1 = full-batch
    K_seeds: int = 5                  # number of random restarts
    use_telgarsky_init: bool = True   # try the smart init too
    verbose: bool = False
    device: str = "cpu"               # or "cuda"
    optimizer: str = "adam"           # "adam" or "lbfgs"
    arch: str = "mlp"                 # "mlp" or "resmlp" (with skip connections)


def _make_arch(config) -> nn.Module:
    """Factory: create network from config.arch."""
    if config.arch == "mlp":
        return ReLUMLP(L=config.L, w=config.w)
    elif config.arch == "resmlp":
        return ReLUResMLP(L=config.L, w=config.w)
    else:
        raise ValueError(f"Unknown arch: {config.arch}. Use 'mlp' or 'resmlp'.")


class ReLUMLP(nn.Module):
    """Depth-L, width-w ReLU MLP with scalar input and scalar output.

    Architecture:
      Input: scalar z in R.
      Hidden layers 1 .. L: fully-connected w units with ReLU.
      Output: scalar.
    """

    def __init__(self, L: int, w: int):
        super().__init__()
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        if w < 1:
            raise ValueError(f"w must be >= 1, got {w}")

        self.L = L
        self.w = w

        # First hidden layer: 1 -> w
        layers = [nn.Linear(1, w), nn.ReLU()]
        # Intermediate hidden layers: w -> w
        for _ in range(L - 1):
            layers.append(nn.Linear(w, w))
            layers.append(nn.ReLU())
        # Output layer: w -> 1 (no activation)
        layers.append(nn.Linear(w, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z shape: (n,) or (n, 1)
        if z.dim() == 1:
            z = z.unsqueeze(-1)
        return self.net(z).squeeze(-1)


class ReLUResMLP(nn.Module):
    """Depth-L, width-w residual ReLU MLP — ResNet-style with skip connections.

    Architecture:
      Input: scalar z in R, projected up to w-dim hidden state.
      Residual blocks 1..L: h <- h + Linear(ReLU(Linear(h)))
        Each block has a pre-activation ReLU and adds its output back to the input
        (the residual connection).
      Output: scalar (down-projected from w-dim).

    The skip connections are exactly what Parhi-Nowak's representer theorem
    (Theorem 3.2) guarantees in the variational minimizers of weight-decay-
    regularized ERM. This architecture is therefore in the deep R-BV²_deep
    function class and statistically equivalent to the plain MLP — but the
    skip connections give SGD a much smoother loss landscape to navigate.
    """

    def __init__(self, L: int, w: int):
        super().__init__()
        if L < 1:
            raise ValueError(f"L must be >= 1, got {L}")
        if w < 2:
            raise ValueError(f"ResMLP requires w >= 2, got {w}")

        self.L = L
        self.w = w

        self.in_proj = nn.Linear(1, w)
        # Each residual block: Linear -> ReLU -> Linear
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w))
            for _ in range(L)
        ])
        self.out_proj = nn.Linear(w, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(-1)
        h = self.in_proj(z)
        for block in self.blocks:
            h = h + block(h)  # skip connection
        return self.out_proj(h).squeeze(-1)


def telgarsky_init(model: ReLUMLP) -> None:
    """Initialize ReLUMLP weights to exactly realize the Telgarsky sawtooth g_L.

    Requires L >= 1 and w >= 2. Sets remaining weights (when w > 2) to small
    random values that effectively zero out additional neurons.

    The Telgarsky construction for tau:
      tau(z) = 2*ReLU(z) - 4*ReLU(z - 1/2)
    Realized as:
      h1 = ReLU(W1 @ z + b1) with W1 = [[1], [1], ..., [1]], b1 = [0, -0.5, 0, 0, ...]
      For each subsequent layer: same structure, applied to the 1-dim output of previous layer.

    Architecture maps:
      Layer 1: 1 -> w. We want output[0] = ReLU(z), output[1] = ReLU(z - 1/2).
        Other outputs (w >= 3): we want them to be ~0.
      Layer 2..L: w -> w. We want to compute tau on the linear combination 2*h[0] - 4*h[1].
        First map to 1-dim "summary", then back to w.
        Simpler: collapse the 1-dim signal to a single neuron carrying the running value.
        Actually, easier: each layer ell maps the 1-dim "current value" to a 2-dim hidden
        representation [ReLU(current), ReLU(current - 1/2)], then output is 2*h[0] - 4*h[1].

    For simplicity, we only set the first two neurons of each hidden layer and zero out the rest.
    """
    if model.w < 2:
        raise ValueError("Telgarsky init requires w >= 2.")

    with torch.no_grad():
        layers = [m for m in model.net if isinstance(m, nn.Linear)]
        # layers[0] is input -> w (input dim 1)
        # layers[1..L-1] are w -> w
        # layers[L] is w -> 1

        # First layer: input -> w
        W1 = layers[0].weight  # shape (w, 1)
        b1 = layers[0].bias    # shape (w,)
        W1.zero_()
        b1.zero_()
        W1[0, 0] = 1.0
        W1[1, 0] = 1.0
        b1[0] = 0.0
        b1[1] = -0.5

        # For intermediate layers (1 .. L-1):
        # Input is w-dim h_{prev} = (ReLU(prev), ReLU(prev - 0.5), 0, 0, ...).
        # The "prev" value is recovered as 2*h[0] - 4*h[1] = tau(prev).
        # We want this layer's output to be (ReLU(tau(prev)), ReLU(tau(prev) - 0.5), 0, ...).
        for ell in range(1, model.L):
            W = layers[ell].weight  # shape (w, w)
            b = layers[ell].bias
            W.zero_()
            b.zero_()
            # Compute linear combination = 2 * h[0] - 4 * h[1]
            # New hidden[0] = ReLU(2*h[0] - 4*h[1])
            W[0, 0] = 2.0
            W[0, 1] = -4.0
            b[0] = 0.0
            # New hidden[1] = ReLU(2*h[0] - 4*h[1] - 0.5)
            W[1, 0] = 2.0
            W[1, 1] = -4.0
            b[1] = -0.5

        # Output layer: w -> 1
        # Output = 2 * h[0] - 4 * h[1] = tau(prev) = final value
        W_out = layers[-1].weight  # shape (1, w)
        b_out = layers[-1].bias
        W_out.zero_()
        b_out.zero_()
        W_out[0, 0] = 2.0
        W_out[0, 1] = -4.0


def train_erm(
    z_train: np.ndarray,
    y_train: np.ndarray,
    config: ERMConfig,
    init_mode: str = "random",
    seed: int = 0,
) -> tuple[ReLUMLP, list[float]]:
    """Train a single ReLUMLP on (z_train, y_train) and return the trained model + loss history.

    Args:
        z_train, y_train: numpy arrays of shape (n,).
        config: ERMConfig.
        init_mode: "random" (default) or "telgarsky" (use exact init).
        seed: random seed.

    Returns:
        (trained model, training loss per epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Robust device allocation: try requested device, fall back to CPU on OOM.
    # Needed because SLURM may allocate us a GPU that's already memory-full
    # from a zombie process or another user's leak.
    requested = config.device
    try:
        device = torch.device(requested)
        model = _make_arch(config).to(device)
    except (torch.AcceleratorError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            print(f"[ERM] {requested} unavailable ({str(e)[:80]}...), falling back to CPU")
            device = torch.device("cpu")
            model = _make_arch(config).to(device)
        else:
            raise
    if init_mode == "telgarsky":
        telgarsky_init(model)

    z_t = torch.from_numpy(z_train).float().to(device)
    y_t = torch.from_numpy(y_train).float().to(device)

    loss_history = []

    if config.optimizer.lower() == "lbfgs":
        # L-BFGS is full-batch and uses second-order info via approximate Hessian.
        # For small non-convex problems it can escape saddle points where Adam stalls.
        # Weight decay is added manually since L-BFGS doesn't support weight_decay arg.
        optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=config.learning_rate if config.learning_rate <= 1.0 else 1.0,
            max_iter=20,                # inner iterations per outer step
            history_size=100,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-12,
            tolerance_change=1e-14,
        )
        # Outer loop: each "epoch" is one optimizer.step(closure) call
        # which internally does up to max_iter line-search iterations.
        wd = config.weight_decay
        outer_steps = max(50, config.n_epochs // 20)  # ~250 outer steps if n_epochs=5000
        for epoch in range(outer_steps):
            def closure():
                optimizer.zero_grad()
                pred = model(z_t)
                loss = ((pred - y_t) ** 2).mean()
                # Manual L2 penalty (no weight_decay arg for LBFGS)
                if wd > 0:
                    l2 = sum((p ** 2).sum() for p in model.parameters())
                    loss = loss + wd * l2
                loss.backward()
                return loss
            loss = optimizer.step(closure)
            loss_history.append(float(loss.item()))
            if config.verbose and (epoch % max(1, outer_steps // 10) == 0):
                print(f"  L-BFGS step {epoch:4d}: loss = {loss.item():.6e}")
    else:
        # Default: Adam
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        for epoch in range(config.n_epochs):
            model.train()
            if config.batch_size > 0 and config.batch_size < len(z_train):
                idx = torch.randperm(len(z_train))[: config.batch_size]
                z_b, y_b = z_t[idx], y_t[idx]
            else:
                z_b, y_b = z_t, y_t

            pred = model(z_b)
            loss = ((pred - y_b) ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_history.append(float(loss.item()))

            if config.verbose and (epoch % max(1, config.n_epochs // 10) == 0):
                print(f"  epoch {epoch:5d}: loss = {loss.item():.6e}")

    return model, loss_history


def train_erm_best_of_K(
    z_train: np.ndarray,
    y_train: np.ndarray,
    config: ERMConfig,
    seeds: list[int] | None = None,
) -> tuple[ReLUMLP, dict]:
    """Train K instances of the ERM network with different seeds + Telgarsky init,
    return the one with the lowest final training loss.

    Args:
        z_train, y_train: training data.
        config: ERMConfig.
        seeds: list of seeds. If None, use range(K_seeds).

    Returns:
        (best model, info dict with all run statistics).
    """
    if seeds is None:
        seeds = list(range(config.K_seeds))

    best_loss = float("inf")
    best_model = None
    all_runs = []

    init_modes = ["random"] * len(seeds)
    if config.use_telgarsky_init:
        init_modes = init_modes + ["telgarsky"]
        seeds_with_telgarsky = seeds + [seeds[-1] + 1]
    else:
        seeds_with_telgarsky = seeds

    for seed, init_mode in zip(seeds_with_telgarsky, init_modes):
        model, history = train_erm(z_train, y_train, config, init_mode=init_mode, seed=seed)
        final_loss = history[-1]
        all_runs.append({
            "seed": seed,
            "init_mode": init_mode,
            "final_loss": final_loss,
            "loss_history": history,
        })
        if final_loss < best_loss:
            best_loss = final_loss
            best_model = model

    return best_model, {"runs": all_runs, "best_loss": best_loss}


def predict_with_model(model: ReLUMLP, z: np.ndarray) -> np.ndarray:
    """Evaluate the ReLUMLP at a numpy array of inputs."""
    model.eval()
    with torch.no_grad():
        z_t = torch.from_numpy(z).float()
        if next(model.parameters()).is_cuda:
            z_t = z_t.cuda()
        pred = model(z_t).cpu().numpy()
    return pred


if __name__ == "__main__":
    # Smoke test: try to fit g_2 with a depth-2 width-2 network using Telgarsky init.
    import sys
    sys.path.insert(0, "src")
    from sawtooth import g_L

    print("== ERM smoke test: depth-2 width-2 net on g_2 with Telgarsky init ==")

    rng = np.random.default_rng(0)
    z_train = rng.uniform(0, 1, size=200)
    y_train = g_L(z_train, L=2)

    config = ERMConfig(L=2, w=2, n_epochs=2000, learning_rate=1e-3, K_seeds=2, verbose=False)
    model, info = train_erm_best_of_K(z_train, y_train, config)
    print(f"  Best final loss: {info['best_loss']:.6e}")
    print(f"  Init modes tried: {[r['init_mode'] for r in info['runs']]}")
    losses_fmt = [f"{r['final_loss']:.4e}" for r in info['runs']]
    print(f"  Final losses: {losses_fmt}")

    # Test set evaluation
    z_test = np.linspace(0, 1, 1000)
    y_test = g_L(z_test, L=2)
    pred = predict_with_model(model, z_test)
    err = float(np.mean((pred - y_test) ** 2))
    print(f"  Test L2 error: {err:.6e}")
    print(f"  Telgarsky init should achieve near-zero loss; random init may be worse.")
