# Exponential Sub-Optimality of the NTK for Compositional Learning

Code to reproduce the figures in

> **A Function-Space Dichotomy for Compositional Learning:
> Exponential Sub-Optimality of the Neural Tangent Kernel.**
> Arkaprabha Ganguli and Emil Constantinescu.

The paper studies, on the unit circle, when and by how much the neural tangent
kernel (NTK) is sub-optimal relative to the minimax floor of the deep ReLU
architecture class. The experiments here back the three empirical claims: the
NTK eigenvalues decay like `k^-2`, there is **no** gap on smooth (bandlimited)
targets, and there is a large gap on hypercube sparse parities.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is recommended. `torch` is only needed to *re-run* the ERM
experiments (E1, E3, E4); regenerating the figures from the shipped CSVs needs
only `numpy`, `pandas`, and `matplotlib`. A GPU helps for E1/E4 but is optional.

## Reproduce the paper figures

All four figures are regenerated from the result CSVs in `results/` (no
re-training required):

```bash
python make_paper_figures.py        # writes figures/figure_{0,2,3,4}_*.pdf
```

| Paper figure | File | Source |
|---|---|---|
| Telgarsky sawtooth `g_L`, `L=1,2,3` | `figure_0_sawtooth.pdf` | analytic, `src/sawtooth.py` |
| NTK eigenvalue decay on `S^1` | `figure_2_eigenvalue_decay.pdf` | `results/e2_eigenvalues.csv` (E2) |
| Bandlimited targets, no gap | `figure_3_no_gap.pdf` | `results/e3_results_fast_relu_w2048.csv` (E3) |
| Sparse parity, ERM vs NTK | `figure_4_parity.pdf` | `results/e4_results_parity_d30d50_k3k4.csv` (E4) |

(The paper uses figure numbers 0, 2, 3, 4; figure 1 is schematic.)

## Re-run the experiments from scratch

Each experiment has a runner that writes a CSV into `results/`. Examples:

```bash
python e2_eigenvalue_decay/run_e2.py      # NTK spectrum on S^1
python e3_bandlimited/run_e3_fast.py      # bandlimited ERM vs NTK (wide ReLU + L-BFGS)
python e4_parity/run_e4_parity.py         # hypercube sparse parity, ERM vs NTK
python e1_sample_complexity/run_e1.py     # depth-indexed sample-complexity sweep
```

then `python make_paper_figures.py` to redraw. The `*.slurm` files in each
directory record the exact cluster configurations used for the runs in the paper.

## Layout

```
src/                 core modules
  ntk.py             arc-cosine / bias-augmented NTK, kernel ridge regression
  erm.py             ReLU-network ERM (Adam, L-BFGS)
  sawtooth.py        Telgarsky sawtooth g_L = tau^L and its analytic properties
  utils.py           shared helpers
e1_sample_complexity/  depth-L sample-complexity sweep (run_e1.py, *.slurm)
e2_eigenvalue_decay/   NTK eigenvalue decay (run_e2.py)
e3_bandlimited/        smooth-target no-gap experiment (run_e3*.py, make_fig_e3.py)
e4_parity/             sparse-parity gap experiment (run_e4_parity.py, make_fig_parity.py)
results/               result CSVs consumed by make_paper_figures.py
figures/               generated PDFs
make_paper_figures.py  one-shot regeneration of all paper figures
```

## Citation

```bibtex
@article{ganguli2026ntk,
  title  = {A Function-Space Dichotomy for Compositional Learning:
            Exponential Sub-Optimality of the Neural Tangent Kernel},
  author = {Ganguli, Arkaprabha and Constantinescu, Emil},
  year   = {2026}
}
```

## License

MIT. See [LICENSE](LICENSE).
