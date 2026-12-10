# When the Neural Tangent Kernel Is Exponentially Sub-Optimal

Code to reproduce the figures in

> **Fourier Complexity versus Architectural Complexity:
> When the Neural Tangent Kernel Is Exponentially Sub-Optimal.**
> Arkaprabha Ganguli and Emil Constantinescu. AAAI 2027.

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
python make_paper_figures.py        # writes figures/figure_{0,2,3,4,5,6}_*.pdf
```

| Paper figure | File | Source |
|---|---|---|
| Telgarsky sawtooth `g_L`, `L=1,2,3` | `figure_0_sawtooth.pdf` | analytic, `src/sawtooth.py` |
| NTK eigenvalue decay on `S^1` | `figure_2_eigenvalue_decay.pdf` | `results/e2_eigenvalues.csv` (E2) |
| Bandlimited targets, no gap | `figure_3_no_gap.pdf` | `results/e3_results_fast_relu_w2048.csv` (E3) |
| Sparse parity: NTK/Gaussian/Laplace KRR vs ERM | `figure_4_parity.pdf` | `results/e4_results_parity_d30d50_k3k4.csv` + `results/e4_kernels_d30_k4.csv` (E4) |
| Parity gap as a scaling law (`d,k` sweep) | `figure_5_scaling.pdf` | `results/e4_scaling_sweep.csv` (E4) |
| Continuous smooth-vs-compositional control | `figure_6_control.pdf` | `results/e3c_continuous_control_v2.csv` (E3c) |

Figures 2-6 are reproduced exactly as they appear in the paper; `figure_0` (the analytic sawtooth
illustration) differs from the paper's version only in styling.

(Figure numbering follows the source scripts; the sawtooth and no-gap figures now
appear in the supplementary material, and figures 5-6 are the scaling-law and
continuous-control additions.)

## Re-run the experiments from scratch

Each experiment has a runner that writes a CSV into `results/`. Examples:

```bash
python e2_eigenvalue_decay/run_e2.py      # NTK spectrum on S^1
python e3_bandlimited/run_e3_fast.py      # bandlimited ERM vs NTK (wide ReLU + L-BFGS)
python e4_parity/run_e4_parity.py         # hypercube sparse parity, ERM vs NTK
python e4_parity/run_scaling_sweep.py     # parity scaling law: d,k sweep (figure 5)
python e4_parity/run_continuous_control_v2.py  # continuous smooth-vs-compositional control (figure 6)
python e1_sample_complexity/run_e1.py     # depth-indexed sample-complexity sweep
```

then `python make_paper_figures.py` to redraw. The `*.slurm` files in each
directory record the exact cluster configurations used for the runs in the paper.

## Supplementary experiments (E6-E9)

`supplement_experiments/` holds the experiments added in the supplementary material.
Each runner writes a CSV into `results/supplement/` (the CSVs used in the paper are included):

| Supplement | Runner | Result CSV |
|---|---|---|
| E6: sawtooth under equispaced, jittered and i.i.d. designs | `sawtooth_design.py` | `sawtooth_design.csv` |
| E7: sparse parity, every initialization reported | `parity_allseeds.py` | `parity_allseeds.csv` |
| E8: matched-factor control (sum vs product of the same `tanh` factor) | `matched_control.py` (wide ridge grid: see `ctrl_wide.slurm`) | `matched_control_wide.csv` |
| E9: MNIST with additive vs compositional labels | `real_mnist.py` | `real_mnist.csv`, `real_mnist_big.csv` (+ `*_spectrum.csv`) |
| Parity table cell `d=30, k=4, n=10^4` (Gaussian/Laplace KRR) | `followup_checks.py` | `parity_kernels_d30k4_n10000.csv` |

Run them from the repository root, e.g. `python supplement_experiments/sawtooth_design.py`; the `*.slurm`
files record the cluster settings used (submit from the repository root). E9 needs the four MNIST files
(`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`,
`t10k-labels-idx1-ubyte.gz`) in `supplement_experiments/data/mnist/`. Redraw the supplementary figures
`figure_R1`-`figure_R4` from the CSVs with

```bash
python supplement_experiments/make_supp_figures.py   # writes figures/figure_R{1,2,3,4}_*.pdf
```

**Experiment labels.** The directory names predate the paper's numbering: the paper's E1 (NTK spectrum) is
`e2_eigenvalue_decay/`, E2 (bandlimited, no gap) is `e3_bandlimited/`, E3 (sparse parity) and E5 (scaling
law) are in `e4_parity/`, and E4 (continuous control) is `e4_parity/run_continuous_control_v2.py`.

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
e4_parity/             sparse-parity gap, scaling sweep, continuous control
supplement_experiments/  supplementary experiments E6-E9 (see above)
results/               result CSVs consumed by make_paper_figures.py
figures/               generated PDFs
make_paper_figures.py  one-shot regeneration of all paper figures
```

## Citation

```bibtex
@inproceedings{ganguli2027ntk,
  title     = {Fourier Complexity versus Architectural Complexity:
               When the Neural Tangent Kernel Is Exponentially Sub-Optimal},
  author    = {Ganguli, Arkaprabha and Constantinescu, Emil},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT. See [LICENSE](LICENSE).
