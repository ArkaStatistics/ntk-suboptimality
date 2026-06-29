#!/bin/bash
#SBATCH --job-name=ntk_e3_fast
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e3_fast_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e3_fast_%j.err
#
# E3 fast: ReLU width=2048 + Adam-cosine 5k epochs + L-BFGS finetune 1000 iters.
# The ReLU shallow-approximation floor is O(1/w^2): width 256 floors at ~1e-4,
# width 2048 at ~4e-7. We use the wide net so ERM's approximation floor sits
# below the statistical error in the tested n range, making both NTK and ERM
# track the same polynomial decline (the "no exponential gap" message).
# L-BFGS finetune pushes the Adam plateau (~1e-3) down to the floor.
# Estimated wall-clock: ~35 ERM cells * 2 seeds * ~60s = ~75 min.

set -euo pipefail

cd /home/aganguli/NTK-experiment/experiments

echo "===== SLURM job info ====="
echo "JobID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
nvidia-smi -L 2>/dev/null || true
echo ""

source .venv/bin/activate
echo "Python: $(which python)"
python -c "import torch; print(f'torch={torch.__version__}, cuda={torch.cuda.is_available()}')"
echo ""

echo "===== Running E3 fast (ReLU w=2048 + Adam-cosine + L-BFGS) ====="
python -u e3_bandlimited/run_e3_fast.py \
    --ks 1 2 3 4 5 \
    --ns 50 100 200 500 1000 2000 5000 \
    --n-runs 3 \
    --K-seeds 2 \
    --width 2048 \
    --adam-epochs 5000 \
    --adam-lr 3e-3 \
    --lbfgs-iters 1000 \
    --D-ntk 4 \
    --tag fast_relu_w2048

echo "===== Done ====="
