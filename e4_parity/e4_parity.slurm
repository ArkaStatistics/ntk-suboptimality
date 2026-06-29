#!/bin/bash
#SBATCH --job-name=ntk_e4_parity
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e4_parity_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e4_parity_%j.err
#
# E4: Sparse parity demonstration.
# Target: f(x) = x_1 * ... * x_k on hypercube {-1,+1}^d.
# NTK lower bound (Daniely-Malach 2020): Omega(d^k) samples.
# 2-layer ReLU + SGD upper bound: poly(d) * exp(k) samples.
# This is where ERM-SGD provably beats NTK at realistic n.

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

echo "===== Running E4 (sparse parity, d in {30, 50}, k in {3, 4}) ====="
python e4_parity/run_e4_parity.py \
    --ds 30 50 \
    --ks 3 4 \
    --ns 200 500 1000 2000 5000 10000 \
    --n-runs 3 \
    --K-seeds 3 \
    --width 512 \
    --epochs 3000 \
    --lr 1e-2 \
    --D-ntk 4 \
    --tag parity_d30d50_k3k4

echo "===== Done ====="
