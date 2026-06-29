#!/bin/bash
#SBATCH --job-name=ntk_e1_smooth
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e1_smooth_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e1_smooth_%j.err
#
# E1 (smooth iterated witness): g_L = tau^L where tau(z) = sin^2(pi z).
# Same compositional Fourier structure as Telgarsky (2^{L-1} peaks at depth L,
# Fourier mass at ~2^{L-1}) but C^infinity smooth target, so the loss
# landscape for ReLU-network regression is much more tractable for SGD.
# Uses ResMLP architecture (skip connections, per Parhi-Nowak Thm 3.2).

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

echo "===== Running E1 (smooth witness, ResMLP, depth=2L, width=64) ====="
python e1_sample_complexity/run_e1.py \
    --depths 2 3 4 5 6 7 8 \
    --ns 100 200 500 1000 2000 5000 10000 \
    --n-runs 3 \
    --D-ntk 4 \
    --K-seeds 5 \
    --w-erm 64 \
    --L-mult 2 \
    --arch resmlp \
    --optimizer adam \
    --n-epochs 3000 \
    --witness smooth \
    --noise-std 0.0 \
    --tag smooth_resmlp_d2L_w64

echo "===== Done ====="
