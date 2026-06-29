#!/bin/bash
#SBATCH --job-name=ntk_e1_noisy
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e1_noisy_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e1_noisy_%j.err
#
# E1 (noisy, supplementary): same sweep with Gaussian noise (sigma = 0.05).
# Validates Theorem 5's minimax lower bound, which requires noisy observations.

set -euo pipefail

cd /home/aganguli/NTK-experiment/experiments

echo "===== SLURM job info ====="
echo "JobID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
nvidia-smi -L 2>/dev/null || true
echo ""

source .venv/bin/activate

echo "===== Running E1 (noisy) ====="
python e1_sample_complexity/run_e1.py \
    --depths 2 3 4 5 6 7 8 \
    --ns 100 200 500 1000 2000 5000 10000 \
    --n-runs 3 \
    --D-ntk 4 \
    --K-seeds 5 \
    --noise-std 0.05 \
    --tag noisy

echo "===== Done ====="
