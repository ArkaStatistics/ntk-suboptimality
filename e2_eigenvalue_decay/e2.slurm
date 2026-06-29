#!/bin/bash
#SBATCH --job-name=ntk_e2
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e2_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e2_%j.err
#
# E2: NTK eigenvalue decay validation (Theorem 1).
# This experiment is CPU-bound (eigendecomposition of Gram matrix) but we
# request 1 GPU for consistency with the rest of the pipeline.

set -euo pipefail

cd /home/aganguli/NTK-experiment/experiments

echo "===== SLURM job info ====="
echo "JobID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "GPUs allocated: ${SLURM_GPUS_ON_NODE:-unknown}"
nvidia-smi -L 2>/dev/null || echo "(nvidia-smi not available)"
echo ""

# Activate venv
source .venv/bin/activate

echo "Python: $(which python)"
echo "Working directory: $(pwd)"
echo ""

echo "===== Running E2 (publication run, N=5000) ====="
python e2_eigenvalue_decay/run_e2.py \
    --N 5000 \
    --depths 2 3 5 10 \
    --bias-augmented

echo ""
echo "===== Done ====="
