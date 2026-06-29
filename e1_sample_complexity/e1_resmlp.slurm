#!/bin/bash
#SBATCH --job-name=ntk_e1_resmlp
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e1_resmlp_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e1_resmlp_%j.err
#
# E1 (ResMLP variant): ERM with residual blocks (skip connections),
# depth=2L, width=64. This architecture is the one Parhi-Nowak's
# representer theorem (Theorem 3.2) actually guarantees in variational
# minimizers, and gives SGD a much smoother loss landscape than plain
# MLPs.
#
# Smoke test at L=5 showed best train loss 3.7e-3 vs plain MLP's 0.083
# plateau — ResMLP escapes the optimization barrier.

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

# Limit thread count to avoid CPU contention if fallback triggers
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

echo "===== Running E1 (ResMLP, depth=2L, width=64, K=8 seeds, Adam) ====="
python e1_sample_complexity/run_e1.py \
    --depths 2 3 4 5 6 7 8 \
    --ns 100 200 500 1000 2000 5000 10000 \
    --n-runs 1 \
    --D-ntk 4 \
    --K-seeds 8 \
    --w-erm 64 \
    --L-mult 2 \
    --arch resmlp \
    --optimizer adam \
    --n-epochs 3000 \
    --noise-std 0.0 \
    --tag resmlp_d2L_w64

echo "===== Done ====="
