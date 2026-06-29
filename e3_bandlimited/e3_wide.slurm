#!/bin/bash
#SBATCH --job-name=ntk_e3_wide
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e3_wide_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e3_wide_%j.err
#
# E3 re-run with WIDE 2-layer ReLU ERM.
# Original run used L=3, w=8 which is too small to express cos(5*pi*z) cleanly,
# so ERM looked much worse than NTK. We re-run with L=2, w=128 (sufficient to
# express any of cos(k*pi*z) for k <= 5 by Yarotsky-style approximation) and
# more epochs so the optimizer has time to drive the loss down.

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

echo "===== Running E3 (wide ERM: L=2, w=128, 10k epochs) ====="
python -u e3_bandlimited/run_e3.py \
    --ks 1 2 3 4 5 \
    --ns 50 100 200 500 1000 2000 5000 \
    --n-runs 3 \
    --D-ntk 4 \
    --L-arch 2 --w-arch 128 \
    --K-seeds 3 \
    --n-epochs 10000 \
    --lr 3e-3 \
    --tag wide_L2_w128

echo "===== Done ====="
