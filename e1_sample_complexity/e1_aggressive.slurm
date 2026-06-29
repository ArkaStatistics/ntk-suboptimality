#!/bin/bash
#SBATCH --job-name=ntk_e1_aggr
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e1_aggressive_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e1_aggressive_%j.err
#
# E1 (aggressively overparameterized): ERM with depth = 2*L, width = 64.
# Tests whether substantial overparameterization (both extra depth AND
# extra width) is enough to escape the optimization gap that width-16
# alone could not overcome.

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

echo "===== Running E1 (aggressive overparam: depth=2L, width=64) ====="
python e1_sample_complexity/run_e1.py \
    --depths 2 3 4 5 6 7 8 \
    --ns 100 200 500 1000 2000 5000 10000 \
    --n-runs 3 \
    --D-ntk 4 \
    --K-seeds 5 \
    --w-erm 64 \
    --L-mult 2 \
    --noise-std 0.0 \
    --tag aggressive_d2L_w64

echo "===== Done ====="
