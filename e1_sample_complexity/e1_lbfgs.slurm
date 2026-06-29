#!/bin/bash
#SBATCH --job-name=ntk_e1_lbfgs
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e1_lbfgs_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e1_lbfgs_%j.err
#
# E1 (L-BFGS variant): ERM with depth=2L, width=64, but using L-BFGS
# instead of Adam. L-BFGS uses approximate second-order information
# (quasi-Newton) which can escape saddle points and bad local minima
# that first-order methods like Adam get stuck at on the Telgarsky
# sawtooth's non-convex landscape.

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

# Limit thread count to avoid CPU contention thrashing under L-BFGS
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "===== Running E1 (L-BFGS optimizer, depth=2L, width=64) ====="
python e1_sample_complexity/run_e1.py \
    --depths 2 3 4 5 6 7 8 \
    --ns 100 200 500 1000 2000 5000 10000 \
    --n-runs 3 \
    --D-ntk 4 \
    --K-seeds 5 \
    --w-erm 64 \
    --L-mult 2 \
    --optimizer lbfgs \
    --noise-std 0.0 \
    --tag lbfgs_d2L_w64

echo "===== Done ====="
