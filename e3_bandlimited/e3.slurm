#!/bin/bash
#SBATCH --job-name=ntk_e3
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e3_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e3_%j.err
#
# E3: Bandlimited targets — no exponential gap (Corollary 4 sanity check).

set -euo pipefail

cd /home/aganguli/NTK-experiment/experiments

echo "===== SLURM job info ====="
echo "JobID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
nvidia-smi -L 2>/dev/null || true
echo ""

source .venv/bin/activate

echo "===== Running E3 ====="
python e3_bandlimited/run_e3.py \
    --ks 1 2 3 4 5 \
    --ns 50 100 200 500 1000 2000 5000 \
    --n-runs 3 \
    --D-ntk 4 \
    --L-arch 3 --w-arch 8 \
    --K-seeds 3

echo "===== Done ====="
