#!/bin/bash
#SBATCH --job-name=ntk_e1_overparam
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=/home/aganguli/NTK-experiment/experiments/results/e1_overparam_%j.out
#SBATCH --error=/home/aganguli/NTK-experiment/experiments/results/e1_overparam_%j.err
#
# E1 (overparameterized): same sweep but ERM uses depth-L width-16 networks
# instead of the minimal width-2. This is the practitioner-relevant regime in
# which SGD can actually find good solutions. Random initialization (no Telgarsky).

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

echo "===== Running E1 (overparameterized: width=16, random init) ====="
python e1_sample_complexity/run_e1.py \
    --depths 2 3 4 5 6 7 8 \
    --ns 100 200 500 1000 2000 5000 10000 \
    --n-runs 3 \
    --D-ntk 4 \
    --K-seeds 5 \
    --w-erm 16 \
    --noise-std 0.0 \
    --tag overparam_w16

echo "===== Done ====="
