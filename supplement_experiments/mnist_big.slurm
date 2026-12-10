#!/bin/bash
#SBATCH --job-name=supp_mnist_big
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=results/supplement/mnist_big_%j.out
#SBATCH --error=results/supplement/mnist_big_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "JobID ${SLURM_JOB_ID} on $(hostname)"; nvidia-smi -L || true
python supplement_experiments/real_mnist.py --ks 2 3 --ns 20000 50000 --epochs 500 --seeds 2 --out results/supplement/real_mnist_big.csv
echo "===== Done ====="
