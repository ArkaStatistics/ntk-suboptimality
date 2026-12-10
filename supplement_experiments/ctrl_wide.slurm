#!/bin/bash
#SBATCH --job-name=supp_ctrl_wide
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=results/supplement/ctrl_wide_%j.out
#SBATCH --error=results/supplement/ctrl_wide_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "JobID ${SLURM_JOB_ID} on $(hostname)"; nvidia-smi -L || true
python supplement_experiments/matched_control.py --erm-seeds 0 --lambdas 1e-12 1e-10 1e-8 1e-7 1e-6 1e-5 1e-4 1e-2 --tune-cap 10000 --out results/supplement/matched_control_wide.csv
echo "===== Done ====="
