#!/bin/bash
#SBATCH --job-name=supp_followup
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=results/supplement/followup_%j.out
#SBATCH --error=results/supplement/followup_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "JobID ${SLURM_JOB_ID} on $(hostname)"; nvidia-smi -L || true
python supplement_experiments/followup_checks.py
echo "===== Done ====="
