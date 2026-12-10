#!/bin/bash
#SBATCH --job-name=supp_small
#SBATCH --partition=main
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=results/supplement/small_%j.out
#SBATCH --error=results/supplement/small_%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "JobID ${SLURM_JOB_ID} on $(hostname)"; nvidia-smi -L || true
python supplement_experiments/sawtooth_design.py
python supplement_experiments/parity_allseeds.py
python supplement_experiments/matched_control.py
echo "===== Done ====="
