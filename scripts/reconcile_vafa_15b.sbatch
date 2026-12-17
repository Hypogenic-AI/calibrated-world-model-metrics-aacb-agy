#!/bin/bash
#SBATCH --job-name=wm_reconcile15b
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) | Job: ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/reconcile_vafa_15b.py
