#!/bin/bash
#SBATCH --job-name=wm_ho_syn
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) | CPU-only Protocol + Heldout Synthetic + Sweeps | Job: ${SLURM_JOB_ID}"
.venv/bin/python src/named_test_suite.py
