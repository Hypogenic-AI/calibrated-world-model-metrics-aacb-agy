#!/bin/bash
#SBATCH --job-name=wm_plot_v2
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:03:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
mkdir -p "dsi-slurm-artifacts/${SLURM_JOB_ID}"
echo "Host: $(hostname) | Round 2 Plot-Only Polish | Job: ${SLURM_JOB_ID}"
.venv/bin/python src/analyze_and_plot_v2.py --plot-only
