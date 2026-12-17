#!/bin/bash
#SBATCH --job-name=wm_sweeps_ours
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | Sweep Ours-Only Task: ${SLURM_ARRAY_TASK_ID}/6"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/eval_manhattan_sweeps.py --model-idx "${SLURM_ARRAY_TASK_ID}" --ours-only
