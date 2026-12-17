#!/bin/bash
#SBATCH --job-name=wm_dagger89m
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | DAgger Task: ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/finetune_manhattan_dagger.py --task-id "${SLURM_ARRAY_TASK_ID}" --out-dir results/manhattan_ft_v2_ckpts --batch-size 128
