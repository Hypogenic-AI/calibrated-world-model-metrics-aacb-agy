#!/bin/bash
#SBATCH --job-name=wm_ft89m_v2
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:35:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | FT v2 Task: ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/finetune_manhattan_v2.py --task-id "${SLURM_ARRAY_TASK_ID}" --out-dir results/manhattan_ft_v2_ckpts --batch-size 128
