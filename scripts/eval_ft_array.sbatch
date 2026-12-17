#!/bin/bash
#SBATCH --job-name=wm_eval_ft
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | FT Eval Shard: ${SLURM_ARRAY_TASK_ID}/4"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/eval_manhattan_suite.py \
  --mode trained \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 4 \
  --ckpt-root results/manhattan_ft_ckpts \
  --out-path "results/manhattan_eval_shard_ft_${SLURM_ARRAY_TASK_ID}.json"
