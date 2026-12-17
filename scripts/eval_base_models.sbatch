#!/bin/bash
#SBATCH --job-name=wm_eval_base
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | Base Eval Shard: ${SLURM_ARRAY_TASK_ID}/2"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/eval_manhattan_suite.py \
  --mode base \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 2 \
  --out-path "results/manhattan_eval_shard_base_${SLURM_ARRAY_TASK_ID}.json"
if [ "${SLURM_ARRAY_TASK_ID}" -eq 0 ]; then
  .venv/bin/python src/analyze_map_reconstruction.py
fi
