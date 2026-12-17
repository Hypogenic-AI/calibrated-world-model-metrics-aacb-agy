#!/bin/bash
#SBATCH --job-name=wm_ho_v21
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-7%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | Heldout Eval v2.1 Shard: ${SLURM_ARRAY_TASK_ID}/8"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/eval_heldout_suite.py \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 8 \
  --reuse-unchanged results/heldout_manhattan_all.json \
  --out-path "results/heldout_manhattan_shard_${SLURM_ARRAY_TASK_ID}.json"
