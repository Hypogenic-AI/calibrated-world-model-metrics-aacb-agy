#!/bin/bash
#SBATCH --job-name=wm_eval_dag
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
echo "Host: $(hostname) | Eval DAgger Shard: ${SLURM_ARRAY_TASK_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python src/eval_heldout_suite.py \
  --shard-id "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 2 \
  --family-prefix "ft89m_dagger" \
  --out-path "results/heldout_manhattan_shard_$((6 + SLURM_ARRAY_TASK_ID)).json"
