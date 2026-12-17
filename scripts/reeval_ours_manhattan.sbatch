#!/bin/bash
#SBATCH --job-name=wm_reeval_ours
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err

set -euo pipefail
echo "Host: $(hostname) | Re-eval Task: ${SLURM_ARRAY_TASK_ID}/4"
nvidia-smi --query-gpu=name,memory.total --format=csv

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode base --shard-id 0 --num-shards 2 --out-path results/manhattan_eval_shard_base_0.json
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 0 --num-shards 4 --ckpt-root results/manhattan_ft_ckpts --out-path results/manhattan_eval_shard_ft_0.json
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 0 --num-shards 4 --ckpt-root results/manhattan_ckpts --out-path results/manhattan_eval_shard_trained_0.json
    ;;
  1)
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode base --shard-id 1 --num-shards 2 --out-path results/manhattan_eval_shard_base_1.json
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 1 --num-shards 4 --ckpt-root results/manhattan_ft_ckpts --out-path results/manhattan_eval_shard_ft_1.json
    ;;
  2)
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 2 --num-shards 4 --ckpt-root results/manhattan_ft_ckpts --out-path results/manhattan_eval_shard_ft_2.json
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 1 --num-shards 4 --ckpt-root results/manhattan_ckpts --out-path results/manhattan_eval_shard_trained_1.json
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 2 --num-shards 4 --ckpt-root results/manhattan_ckpts --out-path results/manhattan_eval_shard_trained_2.json
    ;;
  3)
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 3 --num-shards 4 --ckpt-root results/manhattan_ft_ckpts --out-path results/manhattan_eval_shard_ft_3.json
    .venv/bin/python src/eval_manhattan_suite.py --ours-only --mode trained --shard-id 3 --num-shards 4 --ckpt-root results/manhattan_ckpts --out-path results/manhattan_eval_shard_trained_3.json
    ;;
esac
echo "Re-eval Task ${SLURM_ARRAY_TASK_ID} completed!"
