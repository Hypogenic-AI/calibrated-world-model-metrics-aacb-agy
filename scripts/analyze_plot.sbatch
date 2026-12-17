#!/bin/bash
#SBATCH --job-name=wm_analyze
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Host: $(hostname) (Refresh sink-fixed Manhattan oracle + Statistical analysis & figure rendering)"
.venv/bin/python -c "
import json
from src.dfa_worlds import DFAWorld, TrueDFAOracleModel
from src.world_model_metric import evaluate_world_model

w = DFAWorld.from_manhattan_dir('datasets/nyc-taxi/shortest-paths', max_eval_sequences=1200, max_valid_pairs=15000, seed=42)
oracle = TrueDFAOracleModel(w)
res = evaluate_world_model(w, oracle, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
assert abs(res['score'] - 1.0) < 1e-12, res
p = 'results/manhattan_eval_shard_base_1.json'
d = json.load(open(p))
for r in d['records']:
    if r['id'] == 'oracle_true_dfa':
        r['ours'] = res
json.dump(d, open(p, 'w'), indent=2)
print('Refreshed oracle_true_dfa in base_1 -> score =', res['score'])
"
.venv/bin/python src/analyze_and_plot.py
.venv/bin/python scripts/print_report_tables.py > results/report_tables.md
echo "All analysis & figures complete!"
