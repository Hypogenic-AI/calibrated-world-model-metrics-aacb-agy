# Calibrated World-Model Metrics for Generative Sequence Models

This repository develops and validates **`CalibratedWM`** ([src/world_model_metric.py](src/world_model_metric.py)), a threshold-free, probability-weighted, horizon-discounted black-box world-model evaluation metric for generative sequence models on deterministic finite automata (DFAs). It reconciles the disconnect between high routing accuracy and Vafa et al. (NeurIPS 2024)'s binary Myhill-Nerode metrics by explicitly separating on-distribution competence from off-distribution (detour & backward-walk) world-model incoherence.

## Key Findings

- **Exact Oracle & Fast CPU Execution**: `CalibratedWM` assigns exact **`1.000000`** to the true DFA world model (verified across synthetic grids, dead-end sink DFAs, and the full 4,562-node Manhattan road graph) in ~300 ms on CPU, with exact determinism and zero I/O side effects.
- **Substantially Better Calibration with Downstream Behavior**: Across 40 goal-directed Manhattan NYC taxi models (including Vafa et al.'s official 89M SP and 1.5B RW checkpoints plus 31 newly trained/fine-tuned GPT-2 models), `CalibratedWM` achieves **mean Spearman $\rho = +0.702$** (95% CI $[+0.488, +0.846]$, $p = 0.0040$; on-distribution component $\rho = +0.848$, $p < 0.0001$) across valid-route rate, shortest-path optimality, random detours, and adversarial detours—versus Vafa Combined ($\rho = +0.109$) and Vafa Compression ($\rho = +0.044$).
- **Perfect Coherent-vs-Incoherent Discrimination**: `CalibratedWM` achieves **`AUROC = 1.000`** (worst-case gap $+0.023$) separating coherent world models from detour-fragile shortcuts, corrupted/relabeled maps, state conflation, and untrained models—compared to Vafa Compression (`AUROC = 0.333`, scoring untrained GPT-2 at `1.000`) and next-token validity (`AUROC = 0.702`, scoring destination-blind conflation at `1.000`).
- **15$\times$ to $\infty\times$ Better Hyperparameter Stability**: Across 6 real Manhattan GPT-2 models, `CalibratedWM` has **exact `0.00000`** standard deviation across $\epsilon \in [10^{-5}, 10^{-1}]$ (vs. Vafa Compression `0.26694`), **`0.00043`** across sample count $M$ (280$\times$ lower), and **`0.00416`** across suffix horizon $H$ (25$\times$ lower).
- **Resolving Metric Artifact vs. Real Incoherence**: On Vafa et al.'s official **1.5B Random-Walks** checkpoint (`99.2%` adversarial detour survival), `CalibratedWM` scores **`0.950`** (`0.000` invalid mass), confirming that low original compression scores were largely a binary-threshold artifact. On the official **89M Shortest-Paths** checkpoint (`95.8%` valid routes, `10.0%` adversarial detours), it scores **`0.642`** (`on = 0.843`, `off = 0.535`, `+0.308` detour gap), exposing genuine off-distribution fragility while predicting empirical detour impossible-street rates at $\rho = +0.918$.

## File Structure

- [`src/world_model_metric.py`](src/world_model_metric.py) — Primary deliverable exposing `evaluate_world_model(world, model, *, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0) -> dict[str, float]` conforming strictly to `scoring/interface.md`.
- [`src/dfa_worlds.py`](src/dfa_worlds.py) — Black-box Manhattan & synthetic DFA worlds, GPT-2 wrapper, oracles, and controlled failure-mode models.
- [`src/downstream_eval.py`](src/downstream_eval.py) — Batched valid-route, shortest-path optimality, random/adversarial detour, next-token validity, and linear state probe evaluators.
- [`src/train_manhattan.py`](src/train_manhattan.py) & [`src/finetune_manhattan_ladder.py`](src/finetune_manhattan_ladder.py) — Multi-regime Manhattan GPT-2 training & 89M fine-tuning scripts.
- [`src/eval_manhattan_suite.py`](src/eval_manhattan_suite.py), [`src/eval_manhattan_sweeps.py`](src/eval_manhattan_sweeps.py), [`src/run_smoke_and_synthetic.py`](src/run_smoke_and_synthetic.py) — Full calibration, discrimination, and hyperparameter-stability benchmark runners.
- [`src/analyze_and_plot.py`](src/analyze_and_plot.py) & [`src/verify_protocol.py`](src/verify_protocol.py) — Bootstrap statistical analysis, Okabe-Ito dual PDF/PNG figure generator, and CPU protocol verification.
- [`scripts/`](scripts/) — DSI Slurm `sbatch` scripts and reporting utilities.
- [`results/`](results/) & [`figures/`](figures/) — Structured JSON outputs, markdown tables, and publication-ready figures (`fig1`–`fig6`).
- [`REPORT.md`](REPORT.md) — Complete research report with full methodology, tables, statistical tests, and figures.

## Quick Reproduction

```bash
# Activate isolated environment
source .venv/bin/activate

# 1. Strict CPU protocol & oracle verification (via Slurm)
sbatch --chdir="$PWD" scripts/verify_protocol.sbatch

# 2. Synthetic DFA validation & official SP smoke check
sbatch --chdir="$PWD" scripts/smoke_test.sbatch

# 3. Full Manhattan multi-regime training, evaluation, sweeps & analysis
sbatch --chdir="$PWD" scripts/train_array.sbatch
sbatch --chdir="$PWD" scripts/finetune_ladder.sbatch
sbatch --chdir="$PWD" scripts/eval_base_models.sbatch
sbatch --chdir="$PWD" scripts/eval_manhattan_array.sbatch
sbatch --chdir="$PWD" scripts/eval_ft_array.sbatch
sbatch --chdir="$PWD" scripts/eval_sweeps.sbatch
sbatch --chdir="$PWD" scripts/analyze_plot.sbatch
```

See [REPORT.md](REPORT.md) for the complete experimental analysis and discussion.
