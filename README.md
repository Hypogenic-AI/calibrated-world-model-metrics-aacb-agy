# What Does a World-Model Metric Add Beyond Next-Token Validity?

This repository contains the Round-2 follow-up study (building on `v1-autoresearch`) evaluating what black-box world-model metrics add beyond strong next-token validity baselines—including off-route (detour) validity and arrival/termination recall—under strict Design vs. Held-Out splits, unseen validity-blind failure tests, and formal theory.

## Key Findings

- **Coherent Model Ranking (Honest Negative / Parity Result):** On 22 held-out coherent Manhattan neural models (official SP 89M, official RW 1.5B, and 20 strong fine-tuned 89M checkpoints achieving 71–99% valid routes), the frozen 0-free-parameter 4-pillar world-model metric (`Ours V2` in [`src/world_model_metric.py`](src/world_model_metric.py), mean Spearman $\rho = +0.412$) is statistically indistinguishable by paired bootstrap from plain next-token validity baselines: on-route validity ($+0.489$, $p=0.174$), off-route validity ($+0.455$, $p=0.536$), combined validity ($+0.464$, $p=0.433$), off-route validity + arrival ($+0.446$, $p=0.587$), and white-box linear probing ($+0.278$, $p=0.626$). On held-out synthetic DFAs, `Ours V2` achieves $\rho = +0.991$ vs. $+1.000$ for validity baselines. For ranking standard trained models alone, reporting `(on_route_validity, off_route_validity_with_arrival)` is simpler, cheaper (610 vs. 920 queries), and just as predictive.
- **Held-Out World-Model Failure Detection (Where World-Model Metrics Add Provable Value):** Every simple validity + arrival baseline is provably blind to horizon-$\ge 2$ exposure-bias collapse and three structural Myhill-Nerode failure classes (valid-move history oscillators, non-Markov policy-parity splits, state-conflating deterministic navigation), scoring only **AUROC = 0.750** overall (**0.500** on validity-blind failures, worst-case margin $\le 0.000$) and **5/8** on our named disagreement test suite. In contrast, frozen `Ours V2` ($S_{\mathrm{comb}} \cdot T_{\mathrm{comb}} \cdot C_{\mathrm{comb}} \cdot D_{\mathrm{comb}}$, 0 tuned weights, pure stdlib, deterministic) is the **only** metric achieving **AUROC = 1.000** with positive validity-blind margins across Manhattan (`+0.054`), held-out 10×10 asymmetric grid (`+0.329`), and held-out 80-node digraph (`+0.091`), passing **8/8** named disagreement tests—with exact `0.0000` instability on threshold $\epsilon$ and sample count $M$.
- **Vafa et al. (2024) 1.5B RW Compression Reconciled:** Replicating the official code's backward prefix distribution (`1..97-sp`, mean ~26) and suffix cap (`max_length=128`, mean ~67) yields **`0.483 ± 0.065`** for RW 1.5B (matching Vafa et al. Table 1's `0.50` within `0.26 SE`) and **`0.050 ± 0.028`** for SP 89M (vs. `0.10`), resolving Round 1's `1.00` discrepancy.
- **Formal Theory ([`THEORY.md`](THEORY.md)):** Proves and numerically verifies (a) goal-directed identifiability & failure of thresholded recovery, (b) quantitative rollout & prefix-coverage bounds, (c) the 4-way minimal orthogonality basis closing validity-blind failures, and (d) exact equivalence between graded Myhill-Nerode error and a Castro (2020) bisimulation metric fixed point with $\gamma^H$ contraction.

## Repository Structure

- [`REPORT.md`](REPORT.md) — Full Round-2 research report, held-out tables, paired bootstrap tests, named test suite, and figures.
- [`THEORY.md`](THEORY.md) — Formal theorems, proofs, counterexamples, and synthetic-DFA numerical verification tables.
- [`src/world_model_metric.py`](src/world_model_metric.py) — Frozen 0-free-parameter 4-pillar world-model metric (`evaluate_world_model`, conforming strictly to `scoring/interface.md`).
- [`baselines/simple_baselines.py`](baselines/simple_baselines.py), [`baselines/calibrated_wm_v1.py`](baselines/calibrated_wm_v1.py), [`baselines/vafa_metrics.py`](baselines/vafa_metrics.py) — Simple validity/arrival baselines, frozen Round-1 metric, and Vafa et al. metrics.
- [`src/reconcile_vafa_15b.py`](src/reconcile_vafa_15b.py) — 5-condition factorial reconciliation of Vafa et al. 1.5B RW & 89M SP compression.
- [`src/failure_modes.py`](src/failure_modes.py), [`src/finetune_manhattan_v2.py`](src/finetune_manhattan_v2.py), [`src/finetune_manhattan_dagger.py`](src/finetune_manhattan_dagger.py) — Held-out synthetic DFAs, unseen failure modes, and Round-2 strong 89M fine-tuning ladders.
- [`src/run_design_ablation_and_theory.py`](src/run_design_ablation_and_theory.py), [`src/eval_heldout_manhattan_shard.py`](src/eval_heldout_manhattan_shard.py), [`src/eval_heldout_synthetic_and_sweeps.py`](src/eval_heldout_synthetic_and_sweeps.py), [`src/analyze_and_plot_v2.py`](src/analyze_and_plot_v2.py) — End-to-end Round-2 evaluation, bootstrap analysis, and Okabe-Ito dual PDF/PNG figure pipeline.
- [`results/`](results/) & [`figures/`](figures/) — Frozen metric config, raw shard results, analysis summaries, and dual PDF/PNG figures (`fig1_v2`–`fig6_v2`).

## Quick Reproduction (DSI Slurm)

```bash
source .venv/bin/activate

# 1. Reconcile Vafa 1.5B RW & 89M SP compression
sbatch --chdir="$PWD" scripts/reconcile_vafa_15b.sbatch

# 2. Train Round-2 strong 89M Manhattan ladders (DetRec + DAgger + neural corrupt)
sbatch --chdir="$PWD" scripts/finetune_ladder_v2.sbatch
sbatch --chdir="$PWD" scripts/finetune_dagger.sbatch

# 3. Design-set ablation ladder & numerical theory verification
sbatch --chdir="$PWD" scripts/design_ablation_and_theory.sbatch

# 4. Held-out CPU protocol verification, synthetic DFAs, sweeps & Manhattan shards
sbatch --chdir="$PWD" scripts/named_test_suite.sbatch
sbatch --chdir="$PWD" scripts/eval_heldout_array.sbatch
sbatch --chdir="$PWD" scripts/eval_dagger_shard.sbatch

# 5. Paired bootstrap statistical analysis & dual PDF/PNG figure generation
sbatch --chdir="$PWD" scripts/run_analysis_v2.sbatch
```
