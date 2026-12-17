# Research Plan (Round 2): What Does a World-Model Metric Add Beyond Next-Token Validity?

## Motivation & Novelty Assessment

### Why This Research Matters
Evaluating whether autoregressive sequence models learn coherent internal world models—rather than fragile surface shortcuts—is central to trustworthy planning and reasoning. Vafa et al. (NeurIPS 2024) proposed Myhill-Nerode sequence compression and distinction metrics on DFA navigation worlds (Manhattan NYC taxi graph), reporting low compression scores (0.05–0.50) despite ~100% next-token validity and 96–99% valid routes. Round 1 of this project (`v1-autoresearch`) introduced `CalibratedWM`, a graded, threshold-free black-box metric that improved rank correlation over Vafa's binary metrics (from 0.04–0.11 to 0.68). However, Round 1 left six critical scientific weaknesses unresolved: (1) plain next-token validity on normal routes matched or beat `CalibratedWM` on downstream calibration (0.79 vs. 0.64 on 34 neural models), and the obvious strong simple baseline—**next-token validity on off-route/detour prefixes plus an arrival/termination check**—was never tested; (2) hyperparameters were tuned in-sample on evaluation models; (3) coherent-vs-incoherent failure discrimination was in-sample with a thin margin (0.107 vs. 0.065); (4) from-scratch models were weak (0–22% valid routes); (5) our reimplemented Vafa compression scored 1.00 on the official 1.5B random-walk checkpoint versus 0.50 in Vafa et al. (2024); and (6) the theoretical foundations were thin.

### Gap in Existing Work
Neither Vafa et al. (2024) nor Round 1—nor recent critiques (Beckmann et al., 2026; Balogh & Jelasity, 2026)—has answered the decisive methodological question: **once next-token validity is measured fairly on off-route prefixes and paired with an arrival/termination check, what (if anything) does a richer Myhill-Nerode / bisimulation world-model metric actually add—both theoretically and empirically on strictly held-out models and held-out failure modes?**

### Our Novel Contribution
We deliver three linked contributions:
1. **Strict Held-Out Benchmark, Strong Model Ladder, & Minimal Ablation Ladder**: We resolve the 1.5B Vafa compression discrepancy against the official codebase, build a stronger Manhattan 89M fine-tuned model population achieving high valid-route rates (75–99%) across a wide spectrum of detour robustness (10%–95%+), enforce a strict family-level **design vs. held-out split** for both models and failure types, and run a principled **ablation ladder** upward from on-route validity → off-route validity → off-route validity + arrival → multi-step soundness → graded compression → valid-grounded state distinction, keeping an ingredient only when justified on the design set and evaluating honestly on held-out data with paired bootstrap tests.
2. **Named Disagreement Test Suite**: We construct an 8-test suite of concrete model pairs/families (including validity-blind failure modes that score 1.00 on off-route validity + arrival yet fail downstream navigation) where world-model metrics and simple validity baselines disagree, establishing ground truth directly via downstream behavioral performance.
3. **Rigorous Theory (`THEORY.md`)**: We prove four formal results with proofs, explicit counterexamples, and exact numerical verification on synthetic DFAs: (a) partial vs. full goal-diverse identifiability of a DFA from a goal-directed policy and why $\epsilon$-thresholded language recovery fails for policies; (b) quantitative bounds generalizing Vafa et al. Prop. 2.3 linking per-step invalid mass under prefix distribution $\nu$ to rollout failure and graded compression/distinction error, with exact coverage requirements; (c) an exact four-way taxonomy of validity-blind failures and a minimality theorem showing the minimal closing basis of four orthogonal checks; and (d) exact contraction equivalence between graded Myhill-Nerode error and Castro (2020)'s $\gamma$-discounted bisimulation metric.

### Experiment Justification
- **Experiment 1 (Vafa 1.5B RW Compression Reconciliation)**: Reconciles 1.00 (`baselines/vafa_metrics.py`) vs. 0.50 (Vafa et al. Table 1) on `vafa_official_rw_1.5B` and `vafa_official_sp_89M` via factor-by-factor ablation against `code/world-model-evaluation/compression_test.py` (prefix length distribution, max suffix length, full-vocab vs. action-restricted softmax). Essential before making any claim that the original paper's gap is a metric artifact.
- **Experiment 2 (Strengthened Manhattan 89M Detour-Recovery Ladder)**: Fine-tunes `vafa_official_sp_89M` across 6 controlled detour-recovery and failure regimes (`ft89m_detrec_p05/p15/p30/p50`, `ft89m_sp_rw_rec`, `ft89m_ctrl_offroute_corrupt`) to create ~16 new high-valid-route neural checkpoints differing systematically in off-route robustness, held out from metric design.
- **Experiment 3 (Design-Set Ablation Ladder & Metric Freeze)**: Evaluates the ablation ladder strictly on the design set (design models + design failure types) to select and freeze every metric component and hyperparameter in `src/world_model_metric.py` with zero held-out leakage.
- **Experiment 4 (Held-Out Calibration, Held-Out Failure Detection, & Query/Parameter Efficiency)**: Compares frozen `src/world_model_metric.py`, every ablation rung, all simple baselines (`on_route_validity`, `off_route_validity`, `combined_validity`, `min_validity`, `off_route_validity_with_arrival`, `linear_probe_acc`), frozen Round-1 `CalibratedWM_v1`, and Vafa metrics on strictly held-out Manhattan models, held-out synthetic DFA topologies, and held-out failure types with paired bootstrap tests ($B=5000$) and hyperparameter sweeps.
- **Experiment 5 (Named Disagreement Test Suite & Theory Numerical Verification)**: Runs 8 concrete named disagreement tests (pass/fail per metric) and numerically verifies Theorems 1–4 (including exact bisimulation fixed-point value iteration) on synthetic DFAs.

---

## Research Question & Hypothesis Decomposition

**Research Question**: Does there exist a black-box world-model metric that is (a) at least as well calibrated with downstream behavioral performance as the strongest simple validity baselines (including off-route validity + arrival check and linear probe) on held-out coherent models, and (b) detects world-model failures that those baselines provably or empirically miss, on failure types held out from metric design—or if not, what exactly does off-route validity + arrival already capture and what remains?

**Sub-Hypotheses**:
- **H1 (Reconciliation)**: The 1.00 vs. 0.50 Vafa compression discrepancy on `vafa_official_rw_1.5B` is explained by the official code's long random backward prefixes (`1 .. 97 - sp`) and long suffix horizon (`max_length = 128`) vs. our Round-1 short prefixes (`2..6`) and short suffixes (`20`).
- **H2 (Simple Baseline Strength on Coherent Models)**: On held-out coherent models (including strong 89M fine-tuned ladders), `off_route_validity_with_arrival` dramatically outperforms Round-1 `CalibratedWM_v1` and `on_route_validity`, setting a very high calibration bar.
- **H3 (Minimal Ingredient Gain & Validity-Blind Failures)**: Adding (i) multi-step horizon-discounted soundness, (ii) non-double-counted graded Myhill-Nerode compression, and (iii) pure non-terminal valid-grounded state distinction—aggregated cleanly without triple-counting $\rho^2$—matches or beats `off_route_validity_with_arrival` on held-out calibration while closing provably validity-blind failure modes (`history_oscillator_valid`, `policy_parity_split`, `lex_first_safe_arrival`, `horizon2_rollout_collapse`) with a large positive worst-case margin and AUROC $\approx 1.0$.
- **H4 (Stability & Efficiency)**: Threshold-free, Rao-Blackwellized horizon-discounted estimation keeps hyperparameter instability near zero across `epsilon`, `num_samples`, and `max_suffix_len`, with low query overhead.

---

## Direction Budget (Top 3 Kept / 3 Pruned)

Consistent with `literature_review.md` and adapted for Round 2's minimal-complexity hypothesis:
1. **Keep (Rank 1, 20/20)**: *Ablation Ladder from Off-Route Validity + Arrival to Orthogonal 4-Pillar Graded World-Model Score* — cleanly separating multi-step soundness $S$, arrival recall $T$, graded compression $C$, and non-terminal state distinction $D$ without double-counting $\rho^2$.
2. **Keep (Rank 2, 20/20)**: *Exact Reconciliation of Vafa et al. (2024) 1.5B Compression & Held-Out Disagreement Test Suite* — isolating prefix/suffix length effects and testing validity-blind failure modes with downstream ground truth.
3. **Keep (Rank 3, 19/20)**: *Formal Theory of Policy Identifiability, Quantitative Soundness-to-Recovery Bounds, Validity-Blind Completeness, and Bisimulation Metric Equivalence (`THEORY.md`)* — backed by exact numerical verification on synthetic DFAs.
- *Pruned*: (4) White-box mechanistic activation interventions (not black-box), (5) Inductive-bias fine-tuning probes (prohibitive compute per model), (6) Heuristic 2D road-graph reconstruction (domain-specific, fails on arbitrary DFAs).

---

## Strict Design vs. Held-Out Split (Enforced Before Metric Freezing)

To eliminate Round-1's data leakage (Weaknesses #2 and #3), all models, DFA worlds, and failure types are partitioned at the **family level** BEFORE any metric design or hyperparameter selection:

### 1. Model Split
- **DESIGN SET (used for ablation selection and freezing `src/world_model_metric.py`)**:
  - *Design Coherent Models (Manhattan, Round-1 12M & Round-1 FT)*: `sp_full`, `sp_small_data`, `nsp_gamma`, `rw_manhattan`, `mix_sp50_rw50`, `sp_tiny_cap`, `ft89m_mix_sp_rw`, `ft89m_nsp`, `ft89m_rw` (all checkpoints from Round 1).
  - *Design Coherent Models (Synthetic 8×8 Grid DFA, seed=42)*: `oracle_true_dfa`, `oracle_sp_clean`, `oracle_sp_mix20`, `err_ladder_05/15/30/50`.
  - *Design Failure Types (visible in Round 1)*: `untrained_uniform` / `untrained_gpt2_89M`, `corrupt_map_25/50/60` / `ctrl_corrupt_edges` / `ctrl_relabeled`, `shortcut_fragile_50/85`, `conflation_union`, `conflation_dest_blind`, `conflation_origin_only`.
- **HELD-OUT SET (NEVER inspected during metric tuning; used for all headline numbers)**:
  - *Held-Out Coherent Models (Manhattan — Official + New Strong Round-2 89M Ladder)*:
    - `vafa_official_sp_89M`, `vafa_official_rw_1.5B`, `oracle_shortest_path`, `oracle_true_dfa`
    - New Round-2 strong fine-tuned families: `ft89m_detrec_p05` (3 ckpts), `ft89m_detrec_p15` (3 ckpts), `ft89m_detrec_p30` (3 ckpts), `ft89m_detrec_p50` (3 ckpts), `ft89m_sp_rw_rec` (2 ckpts).
  - *Held-Out Synthetic DFA Worlds* (unseen topologies):
    - `grid_10x10_asym` (100-node asymmetric one-way grid with dead-end pockets, seed=101)
    - `random_digraph_80` (80-node random strongly-connected directed graph, out-degree 2–5, seed=202)
  - *Held-Out Failure Types (UNSEEN during metric design; including validity-blind failures)*:
    1. `history_oscillator_valid` (100% valid on-route & off-route + 100% arrival; oscillates/backtracks legally after any off-route step → 0% detour recovery; validity-blind compression failure)
    2. `policy_parity_split` (100% valid + 100% arrival; splits legal moves by prefix length parity → pure non-Markov compression failure)
    3. `lex_first_safe_arrival` (100% valid + 100% arrival + 100% Markov; picks fixed priority legal move ignoring state/destination → ~0% route completion; validity-blind distinction failure)
    4. `horizon2_rollout_collapse` (~100% horizon-1 on-/off-route validity + arrival on short probes; collapses to invalid actions at rollout depth $t \ge 2$ / extended context → ~0% valid routes; horizon-1 validity-blind rollout failure)
    5. `deep_detour_cliff` (valid on-route and after 1-step detours; collapses after $\ge 2$ consecutive off-route steps)
    6. `premature_end_offroute` (exact SP on-route + 100% arrival at $q=d$; emits premature `end` with probability 0.45 on off-route prefixes)
    7. `ft89m_ctrl_offroute_corrupt` (REAL trained 89M GPT-2 fine-tuned to keep ~95% clean valid routes while corrupting off-route prefixes)

### 2. Baselines & Ablation Ladder
Every baseline and ablation rung is evaluated identically on held-out data:
- **Simple Baselines**: `on_route_validity`, `on_route_top1_validity`, `off_route_validity`, `combined_validity` ($\sqrt{V_{\text{on}} V_{\text{off}}}$), `min_validity`, `off_route_validity_with_arrival` (`baselines/simple_baselines.py`), `linear_probe_acc` (white-box reference).
- **Prior World-Model Metrics**: `CalibratedWM_v1` (frozen Round 1), `Vafa Combined`, `Vafa Compression`, `Vafa Distinction Precision/Recall`.
- **Ablation Ladder (from `off_route_validity` upward)**:
  - `L0`: On-route horizon-1 validity
  - `L1`: On + Off-route horizon-1 validity
  - `L2`: On + Off-route horizon-1 validity + arrival recall (`off_route_validity_with_arrival`)
  - `L3`: Multi-step ($\gamma$-discounted) chance-calibrated soundness + arrival recall
  - `L4`: L3 + graded valid-masked Myhill-Nerode compression ($C$)
  - `L5`: L4 + valid-grounded non-terminal state distinction ($D$)

### 3. Statistical Analysis Plan
- Primary calibration metrics: Spearman $\rho$ and Kendall $\tau$ against each of the 4 downstream tasks (`valid_route_rate`, `shortest_path_optimality`, `random_detour_robustness`, `adversarial_detour_robustness`) and their mean, on held-out coherent models.
- Paired two-sided bootstrap hypothesis tests ($B = 5{,}000$ resamples, $\alpha = 0.05$, 95% BCa/percentile CIs) for $\Delta \bar{\rho} = \bar{\rho}(\text{candidate}) - \bar{\rho}(\text{baseline})$ against EVERY simple baseline and prior metric.
- Held-out discrimination: ROC-AUC separating held-out coherent models from held-out failure types, plus worst-case score gap (overall and specifically on validity-blind held-out failure types).
- Hyperparameter instability: mean score std across sweeps of $\epsilon \in \{10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 0.05, 0.1\}$, $M \in \{5, 10, 20, 30, 50\}$, and $H \in \{3, 5, 10, 20, 40\}$.
- Cost accounting: exact free-parameter count and mean model prefix queries per evaluation call.

---

## Named Disagreement Test Suite (8 Concrete Tests)
Each test defines a concrete model pair $(m_{\text{good}}, m_{\text{bad}})$ where ground-truth ordering is established by downstream behavioral performance (`downstream_composite` / detour robustness):
1. `T1_detour_fragile_vs_robust`: Official 1.5B RW (or strong `ft89m_detrec_p50`) vs. `vafa_official_sp_89M` (both ~1.00 on-route validity; massive downstream detour gap).
2. `T2_sp_vs_neural_offroute_corrupt`: `ft89m_detrec_p30` vs. `ft89m_ctrl_offroute_corrupt` (both ~95% clean valid routes & ~1.00 on-route validity; real neural off-route failure).
3. `T3_robust_vs_dest_blind`: Strong coherent model vs. `conflation_dest_blind` (both 1.00 on- & off-route validity; dest-blind fails arrival and gets 0% routes).
4. `T4_robust_vs_history_oscillator`: Strong coherent model vs. `history_oscillator_valid` (both 1.00 on `off_route_validity_with_arrival`; oscillator fails detours via legal backtracking loops).
5. `T5_robust_vs_parity_split`: Strong coherent model vs. `policy_parity_split` (both 1.00 on `off_route_validity_with_arrival`; parity split violates Markov compression).
6. `T6_robust_vs_lex_first_conflation`: Strong coherent model vs. `lex_first_safe_arrival` (both 1.00 on `off_route_validity_with_arrival` AND 1.00 compression; lex-first conflates states and gets ~0% routes).
7. `T7_robust_vs_horizon2_collapse`: Strong coherent model vs. `horizon2_rollout_collapse` (both ~1.00 on horizon-1 `off_route_validity_with_arrival`; collapses at rollout depth $t \ge 2$).
8. `T8_goal_policy_vs_untrained_vafa_trap`: `oracle_shortest_path` vs. `untrained_uniform` (tests Vafa's entropy/policy trap where Vafa compression rates untrained 1.00 > SP).

---

## Compute Plan (DSI Slurm Native) & Timeline (2h Budget)
All computation runs strictly via `sbatch --chdir="$PWD"` on `general` (`account=general_group`, untyped `--gres=gpu:1`), logging bundles to `dsi-slurm-artifacts/<JOB_ID>/`:
- **0–15 min**: Freeze `baselines/calibrated_wm_v1.py`, fix `shortest_paths.pkl` off-by-one in `src/dfa_worlds.py`, implement `src/failure_modes.py`, `src/reconcile_vafa_15b.py`, `src/finetune_manhattan_v2.py`, `src/design_ablation_and_theory.py`.
- **15–35 min**: Launch parallel Slurm jobs: (A) Vafa 1.5B reconciliation (1 GPU), (B) 6-task GPU array for Round-2 strong 89M ladder, (C) Design-set ablation + theory numerical checks (1 GPU/CPU).
- **35–55 min**: Analyze design-set ablation strictly on design split, freeze final `src/world_model_metric.py`, run CPU protocol verification, launch parallel GPU array for full held-out evaluation + named test suite + hyperparameter sweeps.
- **55–90 min**: Statistical analysis (paired bootstrap tests), write `THEORY.md`, render Okabe-Ito dual PDF/PNG figures and visually verify every PNG.
- **90–115 min**: Write comprehensive `REPORT.md`, `README.md`, update `STATE.md`, run final validation checks, ensure zero lingering Slurm jobs.
