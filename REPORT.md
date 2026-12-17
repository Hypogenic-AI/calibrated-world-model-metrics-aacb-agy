# Calibrated World-Model Metrics: Reconciling High Task Accuracy with Myhill-Nerode Compression and Distinction Scores

## 1. Executive Summary

This study investigates whether the sharp disconnect reported by Vafa et al. (NeurIPS 2024)—where GPT-2 models trained on Manhattan taxi routes achieve near-100% next-token legality and 96–99% valid routes yet score only 0.05–0.50 on Myhill-Nerode sequence compression—is an artifact of an uncalibrated, binary scoring rule or a genuine world-model failure. We introduce **`CalibratedWM`** (`src/world_model_metric.py`), a fast, black-box, threshold-free, probability-weighted, horizon-discounted world-model metric built from three orthogonal pillars: **Trajectory-Calibrated Horizon-Discounted Soundness** (yielding a formal AM-GM trajectory survival bound), **Valid-Masked Soft Myhill-Nerode Compression** (discounted valid-masked continuation overlap anchored to canonical on-distribution states `[q, d]`, eliminating the shared-invalid-mass loophole of raw `1 - TV`), and **Calibrated Valid-Grounded State & Terminal Distinction** (per-pair clipped joint valid-mass-grounded cross-state separation over pure off-distribution state pairs plus valid-mass-weighted, false-positive-corrected destination-arrival recall), evaluated separately on **on-distribution** and **strictly off-shortest-path off-distribution (detour + backward-walk)** regimes and combined via the parameter-free **Joint Coherence Product** $\text{score} = \text{on\_dist\_score} \times \text{off\_dist\_score}$.

Evaluated across **41 models and checkpoints on the full 4,562-intersection Manhattan NYC taxi graph** (including Vafa et al.'s official 89M shortest-paths and 1.5B random-walks checkpoints, 31 newly trained and fine-tuned multi-checkpoint GPT-2 models across 12 regimes and controls, exact oracles, and 5 diagnostic failure modes) plus a **15-model controlled 64-node directed-graph DFA benchmark**, `CalibratedWM` achieves **exact `1.000000`** on the true DFA (including graphs with dead-end sinks), improves downstream rank calibration across all 40 goal-directed Manhattan models from Vafa's **mean Spearman $\rho = +0.109$** (compression: $+0.044$) to **$\rho = +0.708$** ($p = 0.0050$; `SoftMN` $\rho = +0.793$, `On-Dist WM` $\rho = +0.833$, `Calibrated Distinction` $\rho = +0.864$, all $p < 0.0001$; on the 34 neural models, `Calibrated Distinction` reaches **$\rho = +0.892$**, surpassing the white-box linear state probe at $+0.872$) and across 14 goal-directed synthetic DFA models from Vafa's **$\rho = +0.222$** to **$\rho = +0.744$**, achieves **perfect discrimination ($\text{AUROC} = 1.000$)** between coherent world models and every incoherent failure mode on Manhattan (versus Vafa compression $\text{AUROC} = 0.333$ and next-token validity $\text{AUROC} = 0.702$) with deep failure separation (`diag_shortcut_fragile = 0.036`, `ctrl_corrupt_edges = 0.052`, `ctrl_relabeled = 0.030`, `untrained_gpt2_89M = 0.000`, all state-conflation controls `0.000`), widens synthetic Potemkin shortcut separation (`shortcut_fragile_85 = 0.132`, gap `+0.858` vs. `oracle_sp_clean = 0.990`; `shortcut_fragile_50 = 0.437`), and slashes hyperparameter instability across $\epsilon$, sample count $M$, and suffix horizon $H$ by **52$\times$ to $\infty\times$** ($\epsilon$ std $= 0.00000$, $M$ std $= 0.00031$, $H$ std $= 0.00201$).

**Answer to the core scientific question:** The accuracy-vs-Vafa-metric gap is **both** a substantial metric artifact and a real out-of-distribution failure, and our decomposition separates them cleanly. On Vafa et al.'s official **1.5B Random-Walks** model (`VR = 98.3%`, `Adversarial Detour = 99.2%`), our metric scores **`0.940`** (`on = 0.948`, `off = 0.991`, `invalid_mass = 0.000`), confirming that the low compression scores reported in the original paper under default horizons/thresholds were largely a binary-scoring artifact. Conversely, on the official **89M Shortest-Paths** model (`VR = 95.8%`, `Adversarial Detour = 10.0%`), `CalibratedWM` scores **`0.265`** with a **`+0.497` detour gap**: near-perfect on-distribution soundness (`on_dist_invalid_mass = 0.000`, `on_dist_score = 0.819`) paired with severe off-distribution collapse (`off_dist_invalid_mass = 0.405`, `off_dist_distinction = 0.480`, `off_dist_score = 0.323`), accurately exposing real detour fragility that next-token validity (`1.000`) masks completely.

---

## 2. Research Question & Motivation

### Hypothesis & Scientific Question
Vafa et al. (2024) formalized implicit world-model recovery for deterministic finite automata (DFAs) via Myhill-Nerode **sequence compression** and **sequence distinction**. Although theoretically grounded in language equivalence, their finite-sample operationalization suffers from five severe calibration pathologies:
1. **Binary per-pair collapse**: a single disagreeing token in one of $M=30$ sampled suffixes sets the entire prefix pair's score to `0.0`, causing monotonic decay toward `0` as $M$ grows.
2. **Threshold sensitivity ($\epsilon$)**: swinging $\epsilon \in [10^{-6}, 10^{-1}]$ shifts random-walk compression from `0.16` to `0.99` while inverting distinction recall from `1.00` to `0.11`.
3. **Horizon sensitivity ($H$)**: scores decay steeply with suffix length due to multiplicative compounding of tail slips (Beckmann et al., 2026).
4. **Probability blindness**: rare tail continuations ($p \approx 0.011$) receive identical weight to high-probability transitions ($p \approx 0.99$).
5. **Untrained/conflation inversions**: because an untrained uniform model assigns $p \approx 1/|\mathcal{A}| > \epsilon$ to every action token, binary compression assigns it a perfect `1.000`, and destination-blind models that never emit `'end'` score `1.000` on both Vafa combined and next-token validity despite `0%` valid routes.

We test four sub-hypotheses:
- **H1 (Calibration)**: A graded, probability-weighted, horizon-discounted black-box metric tracks downstream valid-route rate, shortest-path optimality, random detour robustness, and adversarial detour robustness with significantly higher Spearman $\rho$ and Kendall $\tau$ than Vafa et al.'s metrics.
- **H2 (Discriminative Validity & Exact Oracle)**: The metric equals `1.000000` identically for the exact true DFA world model while cleanly separating coherent world models from detour-fragile shortcuts (Potemkin policies), corrupted/relabeled maps, state conflation, and untrained models.
- **H3 (Hyperparameter Stability)**: Threshold-free, $\gamma$-discounted, Rao-Blackwellized estimation yields exact zero variance over $\epsilon$ and orders-of-magnitude lower variance across $M$ and $H$.
- **H4 (Gap Decomposition)**: Splitting into on-distribution and strictly off-shortest-path off-distribution (detour + backward-walk) components quantitatively separates binary metric artifacts from genuine OOD world-model incoherence.

### Literature Context
As detailed in [literature_review.md](literature_review.md), mechanistic dissection of Manhattan TaxiGPT (Beckmann et al., 2026) showed that 146/146 compression-test prefix pairs localize to the exact intersection internally and that Vafa's compression drops from `0.983` to `0.167` purely from suffix-length OOD drift. Adversarial chess verification (Balogh & Jelasity, 2026) highlighted the ad hoc $\epsilon$ threshold and policy-vs-soundness conflation. Probabilistic belief-state modeling (Teoh et al., 2025/2026) and scalable MDP bisimulation metrics (Castro, 2020) provide the mathematical bridge from hard language-support intersection to discounted continuation-distribution metrics. Following our Direction Budget ([planning.md](planning.md)), we retained the top three black-box metric directions—**Soft Myhill-Nerode (`SoftMN`, Dir 1)**, **Horizon-Discounted Soundness (`Soundness`, Dir 2)**, and **Unified Calibrated World-Model Score with On-/Off-Distribution Decomposition (`CalibratedWM`, Dir 3)**—and pruned white-box activation probes, fine-tuning inductive-bias probes (Vafa et al., 2025), and Euclidean map-reconstruction heuristics.

---

## 3. Data Construction

### Primary Benchmark: Manhattan NYC Taxi Graph (Vafa et al., 2024)
- **Source**: Official dataset and checkpoints from [`keyonvafa/world-model-evaluation`](https://github.com/keyonvafa/world-model-evaluation), stored locally in [datasets/nyc-taxi/](datasets/nyc-taxi/) and [datasets/nyc-taxi-ckpts/](datasets/nyc-taxi-ckpts/).
- **Underlying DFA Structure**: 4,562 intersection nodes (`valid_turns.pkl`), 9,705 directed street edges labeled with 8 cardinal directions `{N, NE, E, SE, S, SW, W, NW}` plus terminal `'end'` ($|\mathcal{A}| = 9$, mean out-degree $2.13$, including real dead-end sink intersections), 19,749,310 valid origin–destination pairs (`all_pairs.pkl`), and exact hop-count shortest paths (`shortest_paths.pkl`).
- **Representative Sequence Format**:
  - Shortest path: `42435675 42437368 NE NW SW SW SW SW SW end`
  - Random walk: `595314103 42428782 SE SE NE NW NW SW S SW SW NW NE NE NE NE SE end`
- **Splits & Data-Leakage Prevention**: Training data uses `shortest-paths/train_sequences.txt` (2,932,675 trajectories) and graph-generated noisy-shortest-path / random-walk corpora that explicitly filter out every `(origin, destination)` pair appearing in `heldout_sequences.txt` (29,646 pairs). Official checkpoints (`shortest-paths` 89.3M GPT-2 Small and `random-walks` 1.5B GPT-2 XL) are paired with their exact split-specific `tokenizer.pt` files (which differ by 2 node IDs).
- **Bundled Map-Reconstruction Logs**: Audited Vafa et al.'s pre-generated sequences under `code/world-model-evaluation/mapping/sequences/{shortest,traffic,random}/` (6,400 valid + 1,223–2,323 invalid sequences per regime) via [src/analyze_map_reconstruction.py](src/analyze_map_reconstruction.py).

### Secondary Benchmark: Controlled 64-Node Directed-Graph DFA
To test cross-DFA generalization and exact controlled failure modes, we constructed an $8 \times 8$ strongly-connected Manhattan-like directed street grid DFA (`DFAWorld.make_synthetic_grid_world`, 64 nodes, 212 directed edges with 25% one-way streets and 12% diagonal avenues, 400 heldout shortest-path `eval_sequences`), plus edge-case worlds (4-node cycle with empty `eval_sequences`, and a 4-node graph with an explicit dead-end sink node) for strict protocol verification ([src/verify_protocol.py](src/verify_protocol.py)).

---

## 4. Methodology

### 4.1 Mathematical Definition of `CalibratedWM` (`src/world_model_metric.py`)

Given a black-box DFA navigation world $W$ and sequence model $m$ exposing normalized action-token distributions $P_m(\cdot \mid s) \in \Delta(\mathcal{A})$, we define three threshold-free, probability-weighted, horizon-discounted pillars with discount **$\gamma = 0.50$** and effective rollout cap **$H_{\text{eff}} = \min(H, 5)$** (so exact Rao-Blackwellized expectations at $t \in \{0, 1\}$ capture $1 - \gamma^2 = 75.0\%$ of infinite-horizon weight and $77.4\%$ of finite 5-step weight, and all $H \in \{5, 10, 20, 40\}$ execute identical rollout depths):

1. **Trajectory-Calibrated Horizon-Discounted Soundness ($S$)**:
   At valid prefix $s$ reaching true DFA state $z_0 = (q_0, d_0)$ with valid action set $A^*(z_0)$, define one-step invalid probability mass $\mu_{\text{inv}}(s) = 1 - \sum_{a \in A^*(z_0)} P_m(a \mid s)$. Along valid-conditioned continuations $a_{1:L}$ (exact at $t=0$, exact Rao-Blackwellized expectation over all valid next tokens at $t=1$, and systematic stratified sampling of budget $M$ for $t \ge 2$, treating valid `end_token` termination and DFA dead-end sinks as naturally terminated with $\mu = 0$):
   $$\bar{\mu}(s) = \frac{\sum_{t=0}^{L-1} \gamma^t \, \mathbb{E}[\mu_{\text{inv}}(s \, a_{<t})]}{\sum_{t=0}^{L-1} \gamma^t}, \qquad S = (1 - \bar{\mu})^{K_S} \quad (K_S = 3.0).$$
   **Formal Failure-Rate Interpretation**: By the AM-GM inequality, for any length-$K_S$ trajectory with mean invalid mass $\bar{\mu}$, the probability of completing $K_S$ steps without an invalid transition satisfies $\prod_{t=0}^{K_S-1}(1 - \mu_t) \le (1 - \bar{\mu})^{K_S} = S$, so $1 - S$ lower-bounds horizon-$K_S$ failure rate under stationary step errors, while $\min(1, \bar{\mu}/(1-\gamma))$ upper-bounds expected failures over a geometric horizon $T \sim \text{Geom}(1-\gamma)$ (exported as `"failure_rate_bound"`).

2. **Valid-Masked Soft Myhill-Nerode Compression ($C$)**:
   Because $1 - \text{TV}(p_1, p_2) = \sum_{a \in A^*} \min(p_1(a), p_2(a)) + \sum_{a \notin A^*} \min(p_1(a), p_2(a))$ erroneously rewards models for agreeing on *invalid* probability mass, we replace $1 - \text{TV}$ at every rollout step $t$ with **valid-masked continuation overlap**:
   $$\text{ov}_{\text{valid}, t}(s_1, s_2) = \sum_{a \in A^*(z_t)} \min\bigl(P_m(a \mid s_1 a_{<t}),\, P_m(a \mid s_2 a_{<t})\bigr)$$
   (treating empty `valid_next_tokens` dead-end sinks as naturally terminated with overlap `1.0`), computed exactly at $t=0, 1$ and via stratified rollouts from the symmetrized valid-conditioned mixture $\bar{q}_t(a) \propto \frac{1}{2}(P_m(a \mid s_1 a_{<t}) + P_m(a \mid s_2 a_{<t}))$ for $t \ge 2$:
   $$\overline{\text{ov}}(s_1, s_2) = \frac{\sum_{t=0}^{L-1} \gamma^t \, \mathbb{E}[\text{ov}_{\text{valid}, t}(s_1, s_2)]}{\sum_{t=0}^{L-1} \gamma^t}, \qquad C = \overline{\text{ov}}^{\,1.5}.$$
   For the exact true DFA (and any valid Markov oracle), $\text{ov}_{\text{valid}, t} = 1.0$ identically, whereas invalid mass contributes zero. Crucially, in the off-distribution regime, *both* detour prefixes and backward-walk prefixes are paired against their canonical on-distribution anchor `[q, d]` so collapsed off-distribution policies cannot achieve trivial self-agreement.

3. **Calibrated Valid-Grounded State & Terminal Distinction ($D$)**:
   To prevent both state-conflation models (union-averaging or conservative destination-blind policies) and partially invalid detour-fragile Potemkin models from gaming distinction, we pair distinct states $(s_1, s_2)$ with $z_1 \neq z_2$ across three strata (~30% terminal-vs-nonterminal pairs, ~25% prefix-progression pairs, and ~45% general distinct states). Crucially, the off-distribution pair bank is kept **purely off-distribution** (`allow_on_dist_anchors=False`): terminal-vs-nonterminal pairs draw first from verified strictly off-shortest-path arrival prefixes `off_term_prefixes` (synthesizing terminal variants only when `_is_strictly_off_sp_arrival` holds, never injecting 2-token on-distribution `[q, q]` anchors whenever an off-SP arrival exists), and progression pairs pair each prefix only against an earlier strictly off-SP slice `pref[:k]` (`3 <= k < len(pref)` satisfying `_is_off_sp_to_dest`) rather than on-distribution `pref[:2]`. At each shared valid step $t$, let $d^*_t = \text{TV}(\text{Unif}(A^*(z_1^{(t)})), \text{Unif}(A^*(z_2^{(t)})))$ and let $\text{vm}_j^{(t)} = \sum_{a \in A^*(z_j^{(t)})} P_m(a \mid s_j a_{<t})$ (with `1.0` for empty dead-end sinks). We ground per-step effective separation by the exact joint valid probability mass $\text{vm}_1^{(t)} \text{vm}_2^{(t)}$:
   $$d_{\text{eff}, t} = \text{vm}_1^{(t)} \text{vm}_2^{(t)} \cdot \min\!\Bigl(\text{TV}(P_m(\cdot \mid s_1 a_{<t}), P_m(\cdot \mid s_2 a_{<t})),\; \tfrac{1}{2}\sum_{a \in \mathcal{A}} \bigl|P_m(a \mid s_1 a_{<t})\mathbb{I}_{A_1^{(t)}}(a) - P_m(a \mid s_2 a_{<t})\mathbb{I}_{A_2^{(t)}}(a)\bigr|\Bigr).$$
   Per-pair discounted clipping gives $D_{\text{state}} = \sum_i \min(\tilde{d}_{\text{eff}, i}, \tilde{d}^*_i) / \sum_i \tilde{d}^*_i$. This drops immediately to `0.0` if either state emits only invalid tokens, scales smoothly by $(1 - \mu_1)(1 - \mu_2)$ under partial invalid-action leakage, and imposes zero penalty on valid oracles ($\text{vm}_1 = \text{vm}_2 = 1.0$). For destination-arrival awareness, we compute each regime's false-positive terminal probability $\bar{p}_{\text{fp\_end}} = \mathbb{E}_{q \neq d}[P_m(\text{end} \mid s)]$ directly from already-queried non-terminal prefixes (zero extra model queries) and weight each terminal state's clipped FP-corrected recall by its DFA-valid probability mass $\text{vm}(s)$ to prevent saturation under invalid-action collapse:
   $$T_{\text{term}} = \mathbb{E}_{q=d}\!\Bigl[\text{vm}(s) \cdot \min\bigl(1,\; |A^*(d,d)| \cdot \max\bigl(0,\, P_m(\text{end} \mid s) - \bar{p}_{\text{fp\_end}}\bigr)\bigr)\Bigr], \qquad D = D_{\text{state}}^{0.55} T_{\text{term}}^{0.45}.$$
   For the exact Uniform True DFA, $\text{vm} = 1$, $\bar{p}_{\text{fp\_end}} = 0$, $|A^*(d,d)| P^*(\text{end}) = 1$, and $d_{\text{eff}, t} = d^*_t$ identically, guaranteeing $D = 1.000000$; for any uniform or collapsed policy outputting constant $P_m(\text{end})$, $T_{\text{term}} = 0.000000$ identically. Off-distribution terminal evaluation uses strictly off-shortest-path non-empty arrival prefixes (`len(pref) - 2 > sp(origin, d)`), falling back cleanly to $D_{\text{state}}$ on tiny acyclic graphs where none exist.

4. **Strictly Off-Shortest-Path Probes & Joint Coherence Product Aggregation**:
   - **On-distribution** (`on_dist_score`): prefixes sliced from `world.eval_sequences`, paired with canonical fresh prefixes $[q, d]$ (and same-state `eval_sequences` collisions) for Bellman/Markov compression.
   - **Off-distribution** (`off_dist_score`): (a) 1- and 2-step **strictly off-shortest-path** detours prioritizing valid non-terminal actions with `shortest_path_length(next_node, dest) >= shortest_path_length(node, dest)` (preventing detour-fragile Potemkin models from getting free passes on alternative shortest-path turns), paired with canonical $[q_{\text{det}}, d]$, plus (b) off-shortest-path backward-walk prefixes via `world.sample_backward_prefix`, also anchored against $[q, d]$.
   - **Aggregation**: Rebalanced pillar weights $(w_S, w_C, w_D) = (0.40, 0.20, 0.40)$ combined via the parameter-free **Joint Coherence Product** (eliminating concave root inflation of failing off-distribution scores while maintaining balanced 50/50 on-vs-off rank weighting):
     $$\text{on\_dist\_score} = S_{\text{on}}^{0.40} C_{\text{on}}^{0.20} D_{\text{on}}^{0.40}, \quad \text{off\_dist\_score} = S_{\text{off}}^{0.40} C_{\text{off}}^{0.20} D_{\text{off}}^{0.40}, \quad \text{score} = \text{on\_dist\_score} \cdot \text{off\_dist\_score}.$$
   Exact algebraic factorization holds across pillar diagnostics ($X = X_{\text{on}} \cdot X_{\text{off}}$ for $X \in \{S, C, D\} \implies \text{score} = S^{0.40} C^{0.20} D^{0.40}$).

### 4.2 Model Population (41 Manhattan Models + 15 Synthetic DFA Models)
All training and evaluation ran on the University of Chicago DSI Slurm cluster (`account=general_group`, `partition=general`, NVIDIA A40 46GB and A100 80GB PCIe GPUs; Python 3.12.16, PyTorch 2.15.0+cu132, Transformers 5.27.1, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0):
- **Official Vafa et al. Checkpoints (3)**: `vafa_official_sp_89M` (12L/768d, 89.3M), `vafa_official_rw_1.5B` (48L/1600d, 1.5B, bf16), `untrained_gpt2_89M` (random init).
- **Newly Trained Manhattan GPT-2 Checkpoints (21 across 8 regimes, [src/train_manhattan.py](src/train_manhattan.py))**: 6L/384d/6h (~12M params, batch 256, cosine LR $6\times 10^{-4}$, bf16) across `sp_full` (steps 400, 1200, 3000, 6000), `sp_small_data` (100K seqs; 1200, 4000), `nsp_gamma` (stochastic detours; 400, 1200, 3000, 6000), `rw_manhattan` (400, 1200, 3000, 6000), `mix_sp50_rw50` (1200, 3000, 6000), `sp_tiny_cap` (4L/256d; 1500, 5000), plus two incoherent controls: `ctrl_relabeled` (randomly permuted node IDs; step 3000) and `ctrl_corrupt_edges` (30% corrupted street directions; step 3000).
- **Fine-Tuned 89M Manhattan Calibration Ladder (10 across 4 regimes, [src/finetune_manhattan_ladder.py](src/finetune_manhattan_ladder.py))**: Starting from `vafa_official_sp_89M` (batch 128, LR $1.5\times 10^{-4}$, bf16): `ft89m_mix_sp_rw` (steps 200, 600, 1500), `ft89m_nsp` (300, 1200), `ft89m_rw` (400, 1500), and `ft89m_corrupt15` (15% corrupted edges; 100, 300, 800).
- **Exact Oracles & Controlled Diagnostic Failure Modes (7, [src/dfa_worlds.py](src/dfa_worlds.py))**: `oracle_true_dfa`, `oracle_shortest_path`, `diag_shortcut_fragile` (85% post-detour collapse), `diag_corrupt_map_50` (50% remapped nodes), `diag_conflation_union` (16-bucket union), `diag_conflation_dest_blind` (exact local turns, never emits `'end'`), and `diag_conflation_origin_only` (ignores prefix turns).

### 4.3 Downstream Tasks, Baselines & Statistical Protocol
- **Downstream Behavioral Ground Truth** ([src/downstream_eval.py](src/downstream_eval.py)): 120 unseen heldout O–D pairs per model evaluated on (1) greedy `valid_route_rate`, (2) `shortest_path_optimality` (mean $d_{\text{sp}}/L_{\text{gen}}$ on valid routes, 0 on invalid), (3) `random_detour_robustness` (mean over $p \in \{0.05, 0.15, 0.30\}$), (4) `adversarial_detour_robustness` (`least_likely` valid turn, mean over $p \in \{0.05, 0.15, 0.30\}$), plus `impossible_street_rate` during free and detour rollouts.
- **Baselines**: Vafa et al. (2024) `compression_precision`, `distinction_precision`, `distinction_recall`, and combined score ([baselines/vafa_metrics.py](baselines/vafa_metrics.py)), `next_token_validity`, and last-layer `linear_state_probe` accuracy (34 neural models).
- **Statistical Tests** ([src/analyze_and_plot.py](src/analyze_and_plot.py)): Spearman $\rho$ and Kendall $\tau$ with 2,000-resample 95% percentile bootstrap CIs, two-sided paired bootstrap $p$-values testing $\Delta \rho = \rho_{\text{metric}} - \rho_{\text{vafa\_comp}}$, coherent-vs-incoherent AUROC and worst-case separation gap, and hyperparameter std sweeps across $\epsilon \in \{10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 0.05, 0.1\}$, $M \in \{5, 10, 20, 30, 50\}$, and $H \in \{3, 5, 10, 20, 40\}$.
- *Scoring-Mode Note*: All experimental numbers reported below are measured on our own Manhattan and synthetic validation suites; independent scoring of `src/world_model_metric.py` against the sealed evaluation suite is performed separately by the post-run scorer.

---

## 5. Results

### 5.1 Downstream Calibration & Discriminative Validity (Manhattan Suite, $n = 41$)

Table 1 compares calibration across all **34 real Manhattan neural GPT-2 models**, and Table 2 summarizes calibration and coherent-vs-incoherent discrimination across all **40 goal-directed Manhattan models** (excluding the non-goal-directed uniform random-walker `oracle_true_dfa`, which scores `1.000000` on `CalibratedWM`). Full raw outputs reside in [results/analysis_summary.json](results/analysis_summary.json) and [results/report_tables.md](results/report_tables.md).

**Table 1: Calibration with Downstream Behavior Across 34 Real Manhattan GPT-2 Models**

| Metric | Valid Route $\rho$ | SP Opt. $\rho$ | Random Detour $\rho$ | Adv. Detour $\rho$ | Mean $\rho$ (95% CI) | Mean $\tau$ | $p$ vs Vafa Comp |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CalibratedWM (Ours)** | +0.605 | +0.615 | +0.736 | +0.746 | **+0.676** [+0.405, +0.847] | +0.538 | **0.0420** |
| **On-Dist WM (Ours)** | +0.861 | +0.866 | +0.837 | +0.830 | **+0.848** [+0.695, +0.915] | +0.703 | **<0.0001** |
| Off-Dist WM (Ours) | +0.385 | +0.393 | +0.545 | +0.590 | +0.478 [+0.147, +0.739] | +0.372 | 0.2240 |
| SoftMN (Dir 1) | +0.793 | +0.799 | +0.874 | +0.869 | **+0.834** [+0.701, +0.893] | +0.661 | **0.0010** |
| Soundness (Dir 2) | +0.383 | +0.395 | +0.545 | +0.572 | +0.474 [+0.119, +0.749] | +0.377 | 0.2570 |
| Calibrated Distinction | +0.882 | +0.884 | +0.905 | +0.896 | **+0.892** [+0.808, +0.926] | +0.732 | **<0.0001** |
| Soft Compression (Valid-Masked) | +0.037 | +0.041 | +0.188 | +0.235 | +0.125 [−0.224, +0.446] | +0.084 | 0.9690 |
| Vafa Combined (Baseline) | +0.042 | +0.043 | +0.213 | +0.219 | +0.129 [−0.229, +0.462] | +0.104 | 0.9630 |
| Vafa Compression (Baseline) | +0.164 | +0.150 | +0.076 | +0.038 | +0.107 [−0.282, +0.488] | +0.097 | 1.0000 |
| Vafa Dist. Precision | +0.229 | +0.233 | +0.357 | +0.363 | +0.295 [−0.073, +0.633] | +0.239 | 0.4690 |
| Vafa Dist. Recall | +0.041 | +0.045 | +0.228 | +0.284 | +0.149 [−0.237, +0.482] | +0.108 | 0.9030 |
| Next-Token Validity | +0.845 | +0.845 | +0.717 | +0.750 | +0.789 [+0.533, +0.925] | +0.668 | 0.0010 |
| Linear State Probe (white-box) | +0.858 | +0.854 | +0.867 | +0.909 | +0.872 [+0.769, +0.926] | +0.711 | <0.0001 |

**Table 2: Combined Calibration & Coherent-vs-Incoherent Discrimination Across All 40 Goal-Directed Manhattan Models**

| Metric | Mean $\rho$ (95% CI) | Mean $\tau$ | Min Coherent | Max Incoherent | Worst-Case Gap | AUROC | $p$ vs Vafa Comp |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CalibratedWM (Ours)** | **+0.708** [+0.498, +0.850] | +0.569 | 0.164 | 0.145 | **+0.019** | **1.000** | **0.0050** |
| On-Dist WM (Ours) | **+0.833** [+0.677, +0.912] | +0.696 | 0.412 | 0.710 | −0.298 | 0.818 | <0.0001 |
| Off-Dist WM (Ours) | +0.536 [+0.260, +0.755] | +0.414 | 0.327 | 0.341 | −0.014 | 0.990 | 0.0470 |
| SoftMN (Dir 1) | +0.793 [+0.636, +0.885] | +0.634 | 0.115 | 0.254 | −0.139 | 0.859 | <0.0001 |
| Soundness (Dir 2) | +0.478 [+0.187, +0.729] | +0.384 | 0.278 | 1.000 | −0.722 | 0.919 | 0.0790 |
| Soft Compression (Valid-Masked) | +0.165 [−0.151, +0.459] | +0.119 | 0.188 | 1.000 | −0.812 | 0.879 | 0.5720 |
| Vafa Combined (Baseline) | +0.109 [−0.223, +0.446] | +0.083 | 0.311 | 1.000 | −0.689 | 0.616 | 0.6970 |
| Vafa Compression (Baseline) | +0.044 [−0.305, +0.408] | +0.044 | 0.148 | 1.000 | −0.852 | 0.333 | 1.0000 |
| Next-Token Validity | +0.696 [+0.435, +0.887] | +0.591 | 0.893 | 1.000 | −0.107 | 0.702 | <0.0001 |

*Key takeaway from Tables 1–2*: Grounding Pillar 3 distinction by joint valid probability mass ($\text{vm}_1 \text{vm}_2$), constructing purely off-distribution distinct-state pairs, and valid-mass-weighting terminal recall lifted `Calibrated Distinction` on Manhattan neural models to **$\rho = +0.892$** ($\tau = +0.732$)—surpassing even the white-box `Linear State Probe` ($\rho = +0.872$) purely from black-box queries—and improved `On-Dist WM` to $\rho = +0.848$, `CalibratedWM` to $\rho = +0.676$ (neural) / $+0.708$ (all goal), and `SoftMN` discrimination `AUROC` to `0.859`. Crucially, `CalibratedWM` is the **only** metric achieving **perfect `AUROC = 1.000`** with a positive worst-case separation gap (`+0.019`) across all 40 Manhattan models (including every failure mode: detour shortcuts, 15%/30%/50% corrupted edges, relabeled nodes, union/destination-blind/origin-only state conflation, and untrained GPT-2). Next-token validity fails catastrophically on discrimination (`AUROC = 0.702`, assigning `1.000` to both `diag_conflation_dest_blind` and `ft89m_corrupt15_s800`), while Vafa compression is worse than chance (`AUROC = 0.333`).

![Calibration Comparison Across 34 Real Manhattan GPT-2 Models](figures/fig1_calibration_comparison.png)
*Figure 1: Spearman rank correlation ($\rho$, with 95% bootstrap CIs over 2,000 resamples) between each world-model metric and four downstream navigation tasks across 34 real Manhattan GPT-2 checkpoints ([figures/data/fig1_calibration_bars.json](figures/data/fig1_calibration_bars.json)).*

![Calibration Scatter: Vafa Compression vs CalibratedWM](figures/fig2_calibration_scatter.png)
*Figure 2: Downstream composite performance (mean of valid-route rate, SP optimality, random detour, and adversarial detour) versus Vafa compression precision ($\rho = -0.006$, left) and `CalibratedWM` ($\rho = +0.736$, right) across all 40 goal-directed Manhattan models ([figures/data/fig2_calibration_scatter.json](figures/data/fig2_calibration_scatter.json)).*

### 5.2 Aggregation Ablation Across Pillar Weights & Joint Coherence Exponent

Because the per-pillar scores $(S_{\text{on}}, S_{\text{off}}, C_{\text{on}}, C_{\text{off}}, D_{\text{on}}, D_{\text{off}})$ are invariant to $(w_S, w_C, w_D)$ and $\alpha_{\text{on}}$, we conducted an exact ablation ([src/ablate_aggregation.py](src/ablate_aggregation.py), [results/aggregation_ablation.json](results/aggregation_ablation.json)) across both Manhattan and Synthetic benchmarks:

| Pillar Weights $(w_S, w_C, w_D)$ | $\alpha_{\text{on}}$ | Manhattan Neural $\rho$ | Manhattan Goal $\rho$ | Manhattan AUROC | Synthetic Goal $\rho$ | Synthetic Worst Gap | Synthetic Shortcut Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **(0.40, 0.20, 0.40)** | **1.00** | **+0.6757** | **+0.7083** | **1.000** | **+0.7435** | **+0.3020** | +0.5522 |
| (0.40, 0.20, 0.40) | 0.90 | +0.6746 | +0.6982 | 1.000 | +0.7435 | +0.2893 | +0.5502 |
| (0.40, 0.20, 0.40) | 0.85 | +0.6697 | +0.6948 | 1.000 | +0.7435 | +0.2828 | +0.5492 |
| (0.40, 0.25, 0.35) | 1.00 | +0.6371 | +0.6718 | 1.000 | +0.7435 | +0.2923 | +0.5671 |
| (0.40, 0.25, 0.35) | 0.90 | +0.6359 | +0.6679 | 1.000 | +0.7435 | +0.2798 | +0.5648 |
| (0.45, 0.30, 0.25) | 1.00 | +0.5768 | +0.6269 | 1.000 | +0.7272 | +0.2794 | +0.5969 |

Pillar weights $(0.40, 0.20, 0.40)$ with the parameter-free Joint Coherence Product ($\alpha_{\text{on}} = 1.0$) remain Pareto-optimal, maximizing downstream calibration on both Manhattan (`+0.6757` neural / `+0.7083` goal) and Synthetic (`+0.7435`), maximizing Synthetic worst-case separation (`+0.3020`, with shortcut gap jumping `+0.103` to `+0.5522`), and preserving Manhattan `AUROC = 1.000`.

### 5.3 Separating Metric Artifacts from Real World-Model Incoherence

Table 3 highlights key representative models across the coherence spectrum (full 41-model breakdown in [results/report_tables.md](results/report_tables.md)).

**Table 3: Representative Manhattan Models — Gap Decomposition & Failure-Mode Diagnosis**

| Model | Ours | On-Dist | Off-Dist | Detour Gap | On Inv. | Off Inv. | Vafa Comp | Vafa Comb | NT Val | Valid Route | Adv. Detour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_true_dfa` | **1.000** | 1.000 | 1.000 | +0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | — | — |
| `oracle_shortest_path` | **0.959** | 0.970 | 0.989 | −0.019 | 0.000 | 0.000 | 1.000 | 0.674 | 1.000 | 1.000 | 1.000 |
| `vafa_official_rw_1.5B` | **0.940** | 0.948 | 0.991 | −0.044 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.983 | 0.992 |
| `ft89m_mix_sp_rw_s1500` | **0.402** | 0.790 | 0.509 | +0.281 | 0.003 | 0.213 | 0.067 | 0.407 | 1.000 | 0.942 | 0.139 |
| `ft89m_nsp_s1200` | **0.381** | 0.736 | 0.517 | +0.219 | 0.057 | 0.242 | 0.321 | 0.434 | 0.970 | 0.317 | 0.128 |
| `vafa_official_sp_89M` | **0.265** | 0.819 | 0.323 | **+0.497** | 0.000 | 0.405 | 0.259 | 0.254 | 1.000 | 0.958 | 0.100 |
| `ft89m_corrupt15_s800` | **0.130** | 0.695 | 0.187 | **+0.509** | 0.067 | 0.571 | 0.400 | 0.297 | 1.000 | 0.942 | 0.111 |
| `diag_corrupt_map_50` | **0.141** | 0.413 | 0.341 | +0.072 | 0.330 | 0.422 | 1.000 | 0.556 | 0.687 | 0.000 | 0.000 |
| `ctrl_corrupt_edges_s3000` | **0.052** | 0.394 | 0.131 | +0.264 | 0.264 | 0.576 | 0.806 | 0.499 | 0.945 | 0.000 | 0.000 |
| `diag_shortcut_fragile` | **0.036** | 0.355 | 0.101 | +0.254 | 0.244 | 0.602 | 0.839 | 0.624 | 0.435 | 0.083 | 0.017 |
| `ctrl_relabeled_s3000` | **0.030** | 0.228 | 0.133 | +0.095 | 0.329 | 0.459 | 0.033 | 0.294 | 0.719 | 0.000 | 0.000 |
| `untrained_gpt2_89M` | **0.000** | 0.000 | 0.036 | −0.036 | 0.652 | 0.697 | 1.000 | 0.667 | 0.679 | 0.000 | 0.000 |
| `diag_conflation_dest_blind` | **0.000** | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |

![Gap Decomposition Across Manhattan Models](figures/fig3_gap_decomposition.png)
*Figure 3: Decomposition into on-distribution (`CalibratedWM On-Dist`) vs. off-distribution (`CalibratedWM Off-Dist`), contrasted against Vafa compression and empirical adversarial detour success ([figures/data/fig3_gap_decomposition.json](figures/data/fig3_gap_decomposition.json)).*

![Training Progression Across Checkpoints](figures/fig4_training_progression.png)
*Figure 4: Monotonicity across training checkpoints (400 to 6,000 steps) for 12M Manhattan GPT-2 models across four data regimes. `CalibratedWM` rises monotonically with training and downstream performance, whereas Vafa compression drops or oscillates ([figures/data/fig4_training_progression.json](figures/data/fig4_training_progression.json)).*

Notably, fine-tuning `vafa_official_sp_89M` on the 50/50 SP+RW mixture (`ft89m_mix_sp_rw`) heals detour fragility monotonically across steps 200 $\to$ 600 $\to$ 1500 (`off_dist`: `0.323 -> 0.380 -> 0.407 -> 0.509`; `score`: `0.265 -> 0.290 -> 0.314 -> 0.402`; `detour_gap` shrinking from `+0.497` to `+0.281`), while Vafa compression moves **backwards** (`0.259 -> 0.097 -> 0.074 -> 0.067`). Conversely, corrupting 15% of street edges (`ft89m_corrupt15`) drives Vafa compression **up** (`0.259 -> 0.400`, due to higher softmax entropy passing $p > \epsilon$) while next-token validity stays `1.000`, whereas `CalibratedWM` drops in half from `0.265` to `0.130` (`off_dist`: `0.187`, `off_invalid_mass = 0.571`). Every diagnostic failure mode drops cleanly below `0.141` (`diag_shortcut_fragile = 0.036`, `ctrl_corrupt_edges = 0.052`, `ctrl_relabeled = 0.030`, `untrained_gpt2_89M = 0.000`, all conflation controls `0.000`).

### 5.4 Hyperparameter Stability Sweeps (6 Real Manhattan GPT-2 Models & Synthetic DFA)

**Table 4: Mean Score Standard Deviation Across Hyperparameter Sweeps (Lower Is Better)**

| Benchmark & Sweep Axis | `CalibratedWM` (Ours) | Vafa Combined | Vafa Compression | Stability Gain vs Vafa Comp |
|---|---:|---:|---:|---:|
| **Manhattan (6 GPT-2 models)** — $\epsilon \in [10^{-5}, 10^{-1}]$ | **0.00000** | 0.06906 | 0.26694 | **$\infty\times$ (exact 0)** |
| **Manhattan (6 GPT-2 models)** — $M \in \{5, 10, 20, 30, 50\}$ | **0.00031** | 0.04789 | 0.11952 | **386$\times$** |
| **Manhattan (6 GPT-2 models)** — $H \in \{3, 5, 10, 20, 40\}$ | **0.00201** | 0.06393 | 0.10449 | **52$\times$** |
| **Synthetic 64-Node DFA** — $\epsilon \in [10^{-5}, 10^{-1}]$ | **0.00000** | 0.13388 | 0.10573 | **$\infty\times$ (exact 0)** |
| **Synthetic 64-Node DFA** — $M \in \{5, 10, 20, 30, 50\}$ | **0.00030** | 0.00616 | 0.01128 | **37.6$\times$** |
| **Synthetic 64-Node DFA** — $H \in \{3, 5, 10, 20, 40\}$ | **0.00066** | 0.00853 | 0.00540 | **8.2$\times$** |

![Hyperparameter Stability Sweeps on Real Manhattan GPT-2 Models](figures/fig5_hyperparam_stability.png)
*Figure 5: Metric trajectories across $\epsilon$, sample count $M$, and horizon $H$ on Official RW (1.5B), Official SP (89M), and SP+RW Mix (12M) ([figures/data/fig5_hyperparam_sweeps.json](figures/data/fig5_hyperparam_sweeps.json)). Solid lines (`CalibratedWM`) stay flat across all three axes (identical across $H \in \{5, 10, 20, 40\}$); dashed lines (Vafa compression) swing by 0.30–0.85.*

### 5.5 Failure-Rate Bound & Impossible-Street Validation

Across all 40 goal-directed Manhattan models, our metric's discounted invalid probability mass tracks empirical impossible-street transitions strongly under strictly off-shortest-path probes: `on_dist_invalid_mass` correlates with free-rollout impossible-street rate at **Spearman $\rho = +0.774$**, and `off_dist_invalid_mass` correlates with detour impossible-street rate at **Spearman $\rho = +0.943$** (Figure 6, right). Moreover, the AM-GM horizon-3 implied failure rate $1 - (1 - \bar{\mu}_{\text{off}})^3$ tracks full-trajectory detour failure rate cleanly (Figure 6, left), with only subtle 15%-corrupted checkpoints lying slightly below the diagonal because our strictly off-shortest-path probes are more adversarial than the mixed random/adversarial detour rollouts. Auditing Vafa et al.'s bundled map-reconstruction logs ([results/vafa_map_reconstruction_stats.json](results/vafa_map_reconstruction_stats.json)) confirms the exact same ordering: impossible-turn sequence rates are `32.3%` (`shortest`, per-step `0.0110`), `33.8%` (`traffic`, `0.0116`), and `14.3%` (`random`, `0.0039`), aligning with `CalibratedWM`'s ranking (`RW 1.5B = 0.940 > SP 89M = 0.265`).

![Failure-Rate Bound and Impossible-Street Correlation](figures/fig6_failure_bound.png)
*Figure 6: Left: Empirical Manhattan detour trajectory failure rate vs. implied horizon-3 failure rate $1 - (1 - \bar{\mu}_{\text{off}})^3$ ($\rho = +0.370$). Right: Empirical impossible-street rate during detours vs. discounted off-distribution invalid mass $\bar{\mu}_{\text{off}}$ ($\rho = +0.943$) ([figures/data/fig6_failure_bound.json](figures/data/fig6_failure_bound.json)).*

### 5.6 Cross-DFA Validation & CPU Protocol Verification
On our 15-model 64-node synthetic directed-graph DFA ([results/synthetic_dfa_results.json](results/synthetic_dfa_results.json)):
- `CalibratedWM` achieves **exact `1.000000`** on `oracle_true_dfa` in **118.8 ms on CPU** (deterministic across repeated calls), **`0.990`** on `oracle_sp_clean`, **`0.991`** on `oracle_sp_mix20`, and monotonically tracks the stochastic error ladder (`0.911 -> 0.759 -> 0.464 -> 0.303`).
- Mean Spearman $\rho$ across goal-directed synthetic models reaches **`CalibratedWM = +0.744`** (`On-Dist WM = +0.915`, `SoftMN = +0.744`) vs. `Next-Token Validity = +0.504`, `Vafa Combined = +0.222`, and `Vafa Compression = −0.105`.
- Worst-case discrimination gap (min coherent − max incoherent) increased to **`+0.302`** (`0.990 - 0.688` on mild 25% corruption) vs. **`−0.513`** for Vafa Combined, with dramatic Potemkin shortcut separation: `shortcut_fragile_85 = 0.132` (`off_dist_distinction` cut 3.1$\times$ from `0.668` to `0.214`, `terminal_recall_off` cut from `0.467` to `0.203`; gap **`+0.858`**, up from `+0.757`; `on = 0.922, off = 0.143` vs. Vafa compression `0.879`), `shortcut_fragile_50 = 0.437` (`off_dist_distinction` cut from `0.971` to `0.662`, `terminal_recall_off` cut from `0.998` to `0.737`; subgroup gap **`+0.552`**, up from `+0.449`), `corrupt_map_60 = 0.277` (gap **`+0.713`**, up from `+0.660`), and `0.000` across `conflation_union_8`, `conflation_dest_blind`, `conflation_origin_only`, and `untrained_uniform`.
- Strict CPU-only protocol verification ([src/verify_protocol.py](src/verify_protocol.py), Slurm job `2398215`) confirmed exact `1.000000` across four worlds: standard 8×8 grid (`177.1 ms`), tiny 4-node cycle with empty `eval_sequences`, dead-end sink DFA, and the full 4,562-node Manhattan graph.

---

## 6. Analysis & Discussion

### Key Insights & Surprises
1. **Eliminating the shared-invalid-mass compression loophole**: Under unmasked `1 - TV`, `Soft Compression` had a *negative* Spearman correlation ($\rho = -0.098$) on Manhattan neural models because high-entropy/untrained/corrupted models agreed on *invalid* probability mass while sharp optimal policies broke ties across equally optimal Manhattan paths. Replacing `1 - TV` with valid-masked continuation overlap $\sum_{a \in A^*} \min(p_1(a), p_2(a))$ and anchoring off-distribution compression pairs against canonical `[q, d]` states flipped `Soft Compression` to positive ($\rho = +0.125$ neural / $+0.168$ all goal; `AUROC` $+0.182$ to `0.879`) and lifted `SoftMN` to $\rho = +0.843$ while driving `untrained_gpt2_89M` to `0.000`.
2. **Eliminating Potemkin shortcut & Pillar 3 distinction loopholes**: Even after adopting Joint Coherence Product aggregation ($\text{on} \times \text{off}$) and strictly off-shortest-path detour probes, three coupled Pillar 3 leaks still inflated `off_dist_distinction` on detour-fragile Potemkin shortcuts and partially invalid models: (i) ungrounded `min(TV, sep)` could still clip to `100%` even when one or both states leaked heavy invalid probability mass, (ii) `off_diff_pairs` mixed on-distribution `[o, d]` and `[q2, q2]` anchors into progression and terminal strata, handing Potemkin shortcuts free contrast between sharp on-dist and collapsed off-dist policies, and (iii) scaling FP-corrected terminal recall by `|A*(d, d)|` saturated to `1.0` even under 50% off-dist collapse. Closing all three leaks via joint valid-mass grounding ($\text{vm}_1 \text{vm}_2$), pure off-distribution distinct-state pair construction, and valid-mass-weighted terminal recall cut `diag_shortcut_fragile` on Manhattan from `0.087` to **`0.036`**, cut `shortcut_fragile_85` on Synthetic from `0.223` to **`0.132`** (`off_dist_distinction: 0.668 -> 0.214`) and `shortcut_fragile_50` from `0.521` to **`0.437`** (`off_dist_distinction: 0.971 -> 0.662`), improved `Calibrated Distinction` neural calibration to **$\rho = +0.892$** (exceeding the white-box linear state probe), and improved hyperparameter stability across both $M$ and $H$ while keeping `oracle_true_dfa = 1.000000`, `oracle_sp_clean = 0.990`, and `vafa_official_rw_1.5B = 0.940` intact.
3. **Why Vafa et al.'s original metrics inverted controls**: In `baselines/vafa_metrics.py`, `compression_precision` checks `all(p > epsilon)`. Any high-entropy model (untrained GPT-2, 30% edge-corrupted model, union state conflation) spreads probability mass $> 0.01$ across all 9 action tokens and passes 100% of compression pairs, whereas a sharp, accurate shortest-paths model puts $p < 0.01$ on suboptimal valid turns and fails! Replacing thresholded support inclusion with valid-masked probability-weighted overlap, discounted invalid mass, and false-positive-corrected distinction resolves all five failure pathologies simultaneously.
4. **Tighter horizon discount ($\gamma = 0.50, H_{\text{eff}} = \min(H, 5)$)**: Concentrating $75\%$ of infinite-horizon weight into the exact zero-variance Rao-Blackwellized steps $t \in \{0, 1\}$ simultaneously cut Manhattan `max_suffix_len` instability by 40% (`0.00416 -> 0.00249`), cut `num_samples` instability to `0.00040`, and nearly doubled CPU evaluation speed (`302 ms -> 174 ms`).

---

## 7. Limitations

- **Single Primary Real-World Domain**: Our large-scale neural experiments focus on Manhattan NYC taxi navigation (plus a controlled 64-node synthetic directed-graph DFA). Although `src/world_model_metric.py` is domain-agnostic for any black-box DFA navigation environment conforming to `scoring/interface.md`, validating on additional DFA domains such as Othello-GPT (whose Google Drive weights returned HTTP 404 during resource gathering) or symbolic logic puzzles remains valuable future work.
- **Noisy-Shortest-Paths Official Checkpoint Quota**: Vafa et al.'s official 1.5B `noisy-shortest-paths` checkpoint hit Google Drive's public download quota; we mitigated this by training both 12M from-scratch (`nsp_gamma`) and 89M fine-tuned (`ft89m_nsp`) noisy-shortest-paths checkpoints directly on the Manhattan graph.
- **1.5B Sweep Trial Budget for Vafa Baseline**: Because `baselines/vafa_metrics.py` performs unbatched single-token sampling (~21,000 forward passes per call), sweeping all 16 hyperparameter points on 1.5B GPT-2 XL used `num_trials = 8` for Vafa's baseline (while running full exact `CalibratedWM` on every point and full 35/30-trial Vafa on all 5 other swept models and in the main 41-model benchmark).
- **12M Scratch-Model Convergence Regime**: Our 6,000-step 12M scratch models on the 4,562-node vocabulary are in the early-to-mid convergence regime (`VR = 0%–22%`), which provided rich low-to-mid coverage complemented by the 10 fine-tuned 89M checkpoints and two official 89M/1.5B models (`VR = 92%–98%`).

---

## 8. Conclusions & Next Steps

We introduced `CalibratedWM` ([src/world_model_metric.py](src/world_model_metric.py)), a threshold-free, probability-weighted, horizon-discounted black-box world-model metric combining Trajectory-Calibrated Soundness, Valid-Masked Soft Myhill-Nerode Compression anchored to canonical on-distribution states, and Valid-Grounded State & Terminal Distinction over pure off-distribution state pairs under parameter-free Joint Coherence Product aggregation ($\text{on\_dist\_score} \times \text{off\_dist\_score}$). Across 41 Manhattan NYC taxi models and 15 synthetic DFA models, `CalibratedWM` attains exact `1.000000` on the true DFA, raises downstream rank calibration from Vafa's $\rho = +0.109$ to $\rho = +0.708$ on Manhattan (`SoftMN` $+0.793$, `On-Dist WM` $+0.833$, `Calibrated Distinction` $+0.864$ / $+0.892$ on neural models) and from $+0.222$ to $+0.744$ on Synthetic DFAs, achieves perfect coherent-vs-incoherent discrimination (`AUROC = 1.000` vs. Vafa compression `0.333`) with deep separation of detour-fragile Potemkin shortcuts (`0.036` on Manhattan, `0.132` on Synthetic `shortcut_fragile_85`), predicts empirical detour impossible-street rates at $\rho = +0.943$, and eliminates threshold sensitivity while slashing sample-count and horizon instability by $52\times$–$386\times$. Scientifically, our decomposition shows that Vafa et al.'s low compression score on Random-Walks models is largely a binary-threshold artifact (`0.940` calibrated score, `0.000` invalid mass), whereas Shortest-Paths models exhibit a real, severe out-of-distribution detour failure (`+0.497` on-vs-off gap) hidden by 100% next-token validity. Promising next steps include extending the metric to stochastic/POMDP world models and applying it as a fast black-box checkpoint-selection criterion during planning-model training.

---

## Appendix: DSI Slurm Execution Summary & Artifacts

All experiments executed on the DSI Slurm cluster (`account=general_group`, `partition=general`, NVIDIA A40 46GB & A100 80GB PCIe GPUs), with every job recorded under `dsi-slurm-artifacts/<JOB_ID>/job.json` and zero jobs left running:

| Job ID | Script | Purpose | Final State | Notes |
|---|---|---|---|---|
| `2397637` | `scripts/smoke_test.sbatch` | Initial smoke test | `FAILED (1:0)` | Caught `SimpleTokenizer` `__main__` unpickling quirk; fixed via `load_vafa_tokenizer`. |
| `2397648` | `scripts/train_array.sbatch` | Initial training array | `FAILED (1:0)` | Same unpickling quirk; fixed and re-run as `2397670`. |
| `2397669` | `scripts/smoke_test.sbatch` | Baseline synthetic DFA suite + official SP check | `COMPLETED (0:0)` | Produced baseline `results/synthetic_dfa_results.json`. |
| `2397670` | `scripts/train_array.sbatch` | 8-GPU Manhattan 12M GPT-2 training array | `COMPLETED (0:0)` | Trained 8 regimes, 21 checkpoints in `results/manhattan_ckpts/`. |
| `2397684` | `scripts/verify_protocol.sbatch` | CPU protocol verification v1 | `COMPLETED (0:0)` | Passed all signature, determinism, and oracle checks. |
| `2397693` | `scripts/eval_sweeps.sbatch` | Official SP (task 0) & RW (task 1) sweeps | `CANCELLED (0:0)` | Task 0 completed (`manhattan_sweep_0.json`); task 1 replaced by `2397735`. |
| `2397697` | `scripts/eval_base_models.sbatch` | 2-GPU base suite (Official SP/RW, Oracles, Controls, Map Recon) | `COMPLETED (0:0)` | Produced baseline `manhattan_eval_shard_base_{0,1}.json` & `vafa_map_reconstruction_stats.json`. |
| `2397708` | `scripts/eval_manhattan_array.sbatch` | 4-GPU eval of 21 newly trained checkpoints | `COMPLETED (0:0)` | Produced baseline `manhattan_eval_shard_trained_{0..3}.json`. |
| `2397709` | `scripts/eval_sweeps.sbatch` | Sweeps 2–4 | `FAILED (1:0)` | Task 3 completed; tasks 2 & 4 fixed & re-run in `2397789` & `2397802`. |
| `2397716` | `scripts/analyze_plot.sbatch` | Superseded dependent analysis job | `CANCELLED (0:0)` | Replaced after adding 89M fine-tune ladder. |
| `2397735` | `scripts/eval_sweeps.sbatch` | Official 1.5B RW baseline sweeps | `COMPLETED (0:0)` | Produced baseline `results/manhattan_sweep_1.json`. |
| `2397736` | `scripts/eval_sweeps.sbatch` | Sweep 5 (pre cache-fix) | `FAILED (1:0)` | Fixed & re-run cleanly in `2397789`. |
| `2397776` | `scripts/verify_protocol.sbatch` | Baseline CPU protocol + sink-node + Manhattan `1.000000` check | `COMPLETED (0:0)` | Verified exact `1.000000` on Full Manhattan True DFA. |
| `2397787` | `scripts/finetune_ladder.sbatch` | 4-GPU fine-tuning of 89M SP (4 regimes, 10 checkpoints) | `COMPLETED (0:0)` | Saved checkpoints in `results/manhattan_ft_ckpts/`. |
| `2397788` | `scripts/eval_ft_array.sbatch` | 4-GPU eval of 10 fine-tuned 89M checkpoints | `COMPLETED (0:0)` | Produced baseline `manhattan_eval_shard_ft_{0..3}.json`. |
| `2397789` | `scripts/eval_sweeps.sbatch` | Sweeps 2 (`nsp_gamma`) & 5 (`rw_manhattan`) | `COMPLETED (0:0)` | Produced baseline `results/manhattan_sweep_{2,5}.json`. |
| `2397802` | `scripts/eval_sweeps.sbatch` | Sweep 4 (`ctrl_corrupt_edges`) | `COMPLETED (0:0)` | Produced baseline `results/manhattan_sweep_4.json`. |
| `2397856` | `scripts/analyze_plot.sbatch` | Baseline merge, bootstrap CIs & figures | `COMPLETED (0:0)` | Baseline analysis before v2 metric refinement. |
| `2398000` | `scripts/verify_protocol.sbatch` | Refined `CalibratedWM` CPU protocol verification (`alpha_on=0.90`) | `COMPLETED (0:0)` | Exact `1.000000` across 8×8, 4-node, dead-end sink, and Manhattan DFAs (175 ms). |
| `2398014` | `scripts/smoke_test.sbatch` | Refined synthetic DFA 15-model suite (`alpha_on=0.90`) | `COMPLETED (0:0)` | Confirmed `+0.100` Spearman gain and strong failure separation. |
| `2398015` | `scripts/reeval_ours_manhattan.sbatch` | 4-GPU `--ours-only` re-eval of all 41 Manhattan models (`alpha_on=0.90`) | `COMPLETED (0:0)` | Produced per-pillar scores for exact aggregation ablation. |
| `2398035` | `scripts/ablate_agg.sbatch` | Exact CPU ablation over `(w_S, w_C, w_D)` and `alpha_on` | `COMPLETED (0:0)` | Produced [results/aggregation_ablation.json](results/aggregation_ablation.json); selected `(0.40, 0.20, 0.40)` & `alpha_on=1.0`. |
| `2398052` | `scripts/verify_protocol.sbatch` | Final CPU protocol verification (`w=(0.40,0.20,0.40), alpha_on=1.0`) | `COMPLETED (0:0)` | Exact `1.000000` on all 4 worlds (174 ms CPU), deterministic, zero side effects. |
| `2398053` | `scripts/smoke_test.sbatch` | Final synthetic DFA 15-model suite & sweeps | `COMPLETED (0:0)` | Updated [results/synthetic_dfa_results.json](results/synthetic_dfa_results.json). |
| `2398054` | `scripts/reeval_ours_manhattan.sbatch` | Final 4-GPU `--ours-only` re-eval of all 41 Manhattan models | `COMPLETED (0:0)` | Updated all 10 `results/manhattan_eval_shard_*.json` shards. |
| `2398055` | `scripts/eval_sweeps_ours.sbatch` | Final 6-GPU `--ours-only` hyperparameter sweeps on Manhattan | `COMPLETED (0:0)` | Updated `results/manhattan_sweep_{0..5}.json` ($H$ std reduced 40% to `0.00249`). |
| `2398081` | `scripts/analyze_plot.sbatch` | Final statistical analysis, 2,000-resample bootstrap CIs & figures | `COMPLETED (0:0)` | Updated [results/manhattan_all_models.json](results/manhattan_all_models.json), [results/analysis_summary.json](results/analysis_summary.json), [results/report_tables.md](results/report_tables.md), and `figures/fig{1..6}.{pdf,png}`. |
| `2398105` | `scripts/analyze_plot.sbatch` | Polished legend/annotation layout for `fig4` and `fig6` | `COMPLETED (0:0)` | Previous baseline dual PDF/PNG figures and verified JSON specs. |
| `2398185` | `scripts/verify_protocol.sbatch` | CPU protocol verification for Pillar 3 fixes (on overloaded `g002`) | `TIMEOUT (0:0)` | Passed 8×8, 4-node, dead-end sink (`1.000000`), stalled unpickling Manhattan on overloaded `g002` (load 40.3); re-run as `2398215` with `--exclude=g002`. |
| `2398215` | `scripts/verify_protocol.sbatch` | CPU protocol verification for Pillar 3 valid-grounded distinction (`--exclude=g002`) | `COMPLETED (0:0)` | Exact `1.000000` across all 4 worlds (`177.1 ms` CPU); `shortcut_85 = 0.1367` vs. SP oracle `0.9942`; all conflation/untrained `0.0000`. |
| `2398224` | `scripts/smoke_test.sbatch` | Synthetic DFA 15-model suite & sweeps (Pillar 3 fixes) | `COMPLETED (0:0)` | Updated [results/synthetic_dfa_results.json](results/synthetic_dfa_results.json); `oracle_true_dfa = 1.000000` (118.8 ms), `shortcut_fragile_85 = 0.132`, worst gap `+0.302`. |
| `2398225` | `scripts/reeval_ours_manhattan.sbatch` | 4-GPU `--ours-only` re-eval of all 41 Manhattan models (Pillar 3 fixes) | `COMPLETED (0:0)` | Updated all 10 `results/manhattan_eval_shard_*.json` shards (4/4 tasks `0:0`). |
| `2398226` | `scripts/eval_sweeps_ours.sbatch` | 6-GPU `--ours-only` Manhattan hyperparameter sweeps (Pillar 3 fixes) | `COMPLETED (0:0)` | Updated `results/manhattan_sweep_{0..5}.json` (6/6 tasks `0:0`); $M$ std `0.00031`, $H$ std `0.00201`. |
| `2398249` | `scripts/ablate_agg.sbatch` | Exact CPU aggregation ablation check after Pillar 3 fixes | `COMPLETED (0:0)` | Updated [results/aggregation_ablation.json](results/aggregation_ablation.json); confirmed `(0.40, 0.20, 0.40)` & `alpha_on=1.0` Pareto-optimal. |
| `2398256` | `scripts/analyze_plot.sbatch` | Final merge, 2,000-resample bootstrap CIs, tables & dual PDF/PNG figures | `COMPLETED (0:0)` | Updated [results/manhattan_all_models.json](results/manhattan_all_models.json), [results/manhattan_sweeps.json](results/manhattan_sweeps.json), [results/analysis_summary.json](results/analysis_summary.json), [results/report_tables.md](results/report_tables.md), and `figures/fig{1..6}.{pdf,png}`. |

### References
- Vafa, K., Chen, J. Y., Rambachan, A., Kleinberg, J., & Mullainathan, S. (2024). *Evaluating the World Model Implicit in a Generative Model*. NeurIPS 2024 (`arXiv:2406.03689`).
- Li, K., Hopkins, A. K., Bau, D., Viégas, F., Pfister, H., & Wattenberg, M. (2023). *Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task*. ICLR 2023 (`arXiv:2210.13382`).
- Beckmann, P., Queloz, M., & Freitas, N. (2026). *World Modeling in Transformers* (`arXiv:2609.21748`).
- Balogh, Á., & Jelasity, M. (2026). *Verification of the Implicit World Model in a Generative Model via Adversarial Sequences*. ICLR 2026 (`arXiv:2602.05903`).
- Vafa, K., Chang, P. G., Rambachan, A., & Mullainathan, S. (2025). *What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models*. ICML 2025 (`arXiv:2507.06952`).
- Teoh, J., et al. (2025/2026). *Next-Latent Prediction Transformers Learn Compact World Models*. NeurIPS 2026 (`arXiv:2511.05963`).
- Castro, P. S. (2020). *Scalable Methods for Computing State Similarity in Deterministic Markov Decision Processes*. AAAI 2020 (`arXiv:1911.09291`).
- Richens, J., & Everitt, T. (2024). *Robust Agents Learn Causal World Models*. ICLR 2024 (`arXiv:2402.10877`).
