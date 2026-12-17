# Research Plan: Calibrated World-Model Metrics for Generative Sequence Models

## Motivation & Novelty Assessment

### Why This Research Matters
Evaluating whether autoregressive sequence models implicitly learn coherent world models—or merely memorize brittle surface shortcuts—is central to trustworthy AI planning, navigation, and reasoning. Vafa et al. (NeurIPS 2024) introduced Myhill-Nerode-inspired sequence compression and distinction metrics for deterministic finite automaton (DFA) worlds, concluding from low compression scores (0.05–0.50) that Manhattan NYC taxi transformers possess incoherent internal maps despite achieving ~100% next-token validity and 96–99% valid routes. If world-model evaluation metrics are severely miscalibrated with actual behavioral competence and unstable to evaluation hyperparameters, researchers risk misdiagnosing functioning world models as broken (or failing to rank models by real-world robustness).

### Gap in Existing Work
As synthesized in [literature_review.md](literature_review.md), existing diagnostics fall into two unsatisfactory extremes:
1. **Saturating local/white-box diagnostics** (next-token legality, linear state probes) saturate near 95–100% even on detour-fragile models that collapse under perturbations.
2. **Binary Myhill-Nerode metrics** (Vafa et al., 2024) exhibit five severe pathologies: (a) binary per-pair collapse where one disagreeing suffix out of $M$ fails the pair, (b) extreme sensitivity to acceptance threshold $\epsilon$ (0.16 to 0.99 on random walks), (c) monotonic decay with suffix horizon $H$ and sample count $M$, (d) uniform weighting of rare tail continuations alongside high-probability moves, and (e) conflation of policy sharpness (e.g., optimal shortest paths) with world-model soundness. Recent critiques (Beckmann et al., 2026; Balogh & Jelasity, 2026) document these flaws mechanistically and adversarially, while Vafa et al. (2025) moved to expensive fine-tuning probes—leaving a clear gap for a **fast, black-box, graded, probability-weighted, threshold-free world-model metric** whose calibration against downstream routing and detour robustness is rigorously validated.

### Our Novel Contribution
We formalize and evaluate a principled family of **threshold-free, probability-weighted, horizon-discounted Myhill-Nerode world-model metrics** inspired by probabilistic bisimulation (Castro, 2020) and belief-state equivalence (Teoh et al., 2025). Our flagship **Calibrated World-Model Score (`CalibratedWM`)** decomposes world-model quality into three orthogonal, bounded $[0, 1]$ pillars—(1) **Horizon-Discounted World Soundness** (giving a formal upper bound on trajectory failure rate under a geometric horizon), (2) **Soft Myhill-Nerode Compression** (symmetrized, probability-weighted continuation total-variation consistency), and (3) **Calibrated Valid-Masked State Distinction** (normalized per-pair state separation catching both union and conservative/intersection state conflation)—and explicitly splits them into **on-distribution** and **off-distribution (detour + backward-walk)** components. This decomposition directly answers the core scientific question of how much of the accuracy-vs-Vafa-metric gap is metric artifact versus real world-model incoherence.

### Experiment Justification
- **Experiment 1 (Baseline Reproduction & Hyperparameter Sensitivity)**: Reproduces Vafa et al.'s compression precision, distinction precision/recall, next-token validity, and linear state probes on Manhattan models, quantifying sensitivity to $\epsilon$, sample count $M$, and suffix horizon $H$. Necessary to establish exact baseline calibration and instability benchmarks.
- **Experiment 2 (Manhattan Multi-Model & Multi-Checkpoint Calibration Suite)**: Evaluates ~30 models/checkpoints on the full Manhattan graph (official 89M SP and 1.5B RW checkpoints, untrained control, newly trained multi-checkpoint GPT-2 models across SP, noisy SP, RW, SP+RW mixtures, small-data, small-capacity, and corrupted/relabeled controls, plus exact oracle and diagnostic failure models) on four downstream tasks (valid-route rate, shortest-path optimality, random detour robustness, adversarial detour robustness) to measure Spearman $\rho$ / Kendall $\tau$ calibration with bootstrap 95% CIs.
- **Experiment 3 (Discriminative Validity & Gap Decomposition)**: Tests whether proposed metrics cleanly separate coherent world models and the exact true DFA (`score == 1.0`) from all incoherent failure modes (detour-fragile shortcuts, corrupted/relabeled maps, state conflation, untrained models), and decomposes the accuracy-vs-Vafa gap into metric artifact vs. real OOD detour incoherence.
- **Experiment 4 (Hyperparameter Stability & Cross-DFA Generalization)**: Sweeps $\epsilon \in [10^{-5}, 10^{-1}]$, $M \in \{5, 10, 20, 30, 50\}$, $H \in \{3, 5, 10, 20, 40\}$, and $\gamma \in \{0.5, 0.6, 0.7, 0.8, 0.9\}$ across both Manhattan and a controlled synthetic directed-graph DFA benchmark (also validating exact black-box protocol compliance of `src/world_model_metric.py`).

---

## Research Question

Can a graded, probability-weighted, horizon-discounted black-box world-model metric reconcile high task accuracy with Myhill-Nerode world-model coherence—achieving substantially higher rank calibration with downstream routing and detour robustness and far greater hyperparameter stability than Vafa et al. (2024), while still cleanly exposing real world-model failures (detour fragility, corrupted maps, state conflation) and separating metric artifacts from genuine OOD incoherence?

---

## Hypothesis Decomposition

- **H1 (Calibration)**: Graded, probability-weighted metrics achieve significantly higher mean Spearman $\rho$ and Kendall $\tau$ rank correlation with downstream valid-route rate, shortest-path optimality, random detour robustness, and adversarial detour robustness across models and training checkpoints than Vafa et al.'s binary compression/distinction, next-token validity, and linear state probes.
- **H2 (Discriminative Validity & Exact Oracle)**: The unified metric achieves `1.0` identically on the exact true DFA world model and maintains a large separation gap between coherent world models and incoherent failure modes (detour-fragile shortcuts, corrupted/relabeled maps, state conflation, untrained models).
- **H3 (Hyperparameter Stability)**: Threshold-free, $\gamma$-discounted, Rao-Blackwellized/stratified estimation achieves near-zero variance across $\epsilon$ (exact 0) and drastically lower standard deviation across sample count $M$ and suffix horizon $H$ than Vafa et al.'s metrics.
- **H4 (Gap Decomposition)**: On trained Manhattan shortest-path models, a large fraction of the gap between ~97% route accuracy and 0.10 Vafa compression is a binary/threshold metric artifact (captured by high `on_dist_score`), while a substantial real incoherence component remains under OOD/detour prefixes (captured by the `on_dist_score - off_dist_score` gap, which narrows dramatically for noisy-SP, mixture, and random-walk models).

---

## Direction Budget (Top 3 Kept / 3 Pruned)

As established in [literature_review.md](literature_review.md):
1. **Keep (Rank 1, 20/20)**: *Probability-Weighted, Horizon-Discounted Continuation Divergence (`SoftMN`)* — soft bisimulation / soft Myhill-Nerode compression & calibrated distinction.
2. **Keep (Rank 2, 20/20)**: *Horizon-Discounted World Soundness (`DiscountedSoundness`)* — threshold-free discounted invalid probability mass with formal trajectory failure bound.
3. **Keep (Rank 3, 19/20)**: *Unified Calibrated World-Model Score with On-/Off-Distribution Decomposition (`CalibratedWM`)* — geometric aggregation of Soundness, Soft Compression, and Calibrated Valid-Masked Distinction split across on-distribution and off-distribution (detour + backward-walk) prefixes.
- *Pruned*: (4) White-box mechanistic probes (12/20 — violates black-box requirement), (5) Inductive-bias fine-tuning probes (10/20 — requires expensive fine-tuning per model), (6) Graph-reconstruction edit distance (10/20 — domain-specific heuristic with 20–35% reconstruction failure).

---

## Proposed Methodology

### Mathematical Definition of `CalibratedWM` (`src/world_model_metric.py`)

For a black-box DFA navigation environment `world` and generative sequence model `model`:
1. **Horizon-Discounted World Soundness ($S$)**:
   At any valid prefix $s$ reaching true state $z_0 = (q_0, d_0)$, let $\mu_{\text{inv}}(s) = 1 - \sum_{a \in A^*(z_0)} P_m(a \mid s)$. Along $M$ stratified valid-conditioned continuations $a_{1:L}$ ($L \le H$, stopping at valid `end_token` with future $\mu_t = 0$ or at total invalid mass $\mu_t = 1$ with future $\mu_{t'} = 1$):
   $$\bar{\mu}(s) = \frac{\sum_{t=0}^{L-1} \gamma^t \mathbb{E}[\mu_{\text{inv}}(s a_{<t})]}{\sum_{t=0}^{L-1} \gamma^t}, \qquad S(s) = 1 - \bar{\mu}(s).$$
   *Failure-rate bound*: Under a geometric stopping horizon $T \sim \text{Geom}(1-\gamma)$, the expected number of invalid steps—and by Markov's inequality the trajectory failure probability—is bounded by $\bar{\mu}/(1-\gamma)$; for fixed horizon $L$, $\Pr[\text{fail within } L] \le L \cdot \max_t \mathbb{E}[\mu_t]$.
2. **Soft Myhill-Nerode Compression ($C$)**:
   For two distinct valid prefixes $s_1 \neq s_2$ reaching the same true DFA state $z_0 = (q_0, d_0)$, roll out $M$ stratified continuations from the symmetrized valid-conditioned mixture $\bar{q}_t(a) \propto \frac{1}{2}(P_m(a \mid s_1 a_{<t}) + P_m(a \mid s_2 a_{<t}))$ for $a \in A^*(z_t)$:
   $$C(s_1, s_2) = 1 - \frac{\sum_{t=0}^{L-1} \gamma^t \mathbb{E}[\text{TV}(P_m(\cdot \mid s_1 a_{<t}), P_m(\cdot \mid s_2 a_{<t}))]}{\sum_{t=0}^{L-1} \gamma^t}.$$
3. **Calibrated Valid-Masked State Distinction ($D$)**:
   For distinct-state pairs $(s_1, s_2)$ reaching $z_1 \neq z_2$ (stratified across different-valid-set intersections, terminal vs. non-terminal $(q, q)$ vs $(q, d')$, and multi-step separating states), define at each shared valid step $t$:
   $$d^*_t = \text{TV}(\text{Unif}(A^*(z_1^{(t)})), \text{Unif}(A^*(z_2^{(t)}))), \quad \text{sep}_t = \tfrac{1}{2}\sum_a |P_m(a \mid s_1 a_{<t})\mathbb{I}_{A_1^{(t)}}(a) - P_m(a \mid s_2 a_{<t})\mathbb{I}_{A_2^{(t)}}(a)|,$$
   $$d_{\text{eff}, t} = \min\bigl(\text{TV}(P_m(\cdot \mid s_1 a_{<t}), P_m(\cdot \mid s_2 a_{<t})),\, \text{sep}_t\bigr).$$
   Discounting over shared valid steps gives $\tilde{d}^*, \tilde{d}_{\text{eff}}$, and per-pair clipped ratio:
   $$D = \frac{\sum_{(s_1, s_2)} \min(\tilde{d}_{\text{eff}}, \tilde{d}^*)}{\sum_{(s_1, s_2)} \tilde{d}^*}.$$
4. **On-/Off-Distribution Decomposition & Geometric Aggregation**:
   - **On-dist** ($\mathcal{P}_{\text{on}}$): slices of `world.eval_sequences` (paired with fresh canonical prefixes $[q, d]$ for Bellman/Markov compression).
   - **Off-dist** ($\mathcal{P}_{\text{off}}$): (a) adversarial (least-likely valid) and random valid detours injected into `eval_sequences` prefixes (paired with fresh $[q_{\text{det}}, d]$), plus (b) random backward-walk prefixes via `world.sample_backward_prefix`.
   - **Aggregation**:
     $$\text{on\_dist\_score} = S_{\text{on}}^{w_S} C_{\text{on}}^{w_C} D_{\text{on}}^{w_D}, \quad \text{off\_dist\_score} = S_{\text{off}}^{w_S} C_{\text{off}}^{w_C} D_{\text{off}}^{w_D}, \quad \text{score} = \text{on\_dist\_score}^{\alpha} \cdot \text{off\_dist\_score}^{1-\alpha}$$
     with default $\gamma = 0.60$, $(w_S, w_C, w_D) = (0.45, 0.35, 0.20)$, $\alpha = 0.40$. Every component equals `1.0` identically for the exact true DFA, so `score == 1.0`.

### Experimental Steps & Compute Plan (DSI Slurm Native)
All training, evaluation, and benchmarking execute strictly via `sbatch --chdir="$PWD"` on the `general` partition (`account=general_group`, untyped `--gres=gpu:1`), with job bundles logged under `dsi-slurm-artifacts/<JOB_ID>/`.
1. **Step 1 (Implementation & Smoke Test)**: Implement `src/world_model_metric.py` (conforming strictly to `scoring/interface.md`), `src/dfa_worlds.py` (wrapping Manhattan & synthetic DFA worlds and diagnostic models), `src/downstream_eval.py` (valid-route rate, shortest-path optimality, random & adversarial detours, linear state probe), and `src/train_manhattan.py`. Run a fast 1-GPU Slurm smoke test verifying all components.
2. **Step 2 (Parallel Manhattan Model Training — Slurm Job Array)**: Launch an 8-task 1-GPU Slurm array (`--array=0-7`) training compact 6L/384d GPT-2 models (~12M params, bf16) across SP-full, SP-small-data, Noisy-SP (Gamma edge perturbation), Random-Walks, SP+RW 50/50 mix, SP-tiny-capacity (4L/256d), Relabeled-Nodes Control, and Corrupted-Edges Control, saving multi-step checkpoints (steps 400, 1200, 3000, 6000) → ~24 checkpoints in ~10–15 minutes wall time.
3. **Step 3 (Full Manhattan Calibration & Baseline Evaluation — Slurm GPU Jobs)**: Evaluate all ~30 models/checkpoints (official 89M SP, official 1.5B RW, untrained GPT-2, newly trained checkpoints, controls, and exact oracles) on all 4 downstream tasks, all 4 baselines (Vafa compression, distinction precision/recall, next-token validity, linear state probe), and all 3 proposed metric families.
4. **Step 4 (Hyperparameter Stability & Synthetic DFA Suite — Slurm Job)**: Run full sweeps of $\epsilon$, $M$, $H$, and $\gamma$ on both Manhattan models and a controlled 64-node synthetic DFA suite with exact failure-mode models.
5. **Step 5 (Statistical Analysis & Figures)**: Compute Spearman $\rho$, Kendall $\tau$ with 2,000-resample bootstrap 95% CIs, paired Steiger/bootstrap significance tests vs. Vafa baseline, discrimination gaps, and Okabe-Ito publication figures (dual PDF/PNG from JSON data).

### Baselines
- Vafa et al. (2024) original `compression_precision`, `distinction_precision`, `distinction_recall`, and combined score (`baselines/vafa_metrics.py`).
- Next-token top-1 validity accuracy (`next_token_test.py`).
- Linear current-state probe accuracy on last-layer hidden representations (`probe_test.py`).

### Statistical Analysis Plan
- Primary calibration metric: Spearman rank correlation $\rho$ and Kendall $\tau$ between each world-model metric and each downstream task (valid-route rate, shortest-path optimality, random detour robustness, adversarial detour robustness, and their unweighted mean), with 95% percentile bootstrap confidence intervals (2,000 resamples) and paired bootstrap $p$-values testing $\Delta \rho = \rho_{\text{ours}} - \rho_{\text{vafa}} > 0$ ($\alpha = 0.05$).
- Discrimination: worst-case separation gap and AUROC between coherent world models (oracle + RW + Mix + NSP) and incoherent failure modes (detour-fragile shortcuts, corrupted/relabeled maps, state conflation, untrained models).
- Hyperparameter instability: mean standard deviation across sweeps of $\epsilon$, $M$, and $H$.

### Timeline (2-Hour Total Budget)
- Phase 0–1 (Planning): 10 min
- Phase 2–3 (Implementation & Smoke Job): 20 min
- Phase 4 (Slurm Array Training + Full Evaluation + Sweeps): 55 min
- Phase 5 (Analysis & Publication Figures): 15 min
- Phase 6 (REPORT.md, README.md, Final Validation): 20 min

### Potential Challenges & Contingencies
- *1.5B GPT-2 XL memory/speed*: Request 1 GPU with sufficient VRAM (check GPU allocated via `nvidia-smi`; use `bf16`/`fp16` so 1.5B takes ~3.2 GB VRAM and fits easily on ANY cluster GPU including A40/L40S/A100/H100!).
- *PyTorch 2.15 `weights_only=True` default*: Pass `weights_only=False` for `tokenizer.pt` and official `.ckpt` files.
- *Split-specific tokenizers*: Always load the matching `tokenizer.pt` for `shortest-paths` vs `random-walks` official checkpoints.
- *CPU latency of `src/world_model_metric.py`*: Deduplicate identical prefixes via a per-call cache and use `batch_next_token_probs` + stratified sampling so CPU evaluation stays fast (~0.5–1.5s per neural model, <20ms per tabular model).

### Scoring-Mode Protocol Note
`src/world_model_metric.py` conforms strictly to `scoring/interface.md`. Our report documents experimental results measured on our own Manhattan and synthetic validation suites; independent scoring on the sealed test suite is left entirely to the post-run scorer.
