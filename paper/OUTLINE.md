# Paper Outline: Calibrated World-Model Metrics

## Working Title
Calibrated World-Model Metrics: Reconciling High Task Accuracy with Myhill-Nerode Compression and Distinction Scores

## Author
NeuriCo

## Section Skeleton & Evidence Mapping

### 1. Abstract (150–250 words)
- Context/Problem: Evaluating implicit world models in generative sequence models; Vafa et al. (2024) report 96–99% valid routes and ~100% next-token legality yet 0.05–0.50 Myhill-Nerode compression on Manhattan taxi GPT-2 models.
- Gap: Binary per-pair collapse, threshold sensitivity ($\epsilon$), horizon decay ($H$), probability blindness, and control inversions (untrained models scoring 1.000).
- Approach: Introduce `CalibratedWM`, a fast, black-box, threshold-free, probability-weighted, horizon-discounted metric unifying Soundness, Soft Myhill-Nerode Compression, and Valid-Grounded State & Terminal Distinction under unbiased regime-level chance-calibrated survival $\rho(\bar{\mu}, \bar{\mu}_{\text{unif}})$, split across on-distribution and strictly off-shortest-path off-distribution regimes via the parameter-free Joint Coherence Product.
- Key Results: Exact `1.000` on True DFA, `0.000` on uniform and sharp 1-hot random policies; lifts Manhattan goal-directed calibration from Vafa's $\rho = +0.109$ to $+0.676$ ($p=0.010$ vs. Vafa compression, $p=0.001$ vs. Vafa combined; `SoftMN` $+0.711$, `On-Dist WM` $+0.777$, `Calibrated Distinction` $+0.807$) and Synthetic DFA calibration from $+0.331$ to $+0.727$; perfect discrimination (`AUROC = 1.000`) on Manhattan across `CalibratedWM`, `Off-Dist WM`, and `SoftMN` (vs. Vafa compression `0.333`, next-token validity `0.702`); slashes hyperparameter instability by $71\times$–$\infty\times$; correlates with detour impossible-street rate at $\rho = +0.948$.
- Significance: Resolves the core scientific puzzle: Vafa et al.'s official 1.5B Random-Walks model (`0.957`) suffers primarily from binary-scoring artifacts, whereas the 89M Shortest-Paths model (`0.180`, `+0.473` detour gap) exhibits real off-distribution fragility masked by 100% next-token legality.

### 2. Introduction (`sections/introduction.tex`)
- Hook & Importance: World models vs. surface heuristics in autoregressive sequence models (Li et al., 2023; Vafa et al., 2024; Richens & Everitt, 2024).
- Gap: Two extremes — saturating local/white-box probes (next-token legality, linear probes) vs. brittle binary Myhill-Nerode metrics (five pathologies + empirical anomalies from Beckmann et al., 2026 and Balogh & Jelasity, 2026).
- Core Question: Is the disconnect between ~96–99% valid routes and 0.05–0.50 compression an artifact of binary scoring or a real world-model failure?
- Approach: `CalibratedWM` three-pillar architecture + unbiased regime-level chance-calibrated survival + strict off-SP decomposition (`\figref{fig:gap_decomposition}`).
- Quantitative Preview: Specific Spearman $\rho$, AUROC, stability gains, and official 1.5B RW vs. 89M SP decomposition.
- Contribution Bullets (4 action-verb items).

### 3. Related Work (`sections/related_work.tex`)
- Theme 1: Evaluating Implicit World Models in Sequence Models (Toshniwal et al., 2022; Li et al., 2023; Nanda et al., 2023; Vafa et al., 2024; Vafa et al., 2025; Emami et al., 2026).
- Theme 2: Critiques of Myhill-Nerode Metrics and Potemkin Understanding (Beckmann et al., 2026; Balogh & Jelasity, 2026; Mancoridis et al., 2025; Liu et al., 2023).
- Theme 3: Probabilistic Bisimulation, Belief States, and Causal World Models (Castro, 2020; Teoh et al., 2026; Richens & Everitt, 2024).

### 4. Methodology (`sections/methodology.tex`)
- Problem Formulation & Five Pathologies of Binary Myhill-Nerode Metrics.
- Unbiased Regime-Level Chance-Calibrated Survival ($\rho(\bar{\mu}, \bar{\mu}_{\text{unif}})$) and why averaging before clamping removes Jensen bias on sharp collapses.
- Three Orthogonal Pillars:
  - Pillar 1: Chance-Calibrated Horizon-Discounted Soundness ($S_r = \rho_r^2$) + exact geometric-horizon failure-rate bound ($\bar{\mu}/(1-\gamma)$) + Rao-Blackwellization at $t \in \{0, 1\}$ with $\gamma = 0.50, H_{\text{eff}} = \min(H, 5)$.
  - Pillar 2: Unbiased Chance-Calibrated Valid-Masked Soft Myhill-Nerode Compression ($C_r = \min(\rho_{1,r}, \rho_{2,r})^2 \overline{\text{ov}}_{\text{valid}, r}$, $K_C = 1.0$).
  - Pillar 3: Unbiased Chance-Calibrated Valid-Grounded State & Terminal Distinction ($D_{\text{state}} = (\rho_1 \rho_2) D_{\text{state, raw}}$, $T_{\text{term}} = \rho_{\text{term}}^2 \overline{T}_{\text{raw}}$, $D = D_{\text{state}}^{0.55} T_{\text{term}}^{0.45}$).
- Strict Off-Shortest-Path Probe Construction & Joint Coherence Product Aggregation (`\algref{alg:calibrated_wm}`).
- Formal Properties (Exact `1.0` on True DFA including dead-end sinks; `0.0` on Uniform & Zero-Knowledge Sharp 1-Hot Policies; exact algebraic factorization).
- Experimental Setup: Manhattan NYC Taxi Graph (4,562 nodes, 9,705 edges, 41 models across official, 12M scratch, 89M fine-tuned ladder, oracles, diagnostic failure modes) + 64-node Synthetic DFA (15 models) + 4 downstream tasks + baselines + statistical bootstrap protocol.

### 5. Results (`sections/results.tex`)
- 5.1 Downstream Calibration & Discriminative Validity on Manhattan (`\tabref{tab:manhattan_neural}`, `\tabref{tab:manhattan_goal}`, `\figref{fig:calibration_bars}`, `\figref{fig:calibration_scatter}`).
- 5.2 Separating Metric Artifacts from Genuine OOD Incoherence (`\tabref{tab:gap_decomp}`, `\figref{fig:gap_decomposition}`, `\figref{fig:training_progression}`).
- 5.3 Hyperparameter Stability Sweeps (`\tabref{tab:stability}`, `\figref{fig:hyperparam_stability}`).
- 5.4 Failure-Rate Bound, Impossible-Street Validation & Map-Reconstruction Audit (`\figref{fig:failure_bound}`).
- 5.5 Cross-DFA Generalization, Synthetic Failure Modes & CPU Verification (`\tabref{tab:synthetic_dfa}`).
- 5.6 Aggregation & Exponent Ablation Study (`\tabref{tab:ablation}`).

### 6. Discussion (`sections/discussion.tex`)
- Answering the Core Scientific Question (Artifact vs. Real Incoherence).
- Why Unbiased Regime-Level Survival Matters (Jensen bias, clipping saturation, anchor leakage).
- Why Original Binary Compression Inverts Controls.
- Limitations (single primary real-world domain, NSP official checkpoint quota, 1.5B Vafa sweep trial budget, 12M convergence regime) and Broader Implications.

### 7. Conclusion (`sections/conclusion.tex`)
- Concise summary of contributions, quantitative takeaways, and future directions (stochastic/POMDP world models, checkpoint selection during planning-model training).

### Appendix (`appendix/appendix.tex`)
- Full 41-model Manhattan breakdown table (`\tabref{tab:full_manhattan}`).
- Synthetic 15-model full breakdown table (`\tabref{tab:full_synthetic}`).
- Map-reconstruction log audit & implementation/hyperparameter summary.

## Figure Plan (All Regenerated from `paper_draft/figures/data/*.json`)
1. `fig1_calibration_comparison.{pdf,png}` — Grouped bar chart with 95% bootstrap CIs (34 real Manhattan GPT-2 models across 4 downstream tasks + Mean). Full width (`0.98\linewidth`).
2. `fig2_calibration_scatter.{pdf,png}` — 2-panel scatter comparing Vafa Compression vs. CalibratedWM against downstream composite (40 goal-directed Manhattan models). Full width (`0.98\linewidth`).
3. `fig3_gap_decomposition.{pdf,png}` — Grouped bar chart of 10 representative models separating Vafa Compression, On-Dist WM, Off-Dist WM, and Adversarial Detour Success. Full width (`0.98\linewidth`).
4. `fig4_training_progression.{pdf,png}` — 3-panel line plot across training steps (0.4k–6k) for 4 12M regimes (Downstream Composite, CalibratedWM, Vafa Compression). Full width (`0.98\linewidth`).
5. `fig5_hyperparam_stability.{pdf,png}` — 3-panel sweep across $\epsilon$ (log), $M$, and $H$ for 3 real Manhattan GPT-2 models (Ours solid vs. Vafa dashed). Full width (`0.98\linewidth`).
6. `fig6_failure_bound.{pdf,png}` — 2-panel scatter: empirical detour failure vs. implied horizon-2 chance-calibrated failure, and empirical detour impossible-street rate vs. $\bar{\mu}_{\text{off}}$. Full width (`0.95\linewidth`).
