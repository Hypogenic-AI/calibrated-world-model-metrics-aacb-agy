# Paper Outline: What Does a World-Model Metric Add Beyond Next-Token Validity? Simple Baselines, Held-Out Failure Tests, and Theory

## Title
What Does a World-Model Metric Add Beyond Next-Token Validity? Simple Baselines, Held-Out Failure Tests, and Theory

## Author
NeuriCo

## Section 1: Abstract (180-220 words)
- Problem statement: Evaluating whether autoregressive sequence models learn coherent internal world models (rather than surface shortcuts) is central to reliable planning. Myhill-Nerode tests (Vafa et al., 2024) diagnose world-model gaps but suffer from hyperparameter fragility and policy-sharpness penalties.
- Core question: Once plain next-token validity is measured fairly on off-route detour prefixes and paired with an arrival check, what does a richer black-box world-model metric actually add?
- Approach: We reconcile Vafa et al.'s 1.5B compression benchmark, establish a strict family-level design vs. held-out benchmark (32 held-out Manhattan models including 22 newly fine-tuned 89M checkpoints, two unseen synthetic DFA topologies, and six unseen failure modes), prove four theoretical results (goal-diverse identifiability, quantitative rollout/coverage bounds, validity-blind taxonomy & 4-pillar minimality, and Castro bisimulation equivalence), and freeze a zero-free-parameter, order-6 Hill-gated 4-pillar metric (\ours) strictly on the design set.
- Key results:
  1. Vafa 1.5B RW compression discrepancy fully reconciled (0.950 -> 0.483 +/- 0.065 vs. 0.50 in Table 1; SP 89M 0.050 vs. 0.10).
  2. On held-out coherent neural models (n=22), \ours achieves mean Spearman rho = +0.465 (95% CI [+0.116, +0.745]; +0.532 at n=23 with SP Oracle), matching or edging out off-route validity + arrival (+0.446, p=0.612) and beating Vafa Combined (+0.313) and white-box linear probing (+0.278), while simple baselines remain 5.8x cheaper (610 vs. 3,509 queries).
  3. On unseen held-out failures, every simple validity baseline achieves only 0.750 AUROC (0.500 on validity-blind failures, <=0.000 worst-case margin) and passes at most 5/8 named disagreement tests, whereas frozen \ours achieves 1.000 AUROC across all 24 coherent vs. 8 failure models (+0.992 Manhattan and +1.000 synthetic validity-blind margins), passes 8/8 tests, and achieves near-zero hyperparameter instability (std <= 1.6e-4).
- Significance: Clarifies exactly when lightweight validity diagnostics suffice and provides a theoretically grounded, zero-free-parameter certification metric when structural world-model coherence matters.

## Section 2: Introduction (`sections/introduction.tex`)
- Hook: Autoregressive models trained on navigation or games often achieve near-100% next-token legality and valid routes while failing under simple detours (Vafa et al., 2024; Li et al., 2023).
- Importance: Distinguishing genuine internal world models from brittle surface heuristics is foundational for safe planning under distributional shift (Richens & Everitt, 2024).
- Gap: Binary Myhill-Nerode tests (Vafa et al., 2024) conflate long-horizon OOD drift with policy sharpness (Beckmann et al., 2026; Balogh & Jelasity, 2026). Yet a critical methodological question remains unanswered: once next-token validity is measured fairly on off-route prefixes and paired with an arrival check, what (if anything) does a richer black-box world-model metric actually add?
- Approach: Resolve the Vafa 1.5B discrepancy first; construct a strict family-level design vs. held-out benchmark with 22 strong newly fine-tuned 89M checkpoints, unseen DFA worlds, and unseen validity-blind failure modes; build a complexity ladder L0->L5; prove formal identifiability, rollout, minimality, and bisimulation theorems; freeze a zero-free-parameter, order-6 Hill-gated 4-pillar metric (\ours) strictly on the design set.
- Quantitative preview: Coherent calibration rho = +0.465 (n=22) / +0.532 (n=23) vs. +0.446 / +0.516 for Off-Val+Arr; all-goal rho = +0.326 vs. +0.006; perfect 1.000 AUROC (vs. 0.750 / 0.500); +0.992 Manhattan / +1.000 synthetic validity-blind margins; 8/8 named tests (vs. 5/8); 5.2x fewer queries than Vafa (3,509 vs. 18,366) with std = 0.000054 across sweeps.
- Contributions (4 crisp bullets with action verbs).

## Section 3: Related Work (`sections/related_work.tex`)
- Theme 1: Behavioral and Myhill-Nerode world-model evaluation (Vafa et al., 2024; Balogh & Jelasity, 2026; Mancoridis et al., 2025).
- Theme 2: Probing, mechanistic dissection, and inductive-bias tests (Toshniwal et al., 2022; Li et al., 2023; Nanda et al., 2023; Beckmann et al., 2026; Vafa et al., 2025; Emami et al., 2026).
- Theme 3: State tracking, belief states, causality, and bisimulation metrics (Liu et al., 2023; Richens & Everitt, 2024; Teoh et al., 2026; Castro, 2020; Gold, 1967; Kleinberg & Mullainathan, 2024).

## Section 4: Theoretical Foundations & Metric Design (`sections/methodology.tex`)
- 4.1 Formal Setup: Goal-conditioned DFA navigation world W = (Q, Sigma, delta, end), legal set A*(q,d), invalid mass mu_0(s), valid-conditioned kernel \tilde{P}_m.
- 4.2 Identifiability & Failure of Thresholded Recovery: Summary of Prop. 2.2 (single-destination unidentifiability), Theorem 2.3 (full recovery under goal diversity), Theorem 2.4 (three provable pathologies of epsilon-thresholded MN recovery).
- 4.3 Quantitative Rollout Bounds & Prefix Coverage: Theorem 3.1 (exact survival identity & two-sided finite/geometric bounds), Theorem 3.2 (prefix distribution coverage & concentrability converse), Theorem 3.3 (quantitative link and impossibility from invalid mass alone).
- 4.4 Validity-Blind Failures & Minimal Four-Pillar Basis: Theorem 4.1 (four validity-blind failure classes), Theorem 4.2 (mutual independence / minimality & joint closure of {S, T, \tilde{C}, G}), Lemma 4.2a (degree-invariant excess-over-max node realizability), Proposition 4.3 (order-6 Hill gate & diagonal-identity-calibrated geometric-mean core).
- 4.5 Bisimulation Metric Equivalence: Definition 5.1 & Theorem 5.2 (Castro bisimulation contraction, exact binary MN kernel, and gamma^H truncation bound).
- 4.6 Frozen Zero-Free-Parameter Four-Pillar Metric (\ours) & Complexity Ladder (L0-L5): Concise algorithmic description + Algorithm 1 pseudocode.
- 4.7 Experimental Setup & Strict Design vs. Held-Out Split: Manhattan NYC taxi graph, 22 newly fine-tuned 89M checkpoints (DetRec, SP+RW, DAgger, Corrupt-Offroute), two unseen synthetic DFAs (grid_10x10_asym, random_digraph_80), six unseen held-out failure classes, baselines, downstream metrics, and paired bootstrap protocol (B=2,500).

## Section 5: Results (`sections/results.tex`)
- 5.1 Reconciling Vafa et al. (2024) 1.5B Compression (Table 1 + Figure 1: `fig1_vafa_reconciliation.pdf`).
- 5.2 Held-Out Coherent Calibration vs. Simple Baselines (Table 2 + Figure 2: `fig2_heldout_calibration.pdf`).
- 5.3 Held-Out Failure Discrimination, Ablation Ladder, & Synthetic DFAs (Table 3 + Figure 3: `fig3_failure_margin.pdf`).
- 5.4 Named Disagreement Test Suite (Table 4 + Figure 4: `fig4_named_test_suite.pdf`).
- 5.5 Numerical Verification of Theory (Figure 5: `fig5_theory_verification.pdf` + Table 5 orthogonality matrix).
- 5.6 Query Cost, Free Parameters, and Hyperparameter Stability (Table 6 + Figure 6: `fig6_hyperparam_stability.pdf`).

## Section 6: Discussion (`sections/discussion.tex`)
- Practical regime split: when lightweight (on_route_validity, off_route_validity_with_arrival) suffices vs. when to upgrade to \ours.
- Why order-6 Hill gating and excess-over-max realizability resolve both sparse-graph conflation and coherent-band calibration tax.
- Honest limitations: narrow detour cluster among fine-tuned 89M models; adversarial/algorithmic vs. natural validity-blind failures; deterministic DFA scope vs. stochastic MDPs/continuous worlds.

## Section 7: Conclusion (`sections/conclusion.tex`)
- Summary of reconciliation, empirical findings, and theory.
- Actionable recommendation and concrete future directions (natural LLM failure discovery, Wasserstein/Kantorovich stochastic extension).

## Appendix (`appendix/appendix.tex`)
- Appendix A: Full proofs of Theorems 2.3–5.2, Lemma 4.2a, and Proposition 4.3 (condensed, rigorous, self-contained).
- Appendix B: Strict Design-Set Ablation Results (28 Round-1 Manhattan models + 8x8 grid + dense 6x6 grid) justifying the freeze without held-out leakage.
- Appendix C: Complete Per-Model Held-Out Manhattan Breakdown (all 32 models with every pillar and downstream score) and Fine-Tuning Details.
- Appendix D: Protocol Verification, Edge Cases, and Compute Provenance.

## Figure Plan (All Regenerated from JSON in `paper_draft/figures/data/` via `paper_draft/figures/scripts/render_paper_figures.py`)
1. `fig1_vafa_reconciliation` (Full width `0.88\linewidth`, figsize `[7.6, 4.5]`): Grouped bar chart with ±SE error bars & hatches from `results/vafa_15b_reconciliation.json`.
2. `fig2_heldout_calibration` (Full width `0.98\linewidth`, figsize `[11.8, 4.7]`, 2 panels): Left horizontal bar chart with 95% bootstrap CIs (`n=23` coherent vs `n=31` all goal); Right scatter of frozen \ours vs downstream composite (`n=31` goal models). Data from `results/round2_analysis_summary.json` & `results/heldout_manhattan_all.json`.
3. `fig3_failure_margin` (Full width `0.95\linewidth`, figsize `[9.8, 4.9]`): Grouped hatched bar chart of scores on 2 strong coherent vs 5 held-out failures on Manhattan. Data from `results/heldout_manhattan_all.json`.
4. `fig4_named_test_suite` (Full width `0.90\linewidth`, figsize `[8.8, 5.2]`): Annotated colorblind-safe diverging heatmap (`RdBu`) with exact margins and PASS/FAIL labels across 8 tests × 6 metrics. Data from `results/round2_analysis_summary.json`.
5. `fig5_theory_verification` (Full width `0.96\linewidth`, figsize `[11.2, 4.5]`, 2 panels): Left Theorem 3.1 bounds vs noise eps; Right Theorem 5.2 log-scale contraction error vs horizon H. Data from `results/theory_numerical_checks.json`.
6. `fig6_hyperparam_stability` (Full width `0.82\linewidth`, figsize `[7.2, 4.5]`): Grouped hatched bar chart of mean score std across epsilon, M, and H sweeps on held-out `grid_10x10_asym`. Data from `results/heldout_synthetic_and_sweeps.json`.
