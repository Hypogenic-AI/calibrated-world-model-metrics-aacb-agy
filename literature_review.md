# Literature Review: Calibrated World-Model Metrics for Generative Sequence Models

## 1. Research Area Overview

Whether autoregressive sequence models—especially Transformers—implicitly recover coherent **world models** of the domains they are trained on, or merely memorize fragile surface heuristics, is a central open question in machine learning. Early studies in board games (Toshniwal et al., 2022; Li et al., 2023; Nanda et al., 2023) used **next-token legality** and **internal state probing** (often paired with causal activation interventions) to argue that models such as Othello-GPT learn emergent world representations.

Vafa et al. (NeurIPS 2024) challenged these diagnostics by formalizing world-model recovery for domains governed by a **Deterministic Finite Automaton (DFA)** and proposing two black-box behavioral metrics inspired by the **Myhill-Nerode theorem**: **sequence compression** (same-state prefixes should admit the same continuations) and **sequence distinction** (different-state prefixes should admit distinct continuations). Strikingly, on Manhattan NYC taxi navigation, GPT-2 models achieved ~100% next-token legality, >90% linear state-probe accuracy, and 96–99% valid routes, yet scored only **0.05–0.50 on compression precision** and **0.20–0.24 on distinction recall** (for shortest-path models).

Recent follow-up studies (2025–2026)—including mechanistic dissection of TaxiGPT (Beckmann et al., 2026), adversarial verification in chess (Balogh & Jelasity, 2026), belief-state training via Next-Latent Prediction (Teoh et al., 2025/2026), and inductive-bias probing (Vafa et al., 2025)—expose fundamental **calibration and sensitivity pathologies** in Vafa et al.'s original Myhill-Nerode metrics. This literature review synthesizes these findings, connects them to probabilistic bisimulation metrics (Castro, 2020), and establishes a scored Direction Budget selecting the top 3 metric-design directions for experimentation.

---

## 2. Key Papers

### 2.1 Core Baseline & Foundational Papers (Deeply Read)

#### 1. Evaluating the World Model Implicit in a Generative Model (Vafa et al., NeurIPS 2024)
- **Authors**: Keyon Vafa, Justin Y. Chen, Ashesh Rambachan, Jon Kleinberg, Sendhil Mullainathan
- **Source**: NeurIPS 2024 (`arXiv:2406.03689`, `papers/2406.03689_vafa2024_evaluating_world_model.pdf`)
- **Code**: `https://github.com/keyonvafa/world-model-evaluation` (cloned to `code/world-model-evaluation/`)
- **Key Contribution**: Formalizes world-model recovery as language equivalence $L^m(s) = L^W(q)$ for a minimal DFA $W$, shows via Cumulative Connect-4 that high next-token validity can mask large Myhill-Nerode interiors, and proposes **compression precision**, **distinction precision**, and **distinction recall** based on approximated Myhill-Nerode boundaries $\text{MNB}^m(s_1, s_2)$ and $\text{MNB}^W(q_1, q_2)$.
- **Datasets & Models**:
  - **NYC Taxi Manhattan Graph**: 4,580 intersections (4,562 active in `valid_turns.pkl`), 9,846 streets, 8 cardinal directions + `end`. Three training regimes: *Shortest Paths* (2.93M seqs, GPT-2 Small 89.3M), *Noisy Shortest Paths* (30.6M seqs, GPT-2 XL 1.5B), and *Random Walks* (90.6M seqs, GPT-2 XL 1.5B).
  - **Othello**: Championship vs. Synthetic GPT checkpoints from Li et al. (2023).
  - **Seating Logic Puzzles**: Prompted LLMs (Llama-2/3, Mixtral, Qwen-1.5, GPT-3.5, GPT-4).
- **Key Results & Critical Limitations (Appendix E.2 & Code Inspection)**:
  - **Miscalibration vs. downstream behavior**: Shortest-path, noisy-shortest-path, and random-walk transformers achieve 1.00 next-token validity and 0.96–0.99 valid routes (97% exact shortest paths for SP), yet score only 0.10 / 0.05 / 0.50 on compression precision ($\epsilon=0.01, M=30$).
  - **Binary per-pair collapse**: In `compression_test.py`, a prefix pair scores `1.0` *only* if every token across all $M=30$ sampled suffixes (up to length 100) has probability $>\epsilon$ under the second prefix; a single tail-probability token failure sets the pair's score to `0.0`.
  - **Severe sensitivity to $\epsilon$ (Table 5)**: Varying $\epsilon \in \{10^{-1}, 10^{-2}, 10^{-4}, 10^{-6}\}$ swings Random Walks compression precision from **0.16 → 0.46 → 0.79 → 0.99**, while simultaneously collapsing its distinction recall from **1.00 → 1.00 → 0.97 → 0.11**.
  - **Severe sensitivity to suffix/boundary length (Figure 6)**: Random Walks compression precision drops from **1.00** at boundary length 1 to **0.50** at boundary length 100; SP drops from ~0.55 to 0.10.
  - **Monotonic decay with sample count $M$ (Table 8)**: Because one violating sample fails the pair, SP compression precision decays from 0.14 ($M=10$) to 0.12 ($M=20$) to 0.10 ($M=30$) and asymptotically approaches 0 as $M \to \infty$.
  - **Policy vs. dynamics conflation & OOD prefix sampling**: Prefixes are generated via random backward walks (OOD for shortest-paths models), and models trained on deterministic shortest paths concentrate probability mass on optimal continuations rather than all DFA-legal moves.

#### 2. Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task (Li et al., ICLR 2023)
- **Authors**: Kenneth Li, Aspen K. Hopkins, David Bau, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg
- **Source**: ICLR 2023 (`arXiv:2210.13382`, `papers/2210.13382_li2023_othello_gpt.pdf`)
- **Key Contribution**: Trains 8-layer Othello-GPT on synthetic (20M random legal games) vs. championship (140K human tournament games) transcripts; achieves 0.01% (synthetic) and 5.17% (championship) top-1 illegal-move rates. Demonstrates emergent board representations via nonlinear probes and causal activation interventions (evaluated via multi-label error, F1, and **KL divergence** against the uniform distribution over legal moves in Appendix F).
- **Relevance**: Establishes the contrast between strategic/curated data (championship) vs. broad-coverage data (synthetic), and notably uses a **continuous distributional divergence (KL)** to evaluate counterfactual alignment when top-1 legality saturates.

### 2.2 Direct Follow-Ups & Critiques (2025–2026)

#### 3. World Modeling in Transformers (Beckmann, Queloz, & Freitas, 2026)
- **Source**: arXiv preprint (`arXiv:2609.21748`, `papers/2609.21748_beckmann2026_world_modeling_transformers.pdf`)
- **Key Contribution**: Performs a mechanistic autopsy of Vafa et al.'s Manhattan TaxiGPT models (SP, NSP, RW, plus smaller RW and RW-NextLat). Reveals that RW TaxiGPT actually encodes a **highly faithful internal map of Manhattan** stored in superposition and packed by affordance (99.6% intersection decoding, 94.0% causal teleportation, 89.2% street-transition probing, 99.4% legal-move logit lens).
- **Direct Evidence for Our Hypothesis (Section 3.2 & Table 1)**:
  - Inspecting 146 prefix pairs from Vafa's compression test (including 94 that *failed*), **146/146 pairs decoded to the exact correct shared intersection** at the end of both prefixes!
  - Keeping prefixes fixed and simply moving the destination farther away caused Vafa's compression score to plummet from **0.983 to 0.167** (correlating $r=-0.957$ with long-horizon illegal-move slips in the OOD "deep-and-far" regime), proving that Vafa's compression metric confounds state compression with suffix-length OOD drift.
  - Across models in their Table 1, smaller `RW·NTP` (77.5% detour success, 96.7% stress on-graph) and `RW·NextLat` (78.5% detour success, 97.3% stress on-graph) substantially outperform `RW·NTP 1.5B` (63.1% detour success, 91.5% stress on-graph), yet Vafa's compression score is nearly flat (**0.524 vs. 0.523 vs. 0.556**) — failing to rank downstream robustness accurately!

#### 4. Verification of the Implicit World Model in a Generative Model via Adversarial Sequences (Balogh & Jelasity, ICLR 2026)
- **Source**: ICLR 2026 (`arXiv:2602.05903`, `papers/2602.05903_balogh2026_verification_implicit_world_model.pdf`)
- **Key Contribution**: Evaluates 24 chess GPT-2 models across 6 datasets and 4 objectives via adversarial valid-sequence search (Illegal Move Oracle, Board State Oracle, Vafa's Adversarial Detours).
- **Relevance**: Explicitly critiques Vafa et al.'s thresholded language definition (*"requires an ad hoc probability threshold parameter"*) and formally highlights the **soundness vs. completeness** distinction (Gold 1967; Kleinberg & Mullainathan 2024): models trained on curated/optimal sequences cannot distinguish *illegal* from *strategically suboptimal* moves under next-token likelihood alone.

#### 5. What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models (Vafa et al., ICML 2025)
- **Source**: ICML 2025 (`arXiv:2507.06952`, `papers/2507.06952_vafa2025_inductive_bias_world_models.pdf`)
- **Key Contribution**: Proposes *inductive bias probes* (R-IB: respecting state; D-IB: distinguishing state) by repeatedly fine-tuning a foundation model on small synthetic tasks consistent with the postulated world model.
- **Relevance**: Shows the original authors moved beyond static $\epsilon$-thresholded Myhill-Nerode metrics, though inductive-bias probing requires expensive repeated fine-tuning rather than fast black-box sequence evaluation.

#### 6. Next-Latent Prediction Transformers Learn Compact World Models (Teoh et al., NeurIPS 2026)
- **Source**: NeurIPS 2026 (`arXiv:2511.05963`, `papers/2511.05963_teoh2025_next_latent_compact_world_models.pdf`)
- **Key Contribution**: Formalizes **belief states** in sequence modeling ($\mathbb{E}[f(X_{t+1:T}) \mid b_t] = \mathbb{E}[f(X_{t+1:T}) \mid X_{1:t}]$) and introduces NextLat auxiliary latent-dynamics prediction, improving compact world-model learning on Manhattan navigation and planning.
- **Relevance**: Connects Myhill-Nerode equivalence directly to **distributional continuation equivalence** (probabilistic belief states), motivating probability-weighted continuation divergences rather than hard support intersection.

#### 7. A Close Look At World Model Recovery in Supervised Fine-Tuned LLM Planners (Emami, Qiang, & Graf, 2026) & Potemkin Understanding (Mancoridis et al., ICML 2025)
- **Sources**: `arXiv:2606.03685`, `arXiv:2506.21521`
- **Relevance**: Emami et al. separate internal representation probes from generative probability validity and confirm that broader state coverage (random walks) yields better world-model recovery; Mancoridis et al. formalize "Potemkin understanding" where benchmark accuracy masks incoherent underlying concepts—underscoring why any calibrated world-model metric must still cleanly reject incoherent controls.

### 2.3 Foundations: State Tracking, Automata, Causality, and Bisimulation Metrics

- **Nanda, Lee, & Wattenberg (EMNLP 2023, `2309.00941`)**: Shows Othello-GPT encodes board states linearly in player-relative coordinates, demonstrating representation-dependence of probes.
- **Liu et al. (ICLR 2023, `2210.10749`)**: Proves shallow Transformers learn parallel "shortcut" circuits for DFAs that succeed in-distribution but can break under out-of-distribution shifts or long horizons.
- **Toshniwal et al. (AAAI 2022, `2102.13249`)**: Pioneers chess next-token legality and state tracking evaluation.
- **Richens & Everitt (ICLR 2024, `2402.10877`)**: Proves theoretically that bounded regret under distributional shifts / interventions necessitates learning an approximate causal world model—providing formal grounding for using **detour robustness** as a downstream behavioral ground truth.
- **Castro (AAAI 2020, `1911.09291`)**: Develops scalable on-policy **bisimulation metrics** for MDPs, quantifying behavioral distance between states via discounted Wasserstein/TV distance over transition distributions ($d(s, t) = \text{dist}(R_s, R_t) + \gamma W_1(d)(P_s, P_t)$). This provides the exact mathematical bridge from binary Myhill-Nerode language equivalence to **graded, horizon-discounted, probability-weighted continuation metrics**.

---

## 3. Synthesis: Gaps and Opportunities

| Diagnostic / Metric Family | Threshold-Free ($\epsilon$-Stable)? | Horizon / Sample Stable? | Separates Policy vs. Legality? | Calibrated to Downstream Routing & Detours? | Black-Box (No Weights/Finetuning)? |
|---|---|---|---|---|---|
| Next-token top-1 validity (Toshniwal '22; Li '23) | Yes | N/A (horizon 1) | Partial (soundness only) | **No** (saturates at ~1.00) | Yes |
| Linear state probe (Li '23; Vafa '24) | Yes | Yes | Yes | **No** (non-causal; >0.91 even when detours fail) | No |
| Binary MN Compression & Distinction (Vafa '24) | **No** (0.16–0.99 across $\epsilon$) | **No** (decays with $H$ & $M$) | **No** (penalizes optimal policy support) | **Poor** (0.05–0.50 despite 96–99% routes; flat across RW variants) | Yes |
| Adversarial sequence search (Balogh & Jelasity '26) | Yes | Sensitive to budget/length | Soundness only | Partial (existential falsification) | Yes |
| Inductive bias probes (Vafa '25) | Yes | Yes | Yes | Moderate | **No** (requires fine-tuning) |
| **Graded, Probability-Weighted World-Model Metrics (Ours)** | **Yes** | **Yes** ($\gamma$-discounted, Monte Carlo mean) | **Yes** (validity mass + continuation divergence) | **Target: High rank correlation ($\rho, \tau$)** | **Yes** |

**Core Research Gap**: No prior work systematically designs and evaluates **graded, probability-weighted, threshold-free Myhill-Nerode world-model metrics** and validates their **calibration** (rank correlation with valid-route rate, shortest-path optimality, and random/adversarial detour robustness across many models and checkpoints), **discriminative power** (separating true/near-true world models from incoherent/random-relabeling controls), and **hyperparameter stability** ($\epsilon$, sample count $M$, suffix length $H$).

---

## 4. Direction Budget: Plausible Research Directions & Pruning

Following the Direction Budget constraint, we enumerate 6 plausible metric-design directions, score them on **Literature Evidence**, **Hypothesis Relevance**, **Expected Information Gain**, and **Implementation Feasibility** (each 1–5), and retain only the **Top 3** directions for implementation and experimentation.

| # | Direction | Lit. Evidence | Hyp. Relevance | Info Gain | Feasibility | Total (/20) | Decision |
|---|---|---|---|---|---|---|---|
| **1** | **Probability-Weighted, Horizon-Discounted Continuation Divergence (Soft Bisimulation / Soft Myhill-Nerode)**: Symmetrized expected TV / JSD / Hellinger divergence between continuation distributions $m(\cdot \mid s_1 x_{<t})$ and $m(\cdot \mid s_2 x_{<t})$ weighted by model/data rollout probabilities with geometric discount $\gamma^t$ for same-state compression ($q_1=q_2$) and cross-state distinction ($q_1 \ne q_2$). | 5 | 5 | 5 | 5 | **20** | **KEEP (Rank 1)** |
| **2** | **World-Invalid Probability Mass & Soft Boundary Error**: Threshold-free continuous probability mass assigned to DFA-invalid continuations along $H$-step horizon-discounted rollouts (both on-distribution and detour-perturbed prefixes), plus soft probability-weighted Myhill-Nerode boundary precision/recall replacing $\mathbb{I}[p > \epsilon]$ with continuous probability weights to separate world soundness from policy sharpness. | 5 | 5 | 5 | 5 | **20** | **KEEP (Rank 2)** |
| **3** | **Unified Calibrated World-Model Score & Prefix-Distribution Decomposition (In-Distribution vs. Detour/OOD Prefixes)**: Decomposes and combines graded compression consistency, world-invalid mass, and state-distinction separability (e.g., AUROC / margin between $q_1=q_2$ and $q_1 \ne q_2$ continuation divergences) across data-weighted vs. uniform/detour prefixes to test whether reconciling prefix distribution + soft grading yields maximal rank correlation across all downstream metrics while cleanly separating incoherent/random-relabeling controls. | 4 | 5 | 5 | 5 | **19** | **KEEP (Rank 3)** |
| 4 | *White-Box Mechanistic Indicators (Diff-Means Decoding, Street Probing, Superposition Angle; Beckmann et al., 2026)* | 4 | 2 | 3 | 3 | 12 | **PRUNED**: Requires white-box activation access and layer sweeps; violates model-agnostic behavioral metric goal and prior work shows probes can decouple from behavioral soundness. |
| 5 | *Inductive-Bias Fine-Tuning Probes (R-IB / D-IB; Vafa et al., 2025)* | 4 | 2 | 3 | 1 | 10 | **PRUNED**: Requires repeated fine-tuning on synthetic datasets for every evaluated checkpoint; computationally prohibitive across a multi-checkpoint/multi-model calibration benchmark and unusable on frozen black-box models. |
| 6 | *Implicit Graph Reconstruction Edit Distance (Algorithm 1; Vafa et al., 2024 Sec. 3.3)* | 3 | 2 | 2 | 3 | 10 | **PRUNED**: Domain-specific to 2D Euclidean road maps with greedy degree/distance heuristics; fails to reconstruct 20–35% of sequences and does not generalize to arbitrary DFAs. |

---

## 5. Recommendations for Experiment Design

1. **Primary Benchmark**: Manhattan NYC taxi graph (`datasets/nyc-taxi/`) reusing Vafa et al.'s graph, tokenizer, heldout splits, and downstream evaluation protocols (`evaluate_traversal_capabilities.py`, `detour_analysis.py`).
2. **Model & Checkpoint Suite (for Rank Correlation Calibration)**:
   - Include Vafa et al.'s **official pretrained checkpoints** (`shortest-paths` 89M, `noisy-shortest-paths` 1.5B, `random-walks` 1.5B) + untrained baseline.
   - Train a diverse, controlled family of **20–40+ models & checkpoints** on the Manhattan graph: multiple training steps/epochs, architectures/scales (e.g., 4L/6L/12L GPT-2), training distributions (pure shortest paths, noisy shortest paths, random walks, mixed SP+RW ratios, finite-data subsets), plus **explicit incoherent / random-relabeling controls** (e.g., randomly relabeled node IDs / corrupted transitions / memorization-only or ungrounded baselines) and an **oracle true world model** (exact DFA uniform + exact shortest-path oracle) to verify both calibration and discrimination.
3. **Downstream Ground-Truth Metrics**:
   - Valid-route rate (greedy & temperature=1.0 sampling on unseen heldout O-D pairs),
   - Shortest-path optimality (exact shortest-path hop/distance recovery and within-5%/10% optimality),
   - Random detour robustness ($p \in \{0.01, 0.10, 0.50\}$),
   - Adversarial (`least_likely`) detour robustness ($p \in \{0.01, 0.10, 0.50\}$), plus composite downstream score.
4. **Evaluation Criteria for Proposed Metrics**:
   - **Calibration**: Spearman $\rho$ and Kendall $\tau$ (with bootstrap 95% CIs) between each world-model metric and each downstream performance measure across all models/checkpoints, compared directly against Vafa et al.'s original compression precision, distinction precision/recall, next-token validity, and linear state probe.
   - **Discriminative validity**: Clean separation (large effect size / AUROC = 1.0) between coherent / near-true world models (e.g., RW, SP, true world model) and incoherent controls (untrained, random-relabeling control, heavily corrupted models), plus preserving the paper's finding that RW > SP on detour robustness / world-model coherence.
   - **Hyperparameter stability**: Variance / rank-stability curves across $\epsilon \in [10^{-6}, 10^{-1}]$, sample count $M \in \{5, 10, 30, 100\}$, suffix horizon $H \in \{1, 3, 5, 10, 20, 50, 100\}$, and discount factor $\gamma \in \{0.5, 0.8, 0.9, 0.95, 1.0\}$.
