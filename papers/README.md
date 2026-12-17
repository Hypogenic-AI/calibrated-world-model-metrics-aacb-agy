# Downloaded Papers

This directory contains academic papers relevant to **Calibrated World-Model Metrics: Reconciling High Task Accuracy with Myhill-Nerode Compression and Distinction Scores**.

## Core User-Specified Papers (Deeply Read)

1. **[Evaluating the World Model Implicit in a Generative Model](2406.03689_vafa2024_evaluating_world_model.pdf)**
   - **Authors**: Keyon Vafa, Justin Y. Chen, Ashesh Rambachan, Jon Kleinberg, Sendhil Mullainathan
   - **Year**: 2024 (NeurIPS 2024)
   - **arXiv**: [2406.03689](https://arxiv.org/abs/2406.03689)
   - **Code**: `https://github.com/keyonvafa/world-model-evaluation` (cloned to `code/world-model-evaluation/`)
   - **Relevance**: Baseline paper introducing DFA-based Myhill-Nerode sequence compression and sequence distinction metrics across Manhattan NYC taxi navigation, Othello, and logic puzzles. Demonstrates high next-token validity (~100%) and route validity (96–99%) alongside low compression precision (0.05–0.50), as well as strong sensitivity to $\epsilon$, boundary suffix length, and Monte Carlo sample count $M$ (Appendix E.2, Table 5, Table 8, Figure 6).

2. **[Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task](2210.13382_li2023_othello_gpt.pdf)**
   - **Authors**: Kenneth Li, Aspen K. Hopkins, David Bau, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg
   - **Year**: 2023 (ICLR 2023)
   - **arXiv**: [2210.13382](https://arxiv.org/abs/2210.13382)
   - **Code**: `https://github.com/likenneth/othello_world` (evaluation integration in `code/world-model-evaluation/othello_world/`)
   - **Relevance**: Foundational Othello-GPT paper comparing championship vs. synthetic training distributions via next-token legality, nonlinear board probes, and causal activation interventions (evaluated with error, F1, and KL divergence against uniform legal moves).

## Direct Follow-Ups, Critiques, and Extensions (2025–2026)

3. **[World Modeling in Transformers](2609.21748_beckmann2026_world_modeling_transformers.pdf)**
   - **Authors**: Pierre Beckmann, Matthieu Queloz, André Freitas
   - **Year**: 2026 (arXiv preprint)
   - **arXiv**: [2609.21748](https://arxiv.org/abs/2609.21748)
   - **Relevance**: Directly re-examines Vafa et al.'s Manhattan TaxiGPT models mechanistically. Shows that TaxiGPT (random walks) encodes a faithful superposed internal map of Manhattan (99.6% intersection decoding, 94.0% causal teleportation, 89.2% street probing), and critically proves that in 146/146 prefix pairs (including 94 pairs that failed Vafa's compression metric), both prefixes decoded to the exact right intersection—showing that Vafa's compression metric is confounded by suffix length and OOD rollout failures rather than state compression itself.

4. **[Verification of the Implicit World Model in a Generative Model via Adversarial Sequences](2602.05903_balogh2026_verification_implicit_world_model.pdf)**
   - **Authors**: András Balogh, Márk Jelasity
   - **Year**: 2026 (ICLR 2026)
   - **arXiv**: [2602.05903](https://arxiv.org/abs/2602.05903)
   - **Relevance**: Explicitly critiques Vafa et al.'s reliance on an ad hoc probability threshold $\epsilon$ to binarize a generative model's language, and highlights how curated/optimal training data conflates strategic preference with legality under next-token prediction.

5. **[What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models](2507.06952_vafa2025_inductive_bias_world_models.pdf)**
   - **Authors**: Keyon Vafa, Peter G. Chang, Ashesh Rambachan, Sendhil Mullainathan
   - **Year**: 2025 (ICML 2025)
   - **arXiv**: [2507.06952](https://arxiv.org/abs/2507.06952)
   - **Relevance**: Follow-up by Vafa et al. introducing inductive bias probes (R-IB and D-IB) as an alternative to static thresholded Myhill-Nerode tests, contrasting adaptation-based world-model evaluation against zero-shot behavioral metrics.

6. **[Next-Latent Prediction Transformers Learn Compact World Models](2511.05963_teoh2025_next_latent_compact_world_models.pdf)**
   - **Authors**: Jayden Teoh, Manan Tomar, Kwangjun Ahn, Edward S. Hu, Tim Pearce, Pratyusha Sharma, Akshay Krishnamurthy, Riashat Islam, Alex Lamb, John Langford
   - **Year**: 2025/2026 (NeurIPS 2026)
   - **arXiv**: [2511.05963](https://arxiv.org/abs/2511.05963)
   - **Relevance**: Formalizes belief states in sequence modeling (sufficient statistics of history for future continuation distributions) and trains NextLat transformers on Manhattan navigation, demonstrating a gap between detour robustness gains and Vafa's flat compression score.

7. **[A Close Look At World Model Recovery in Supervised Fine-Tuned LLM Planners](2606.03685_world_model_recovery_llm_planners.pdf)**
   - **Authors**: Patrick Emami, Nan Qiang, Peter Graf
   - **Year**: 2026 (arXiv preprint)
   - **arXiv**: [2606.03685](https://arxiv.org/abs/2606.03685)
   - **Relevance**: Contrasts internal-representation vs. generative-probability definitions of world model recovery and compares optimal-plan vs. random-walk training distributions in classical planning.

8. **[Potemkin Understanding in Large Language Models](2506.21521_mancoridis2025_potemkin_understanding.pdf)**
   - **Authors**: Marina Mancoridis, Keyon Vafa, Bec Weeks, Sendhil Mullainathan
   - **Year**: 2025 (ICML 2025)
   - **arXiv**: [2506.21521](https://arxiv.org/abs/2506.21521)
   - **Relevance**: Formalizes when benchmark accuracy fails to reflect coherent internal concepts ("Potemkin understanding") and motivates diagnostic metrics calibrated to behavioral coherence.

## Foundations: State Tracking, Automata, Causality, and Bisimulation Metrics

9. **[Emergent Linear Representations in World Models of Self-Supervised Sequence Models](2309.00941_nanda2023_emergent_linear_representations.pdf)**
   - **Authors**: Neel Nanda, Andrew Lee, Martin Wattenberg
   - **Year**: 2023 (EMNLP 2023)
   - **arXiv**: [2309.00941](https://arxiv.org/abs/2309.00941)
   - **Relevance**: Shows Othello-GPT linearly represents board state in player-relative coordinates ("mine/yours/empty"), clarifying probing nuances.

10. **[Transformers Learn Shortcuts to Automata](2210.10749_liu2023_transformers_shortcuts_automata.pdf)**
    - **Authors**: Bingbin Liu, Jordan T. Ash, Surbhi Goel, Akshay Krishnamurthy, Cyril Zhang
    - **Year**: 2023 (ICLR 2023)
    - **arXiv**: [2210.10749](https://arxiv.org/abs/2210.10749)
    - **Relevance**: Theoretical and empirical characterization of how finite-depth transformers represent DFAs via parallel "shortcut" circuits that can degrade out of distribution.

11. **[Chess as a Testbed for Language Model State Tracking](2102.13249_toshniwal2022_chess_state_tracking.pdf)**
    - **Authors**: Shubham Toshniwal, Sam Wiseman, Karen Livescu, Kevin Gimpel
    - **Year**: 2022 (AAAI 2022)
    - **arXiv**: [2102.13249](https://arxiv.org/abs/2102.13249)
    - **Relevance**: Pioneering next-token legality and state-tracking evaluation for sequence models trained on game transcripts.

12. **[Robust Agents Learn Causal World Models](2402.10877_richens2024_robust_agents_causal_world_models.pdf)**
    - **Authors**: Jonathan Richens, Tom Everitt
    - **Year**: 2024 (ICLR 2024)
    - **arXiv**: [2402.10877](https://arxiv.org/abs/2402.10877)
    - **Relevance**: Theoretical link between distributional-shift / detour robustness (regret bounds under interventions) and approximate world-model recovery.

13. **[Scalable Methods for Computing State Similarity in Deterministic Markov Decision Processes](1911.09291_castro2020_scalable_bisimulation_metrics.pdf)**
    - **Authors**: Pablo Samuel Castro
    - **Year**: 2020 (AAAI 2020)
    - **arXiv**: [1911.09291](https://arxiv.org/abs/1911.09291)
    - **Relevance**: Theoretical and algorithmic foundation for graded, horizon-discounted, policy-weighted behavioral equivalence (bisimulation) metrics—the exact probabilistic analog of Myhill-Nerode state equivalence.
