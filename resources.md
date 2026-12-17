# Resources Catalog

## Summary
This document catalogs all papers, datasets, pretrained checkpoints, code repositories, and environment assets gathered for **Calibrated World-Model Metrics: Reconciling High Task Accuracy with Myhill-Nerode Compression and Distinction Scores**.

---

## 1. Papers

Total papers downloaded: **13** (stored in `papers/`, with chunked PDFs in `papers/pages/` and detailed notes in `papers/README.md` and `literature_review.md`).

| # | Title | Authors | Year | File | Key Info |
|---|-------|---------|------|------|----------|
| 1 | Evaluating the World Model Implicit in a Generative Model | Vafa, Chen, Rambachan, Kleinberg, Mullainathan | 2024 | `papers/2406.03689_vafa2024_evaluating_world_model.pdf` | **Core baseline** (deeply read, all 29 pp): DFA/Myhill-Nerode compression & distinction metrics, NYC taxi benchmark, $\epsilon$/horizon/sample ablations. |
| 2 | Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task | Li, Hopkins, Bau, Viégas, Pfister, Wattenberg | 2023 | `papers/2210.13382_li2023_othello_gpt.pdf` | **Core baseline** (deeply read, all 17 pp): Othello-GPT, probes, causal interventions, KL divergence evaluation. |
| 3 | World Modeling in Transformers | Beckmann, Queloz, Freitas | 2026 | `papers/2609.21748_beckmann2026_world_modeling_transformers.pdf` | Mechanistic autopsy of Vafa's TaxiGPT; proves 146/146 compression-test prefix pairs localize correctly and compression is confounded by suffix-length OOD drift. |
| 4 | Verification of the Implicit World Model in a Generative Model via Adversarial Sequences | Balogh, Jelasity | 2026 | `papers/2602.05903_balogh2026_verification_implicit_world_model.pdf` | Critiques Vafa's ad hoc $\epsilon$ threshold; formalizes soundness vs. completeness and policy-vs-legality conflation. |
| 5 | What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models | Vafa, Chang, Rambachan, Mullainathan | 2025 | `papers/2507.06952_vafa2025_inductive_bias_world_models.pdf` | Follow-up by Vafa et al. proposing fine-tuning inductive bias probes (R-IB, D-IB). |
| 6 | Next-Latent Prediction Transformers Learn Compact World Models | Teoh et al. (MSR) | 2025/2026 | `papers/2511.05963_teoh2025_next_latent_compact_world_models.pdf` | Belief states as sufficient statistics for continuation distributions; NextLat benchmarked on Manhattan navigation. |
| 7 | A Close Look At World Model Recovery in Supervised Fine-Tuned LLM Planners | Emami, Qiang, Graf | 2026 | `papers/2606.03685_world_model_recovery_llm_planners.pdf` | Contrasts representation vs. generative-probability recovery across optimal vs. random-walk training data. |
| 8 | Potemkin Understanding in Large Language Models | Mancoridis, Vafa, Weeks, Mullainathan | 2025 | `papers/2506.21521_mancoridis2025_potemkin_understanding.pdf` | Formalizes disconnect between benchmark accuracy and coherent underlying concepts. |
| 9 | Emergent Linear Representations in World Models of Self-Supervised Sequence Models | Nanda, Lee, Wattenberg | 2023 | `papers/2309.00941_nanda2023_emergent_linear_representations.pdf` | Linear player-relative representations in Othello-GPT. |
| 10 | Transformers Learn Shortcuts to Automata | Liu, Ash, Goel, Krishnamurthy, Zhang | 2023 | `papers/2210.10749_liu2023_transformers_shortcuts_automata.pdf` | Theoretical/empirical analysis of Transformer shortcut solutions to DFAs. |
| 11 | Chess as a Testbed for Language Model State Tracking | Toshniwal, Wiseman, Livescu, Gimpel | 2022 | `papers/2102.13249_toshniwal2022_chess_state_tracking.pdf` | Pioneering next-token legality and state-tracking diagnostic. |
| 12 | Robust Agents Learn Causal World Models | Richens, Everitt | 2024 | `papers/2402.10877_richens2024_robust_agents_causal_world_models.pdf` | Theoretical link between distributional-shift/detour robustness and causal world-model recovery. |
| 13 | Scalable Methods for Computing State Similarity in Deterministic Markov Decision Processes | Castro | 2020 | `papers/1911.09291_castro2020_scalable_bisimulation_metrics.pdf` | Graded, horizon-discounted, policy-weighted bisimulation metrics (probabilistic analog of Myhill-Nerode equivalence). |

---

## 2. Datasets & Pretrained Checkpoints

Total dataset packages downloaded: **1 primary benchmark suite** (NYC Manhattan Taxi Graph & Traversal Sequences across 3 regimes + 2 official pretrained Vafa et al. checkpoints; excluded from git via `datasets/.gitignore`, reproducible via `datasets/nyc-taxi/download.sh`).

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| NYC Taxi Manhattan Graph & Shortest Paths | Official Google Drive (`keyonvafa/world-model-evaluation`) | 2.93M train, 29.6K heldout, 4,562 nodes, 9,705 edges, 19.7M pairs (~930 MB) | Next-token navigation, route planning, world-model evaluation | `datasets/nyc-taxi/shortest-paths/` | Complete graph dicts, `tokenizer.pt`, `all_pairs.pkl`, `shortest_paths.pkl`, `train_sequences.txt`, `heldout_sequences.txt`. Validated. |
| NYC Taxi Noisy Shortest Paths (eval + graph) | Official Google Drive (`keyonvafa/world-model-evaluation`) | 307.9K heldout seqs + graph/tokenizer (~53 MB) | Heldout evaluation & detour testing | `datasets/nyc-taxi/noisy-shortest-paths/` | Graph dicts, `tokenizer.pt`, `heldout_sequences.txt` downloaded. Full 4.9 GB train split available via `gdown` or on-the-fly Gamma edge-weight perturbation. |
| NYC Taxi Random Walks (eval + graph) | Official Google Drive (`keyonvafa/world-model-evaluation`) | 908.1K heldout seqs + graph/tokenizer (~147 MB) | Heldout evaluation & detour testing | `datasets/nyc-taxi/random-walks/` | Graph dicts, `tokenizer.pt`, `heldout_sequences.txt` downloaded. Arbitrary-scale random walks can also be generated directly from `valid_turns.pkl`. |
| Official Pretrained `shortest-paths` GPT-2 Small | Official Google Drive | 1.07 GB (89.3M params, 12L/768d/12h) | Exact Vafa et al. baseline checkpoint | `datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt` | Verified load (`weights_only=False`) & forward pass (1.000 exact match on sample heldout sequence). |
| Official Pretrained `random-walks` GPT-2 XL | Official Google Drive | 17.82 GB (1.5B params, 48L/1600d/25h) | Exact Vafa et al. flagship baseline checkpoint | `datasets/nyc-taxi-ckpts/random-walks/model.ckpt` | Downloaded completely; pair with `datasets/nyc-taxi/random-walks/tokenizer.pt`. |
| Sample Data Catalog | Extracted locally | <5 KB | Documentation | `datasets/nyc-taxi/samples/samples.json` | Schema, counts, and sample sequences committed to git. |

See `datasets/README.md` for full loading snippets, schema, and download instructions.

---

## 3. Code Repositories

Total repositories cloned: **1** (user-specified official baseline, which also bundles Othello-GPT evaluation code).

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| `world-model-evaluation` | `https://github.com/keyonvafa/world-model-evaluation` | Official Vafa et al. (2024) implementation: Manhattan graph/data, GPT-2 training, compression/distinction tests, traversal & detour evaluation, probes, map reconstruction, and Othello-GPT evaluation | `code/world-model-evaluation/` | Inspected all core scripts; verified loading `model.py` + `shortest-paths/model.ckpt` in `.venv` (requires `weights_only=False` on PyTorch $\ge 2.6$). |

See `code/README.md` for detailed file-by-file documentation and compatibility notes.

---

## 4. Isolated Python Environment

- **Virtual Environment**: `.venv` (Python 3.12.16, managed via `uv` and workspace-local `pyproject.toml`).
- **Installed Core Packages**: `torch==2.15.0+cu132`, `transformers==5.27.1`, `pytorch-lightning==2.6.6`, `numpy`, `scipy`, `scikit-learn`, `pandas`, `networkx`, `matplotlib`, `seaborn`, `tqdm`, `pypdf`, `requests`, `arxiv`, `httpx`, `gdown`.

---

## 5. Resource Gathering Notes

- **Search Strategy**: Tested local `paper-finder` (not running at `localhost:8000`), then executed systematic manual citation-chasing via OpenAlex API (scanning all 251 papers citing Vafa et al. 2024 across keywords `Myhill-Nerode`, `compression`, `distinction`, `Manhattan`, `metric`, `DFA`) plus targeted arXiv API queries for world-model evaluation, Othello-GPT, and bisimulation metrics.
- **Selection Criteria**: Prioritized both user-specified foundational papers (`2406.03689`, `2210.13382`), direct 2025–2026 critiques/follow-ups on Manhattan TaxiGPT and Myhill-Nerode verification (`2609.21748`, `2602.05903`, `2511.05963`, `2507.06952`, `2606.03685`, `2506.21521`), and mathematical foundations (`1911.09291`, `2402.10877`, `2210.10749`, `2309.00941`, `2102.13249`).
- **Challenges & Workarounds**:
  1. `noisy-shortest-paths/model.ckpt` (17 GB) hit Google Drive's public download quota after downloading `random-walks/model.ckpt` (17.82 GB) and `shortest-paths/model.ckpt` (1.07 GB). *Workaround*: We already have the two extreme official regimes (`shortest-paths` and `random-walks`), plus the full Manhattan graph and `noisy-shortest-paths` heldout data, allowing the experiment runner to train noisy-shortest-paths models (and many multi-checkpoint/control variants) directly on cluster GPUs.
  2. Othello-GPT's original Google Drive checkpoint link returned HTTP 404. *Workaround*: Manhattan NYC taxi is the primary dataset specified in the hypothesis; Othello engine code (`othello_world/data/othello.py`) is locally available if a secondary synthetic domain check is added later.
  3. PyTorch 2.15 defaults `torch.load(..., weights_only=True)`, which breaks Vafa's original `utils.py` on pickled `SimpleTokenizer` and Lightning checkpoints. *Workaround*: Verified and documented `weights_only=False` across `code/README.md` and `datasets/README.md`.

---

## 6. Recommendations for Experiment Design

1. **Primary Benchmark**: Manhattan NYC taxi graph (`datasets/nyc-taxi/`), combining:
   - Official pretrained Vafa et al. models (`shortest-paths` 89M, `random-walks` 1.5B) + untrained baseline;
   - A controlled multi-model, multi-checkpoint suite (~25–40 checkpoints) trained from scratch on the Manhattan graph spanning: training progression (early → converged checkpoints), training distributions (shortest-paths, noisy shortest-paths, random walks, SP+RW mixtures, subsampled data), model capacities, **incoherent / random-relabeling controls** (e.g., randomly permuted node labels / corrupted edge transitions), and an exact **true world model oracle**.
2. **Baseline Metrics to Reproduce & Compare**:
   - Vafa et al. (2024) original `compression_precision`, `distinction_precision`, `distinction_recall` (across $\epsilon$, $M$, suffix length $H$);
   - Next-token top-1 validity (`next_token_test.py`);
   - Linear current-state probe accuracy (`probe_test.py`).
3. **Top-3 Proposed Metric Families (from Direction Budget in `literature_review.md`)**:
   - **Direction 1**: Probability-weighted, horizon-discounted continuation divergence (soft bisimulation / soft Myhill-Nerode compression & distinction using bounded TV/JSD/Hellinger with $\gamma^t$ discounting).
   - **Direction 2**: World-invalid probability mass along $H$-step discounted rollouts + threshold-free soft boundary precision/recall separating soundness from policy sharpness.
   - **Direction 3**: Unified calibrated world-model score & prefix-distribution decomposition (in-distribution data-weighted vs. detour/off-policy prefixes, combining graded compression, invalid mass, and contrastive state-distinction separability).
4. **Validation Criteria**:
   - Higher Spearman $\rho$ / Kendall $\tau$ rank correlation with downstream valid-route rate, shortest-path optimality, and random/adversarial detour robustness across all models & checkpoints;
   - Strong discrimination between coherent models and incoherent/random-relabeling controls (preserving RW vs. SP vs. control ordering);
   - Stability across $\epsilon$ (threshold-free or invariant), Monte Carlo sample count $M$, and suffix length $H$.
