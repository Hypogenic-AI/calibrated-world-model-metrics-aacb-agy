# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-12-17T04:27:21.429472Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `scoring/results.json`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
- **Phase completed**: `resource_finder` (Phase 1: literature review, baseline repo cloning, dataset/checkpoint acquisition, environment setup, and Direction Budget ranking).
- **Key findings & evidence paths**:
  - **Environment**: Isolated `.venv` (Python 3.12.16, workspace `pyproject.toml`) with `torch==2.15.0+cu132`, `transformers==5.27.1`, `pytorch-lightning==2.6.6`, `numpy`, `scipy`, `scikit-learn`, `networkx`, `matplotlib`, `seaborn`, `gdown`, `pypdf`.
  - **Baseline repo**: Cloned `https://github.com/keyonvafa/world-model-evaluation` to `code/world-model-evaluation/` (documented in `code/README.md`). Verified loading `SimpleTokenizer` + `GPT2Model` + official `shortest-paths/model.ckpt` (1.000 next-token match on sample heldout sequence). **Important compatibility note**: PyTorch 2.15 requires `weights_only=False` in `torch.load` for `tokenizer.pt` and `model.ckpt`, and `GPT2Config` needs explicit `eos_token_id=tokenizer.word_to_id['end']`.
  - **Datasets & checkpoints** (`datasets/README.md`, excluded from git via `datasets/.gitignore`):
    - Full Manhattan NYC taxi `shortest-paths` split (`datasets/nyc-taxi/shortest-paths/`: 4,562 nodes, 9,705 edges, 19.7M pairs, 20.4M shortest paths, 2.93M train seqs, 29.6K heldout seqs) + `noisy-shortest-paths` & `random-walks` graph dicts, tokenizers, and heldout seqs (308K / 908K).
    - Two official pretrained Vafa et al. checkpoints downloaded locally: `datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt` (1.07 GB, GPT-2 Small 89.3M, verified) and `datasets/nyc-taxi-ckpts/random-walks/model.ckpt` (17.82 GB, GPT-2 XL 1.5B).
  - **Literature (`literature_review.md`, 13 PDFs in `papers/`)**: Deeply read Vafa et al. (2024, `2406.03689`) and Li et al. (2023, `2210.13382`), plus key 2025–2026 follow-ups: Beckmann et al. (2026, `2609.21748`—proves 146/146 TaxiGPT compression-test pairs localize correctly and binary compression is confounded by suffix-length OOD drift), Balogh & Jelasity (ICLR 2026, `2602.05903`—critiques ad hoc $\epsilon$ threshold and policy-vs-legality conflation), Teoh et al. (NeurIPS 2026, `2511.05963`), Vafa et al. (ICML 2025, `2507.06952`), Castro (2020, `1911.09291`—bisimulation metrics), Richens & Everitt (2024, `2402.10877`).
  - **Direction Budget (Top 3 Kept / 3 Pruned; full table in `literature_review.md`)**:
    1. *Keep (20/20)*: **Probability-weighted, horizon-discounted continuation divergence** (soft bisimulation / soft Myhill-Nerode compression & distinction using bounded TV/JSD/Hellinger with $\gamma^t$ discounting).
    2. *Keep (20/20)*: **World-invalid probability mass & soft boundary error** (threshold-free discounted invalid mass + probability-weighted boundary precision/recall separating soundness from policy sharpness).
    3. *Keep (19/20)*: **Unified calibrated world-model score & prefix-distribution decomposition** (combining graded compression, invalid mass, and contrastive state-distinction separability across on-distribution vs. detour/OOD prefixes).
    - *Pruned*: (4) White-box mechanistic/diff-means activation probes (12/20 — not black-box/model-agnostic), (5) Inductive-bias fine-tuning probes (10/20 — requires expensive fine-tuning per checkpoint), (6) Implicit graph-reconstruction edit distance (10/20 — domain-specific heuristic, 20–35% reconstruction failures).
- **Next phase (`experiment_runner`) concrete steps**:
  1. Build a unified, fast evaluation harness wrapping `code/world-model-evaluation` (with `weights_only=False`) for: (a) downstream metrics (valid-route rate, shortest-path optimality, random & adversarial detours at $p \in \{0.01, 0.10, 0.50\}$), (b) baseline metrics (Vafa compression/distinction, next-token validity, linear probe), and (c) the Top 3 proposed calibrated metric families.
  2. Assemble a 25–40 model/checkpoint suite on the Manhattan graph: official pretrained `shortest-paths` and `random-walks` checkpoints + untrained baseline + newly trained multi-checkpoint GPT-2 models across distributions (SP, noisy SP, RW, SP+RW mixtures, subsampled data, capacities) + incoherent/random-relabeling controls + exact true world model oracle.
  3. Quantify calibration (Spearman $\rho$ / Kendall $\tau$ with bootstrap CIs against all downstream measures), discriminative validity (coherent vs. incoherent/random-relabeling controls), and stability across $\epsilon$, sample count $M$, suffix length $H$, and discount $\gamma$.
- **Unresolved limitations / caveats**:
  - `noisy-shortest-paths/model.ckpt` (17 GB) hit Google Drive's public download quota; workaround is training noisy-shortest-paths models directly from the Manhattan graph alongside the two downloaded official checkpoints (`shortest-paths` and `random-walks`).
  - Original Othello-GPT Google Drive checkpoint link returned HTTP 404 (not needed for the primary NYC taxi benchmark; Othello engine code is locally available in `code/world-model-evaluation/othello_world/` if desired).
  - Always match each model checkpoint with its split-specific `tokenizer.pt` (`vt_sp` and `vt_rw` differ by 2 node keys).
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### rule_maker
<!-- NEURICO_AGENT_NOTES_START:rule_maker -->
Update this section at the end of the `rule_maker` phase.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
- **Current phase**: Phase 6 (Documentation & Final Validation) — **COMPLETE**.
- **Completed**:
  - Delivered `src/world_model_metric.py` conforming strictly to `scoring/interface.md`, verified via CPU-only Slurm job `2397776` (`oracle_true_dfa == 1.000000` on 8x8 synthetic grid, 4-node empty-eval cycle, dead-end sink DFA, and full 4,562-node Manhattan graph; deterministic; ~302 ms on CPU).
  - Ran full experimental benchmark on DSI Slurm GPUs (A40/A100): 41 Manhattan models/checkpoints (official 89M SP & 1.5B RW, untrained GPT-2, 21 newly trained 12M checkpoints across 8 regimes, 10 fine-tuned 89M checkpoints across 4 regimes, exact oracles, 5 diagnostic failure modes), 6 Manhattan hyperparameter stability sweep models, and 15 synthetic DFA models.
  - Key findings: `CalibratedWM` achieves exact `1.000000` on True DFA, raises Manhattan goal-directed calibration from Vafa Combined `+0.109` (Compression `+0.044`) to `+0.702` (`On-Dist WM` `+0.848`, $p < 0.0001$), achieves `AUROC = 1.000` coherent-vs-incoherent discrimination (`worst_case_gap = +0.023` vs Vafa `-0.689`), correlates with empirical detour impossible-street rate at `+0.918`, and reduces instability across `epsilon`, `num_samples`, and `max_suffix_len` by `15x` to `inf x`.
  - Generated 6 publication-ready Okabe-Ito dual PDF/PNG figures (`figures/fig1`–`fig6`) from structured JSON (`figures/data/`), visually inspected all 6 PNGs, and authored `REPORT.md` and `README.md`.
- **Evidence paths**: `src/world_model_metric.py`, `REPORT.md`, `README.md`, `planning.md`, `results/analysis_summary.json`, `results/manhattan_all_models.json`, `results/synthetic_dfa_results.json`, `results/manhattan_sweeps.json`, `results/report_tables.md`, `figures/fig1`–`fig6.{pdf,png}`, `dsi-slurm-artifacts/*/job.json`.
- **Validation**: Zero active Slurm jobs, zero background processes, `scoring/` untouched, all `job.json` records finalized.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
