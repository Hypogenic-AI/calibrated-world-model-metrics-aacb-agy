# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-12-17T15:31:27.891472Z`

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
- **Current phase**: Round 2 — ALL PHASES (0–5) COMPLETE.
- **Completed**:
  - **Vafa 1.5B RW Compression Reconciliation** (`results/vafa_15b_reconciliation.json`, Job `2401247`): Resolved Round-1 `1.00` vs paper `0.50` via 5-condition factorial sweep (`C0=0.950 -> C4=0.483 ± 0.065` for RW 1.5B, `C4=0.050 ± 0.028` for SP 89M; long suffix `128` is primary driver `-0.283`, long prefix `1..97-sp` adds `-0.083`).
  - **Strict Design vs. Held-Out Split & Metric Freeze** (`results/design_ablation_results.json`, `results/frozen_metric_config.json`, Job `2401142`): Evaluated ablation ladder `L0–L5` strictly on 28 Design Manhattan neural models + 15 Design 8×8 synthetic models; froze `src/world_model_metric.py` as 0-free-parameter `L5_prod` ($S_{\mathrm{comb}} T_{\mathrm{comb}} C_{\mathrm{comb}} D_{\mathrm{comb}}$, pure stdlib, deterministic, Rao-Blackwellized $t=0,1$ + greedy $t \ge 2$). Verified CPU protocol compliance across 5 worlds (`oracle_score=1.0`, `deterministic=True`, `3.5–22.9 ms`, Job `2401195`).
  - **Strengthened Round-2 Held-Out Manhattan Population** (Jobs `2401141_[0-5]`, `2401287_[0-1]`, `2401222_[0-5]`, `2401288_[0-1]`): Trained 22 new 89M checkpoints (DetRec, SP+RW, DAgger, and real neural shortcut `ft89m_ctrl_offroute_corrupt`, 71–96% VR) and evaluated all 32 held-out Manhattan models + 2 unseen synthetic DFAs (`grid_10x10_asym`, `random_digraph_80`) + 6 unseen held-out failure types.
  - **Paired Bootstrap Analysis, 8-Test Disagreement Suite & Figures** (`results/round2_analysis_summary.json`, `results/round2_report_tables.md`, `figures/fig{1..6}_v2.{pdf,png}`, Jobs `2401320`, `2401449`):
    - Held-out coherent neural calibration ($n=22$): `Ours V2` (`+0.412`) is statistically indistinguishable from simple validity baselines (`SB_on_val=+0.489 p=0.174`, `SB_comb_val=+0.464 p=0.433`, `SB_val_arr=+0.446 p=0.587`, `Linear_Probe=+0.278 p=0.626`), with strong detour calibration (`ADet=+0.655`).
    - Held-out unseen failure detection & 8-test suite: `Ours V2` is the ONLY metric achieving `AUROC=1.000` and positive worst-case validity-blind margins across Manhattan (`+0.054`), `grid_10x10_asym` (`+0.329`), and `random_digraph_80` (`+0.091`), passing `8/8` named tests (vs `5/8` for `Off-Val+Arr`, `7/8` for `CalibratedWM v1`, `5/8` for `Vafa Combined`), with `0.0000` instability on $\epsilon$ and $M$, at `920.5` mean queries (`1.5x` simple baselines).
  - **Theory & Documentation**: Completed `THEORY.md` (all 4 pillars proved with counterexamples + synthetic-DFA numerical checks), `REPORT.md`, `README.md`, and archived all Slurm jobs in `dsi-slurm-artifacts/<JOB_ID>/job.json`.
- **Next concrete steps**: Ready for independent post-run scoring; zero background or Slurm jobs running.
- **Unresolved uncertainty / caveats**: On Manhattan's sparse street graph, `LexFirstSafeArrival` retains a modest `+0.054` margin (`0.886` vs `0.940` RW 1.5B) compared to `+0.329` on denser `10x10` grids, documented honestly in `REPORT.md`.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
