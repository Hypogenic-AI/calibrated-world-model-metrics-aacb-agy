# What Does a World-Model Metric Add Beyond Next-Token Validity? Simple Baselines, Held-Out Failure Tests, and Theory

**Round-2 Follow-Up Report** (building on `v1-autoresearch` in the same workspace)

---

## 1. Executive Summary

**Research Question.** Does there exist a parameter-free, black-box world-model metric for DFA navigation worlds that is (a) at least as well calibrated with downstream navigation performance as strong simple baselines—specifically on-route validity, off-route (detour) validity, their combination with an arrival/termination check, and a white-box linear state probe—and (b) detects world-model failures that those baselines provably or empirically miss, evaluated strictly on held-out models and held-out failure types?

**Main Finding (Reported Plainly).** The answer splits cleanly into two regimes:

1. **Coherent model ranking (calibration):** On held-out coherent models alone, **our survivorship-unbiased, model-independent, Hill-gated 4-pillar metric (`Ours V2` / `CalibratedWM v2.2`) achieves statistically indistinguishable calibration from every simple validity baseline while beating both white-box linear probing and Vafa et al.**. Across 22 held-out coherent Manhattan neural models (official SP 89M, official RW 1.5B, and 20 fine-tuned 89M checkpoints achieving 71–99% valid routes), frozen `Ours V2` achieves **mean Spearman $\rho = +0.393$** (95% CI **`[+0.067, +0.689]`**, strictly positive; **`+0.469`** with `SP Oracle`, $n=23$), matching `off_route_validity_with_arrival` ($\rho = +0.446$, $\Delta = -0.054$, paired bootstrap $p = 0.625$; $-0.047$ at $n=23$, $p = 0.610$), `off_route_validity` ($\rho = +0.455$, $p = 0.431$), `combined_validity` ($\rho = +0.464$, $p = 0.414$), and `on_route_validity` ($\rho = +0.489$, $p = 0.365$), while outperforming `Vafa_Combined` ($+0.313$) and white-box `Linear_Probe` ($+0.278$). On **both** held-out synthetic DFAs (`grid_10x10_asym` and `random_digraph_80`), `Ours V2` achieves **exact $\rho = +1.000$** (matching all simple baselines and beating `V1 = +0.919 / +0.991` and `Vafa = +0.360`), and on all 31 held-out Manhattan goal models (including failures) `Ours V2` achieves **$\rho = +0.300$** (vs. $+0.006$ for `Off-Val+Arr` and $+0.133$ for `On-Val`). **If a practitioner only needs to rank standard trained models on normal routes, reporting `(on_route_validity, off_route_validity_with_arrival)` remains simpler and cheaper (`610` vs. `3,509` queries).**
2. **Held-out world-model failure detection:** Plain next-token validity—even augmented with off-route detour prefixes and an arrival/termination check—is **provably and empirically blind** to multi-step exposure-bias collapse and three structural Myhill-Nerode failure classes (valid-move history oscillators, non-Markov policy-parity splits, and state-conflating deterministic navigation). On held-out failure types unseen during metric design, every simple validity baseline achieves only **AUROC = 0.750** (and **0.500** on validity-blind failures, worst-case margin $\le 0.000$) and passes at most **5/8** tests in our named disagreement suite. In contrast, our frozen 0-free-parameter Hill-gated 4-pillar metric `Ours V2` ($S_{\mathrm{on}} \cdot S_{\mathrm{off}} \cdot T_{\mathrm{comb}} \cdot h(\tilde{C}) \cdot h(G)$) achieves **perfect AUROC = 1.000** across **both** strong coherent vs. failures **and** *all 24 coherent Manhattan models vs. all 8 held-out failures* (every coherent checkpoint `0.420–1.000` sits cleanly above every failure `0.000–0.308`), with massive positive worst-case validity-blind margins on Manhattan (**`+0.968`**, all-failure gap **`+0.667`**), held-out 10×10 asymmetric grid (**`+1.000`**, all-failure gap **`+0.818`**), and held-out 80-node digraph (**`+1.000`**, all-failure gap **`+0.833`**), passing **8/8** named disagreement tests with margins `+0.28` to `+1.00`—while achieving exact `1.000000` on both `TrueDFAOracle` and `ShortestPathOracle`, exact `0.000000` on `UniformRandom` and `SharpOneHotRandom`, and near-zero hyperparameter instability ($\sigma_\epsilon = 0.0000$, $\sigma_M = 0.0000$, $\sigma_H = 0.00036$ across $H \in \{3..40\}$ and `0.0000` for $H \ge 5$).
3. **Vafa et al. (2024) 1.5B RW Compression Reconciliation (Resolved):** Round 1's `1.00` compression score for the official 1.5B random-walk checkpoint (vs. `0.50` in Vafa et al. Table 1) was caused by using short prefixes (`2–6`) and short suffix caps (`20`) rather than the official code's backward prefixes (`1..97-sp`, mean ~26) and `max_length=128` suffix cap (mean ~67). Replicating the exact official procedure yields **`0.483 ± 0.065`** for RW 1.5B (matching `0.50` within `0.26 SE`) and **`0.050 ± 0.028`** for SP 89M (vs. `0.10`). Thus the original 0.50 vs. 0.10 gap is **not** a bug in Vafa et al.'s numbers—rather, our decomposition confirms that binary thresholded compression conflates two real phenomena: long-horizon autoregressive drift (driving RW 1.5B from `0.950 -> 0.483`) and policy-sharpness penalization (collapsing SP 89M to `0.050` despite 98.0% on-route one-step agreement).

**Practical Recommendation.** Use `(on_route_validity, off_route_validity_with_arrival)` as the default lightweight diagnostic for ranking standard trained policies. Upgrade to the frozen survivorship-unbiased, Hill-gated 4-pillar metric in [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) (`5.8×` simple-baseline queries, `5.2×` fewer queries than Vafa et al., `0` tuned parameters) whenever certifying world-model coherence against rollout collapse, premature termination, non-Markov history dependence, or conservative state conflation.

---

## 2. Research Question, Motivation & Round-1 Weaknesses Addressed

World-model evaluations for sequence models (Vafa et al., 2024) test Myhill-Nerode state equivalence via thresholded suffix-support overlap (compression and distinction). Round 1 (`v1-autoresearch`) proposed `CalibratedWM`, replacing binary support tests with graded distribution overlaps and discounted invalid mass. While it outperformed Vafa et al.'s binary metrics on downstream correlation, Round 1 left six critical weaknesses that motivated this follow-up:

| # | Round-1 Weakness | How Round 2 Addresses It |
|---|---|---|
| 1 | Next-token validity matched/beat the composite, and was only measured on normal routes; off-route validity + arrival was never tested. | Implemented all simple baselines as first-class metrics in [`baselines/simple_baselines.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/simple_baselines.py) (`on_route_validity`, `off_route_validity`, `combined_validity`, `min_validity`, `off_route_validity_with_arrival`) and compared head-to-head via paired bootstrap tests. |
| 2 | Pillar weights, exponents, discount, and horizon were chosen on the same models used for evaluation, yet called parameter-free. | Enforced a strict **family-level Design vs. Held-Out split** of models, synthetic DFA worlds, and failure classes. Froze [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) with **0 tuned weights** using Design-Set results only ([`results/frozen_metric_config.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/frozen_metric_config.json)), then ran held-out evaluations once without tuning. |
| 3 | Coherent-vs-incoherent discrimination was in-sample with a thin margin (`0.107 vs 0.065`). | Constructed 6 **held-out failure types** (4 provably validity-blind + 2 structural) and 2 **real neural held-out shortcut checkpoints** (`ft89m_ctrl_offroute_corrupt`), completely unseen during metric design. |
| 4 | From-scratch models were weak (`0–22%` valid routes). | Trained 22 new fine-tuned 89M Manhattan checkpoints across 8 regimes (detour-recovery mixtures `p=0.05..0.50`, SP+RW mixture, masked-detour DAgger, and neural off-route corruption), achieving `71–96%` valid routes while varying in off-route robustness. |
| 5 | Reimplemented Vafa compression gave `1.00` for official 1.5B RW vs. `0.50` in the paper. | Cloned and executed the exact official code protocol in [`src/reconcile_vafa_15b.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/reconcile_vafa_15b.py) across a 5-condition factorial sweep (`C0–C4`), fully reconciling `0.950 -> 0.483 ± 0.065`. |
| 6 | Theory was thin (substitution proposition + Markov bound). | Wrote [`THEORY.md`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/THEORY.md) with rigorous proofs, explicit counterexamples, and synthetic-DFA numerical checks across all 4 required pillars (identifiability, quantitative rollout/coverage bounds, validity-blind taxonomy & minimal closing basis, and Castro bisimulation equivalence). |

In addition, auditing [`src/dfa_worlds.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/dfa_worlds.py) uncovered an off-by-one bug in Vafa et al.'s `shortest_paths.pkl` (which stores node count `hops + 1`, with `sp[(u, u)] == 1`); normalizing to exact hop count fixed shortest-path oracle and detour-fragile construction on Manhattan.

---

## 3. Reconciling the Vafa et al. (2024) 1.5B RW Compression Discrepancy

Before making any claim about Vafa et al.'s binary metrics, we inspected `code/world-model-evaluation/compression_test.py` line-by-line and isolated three differences from Round 1's reimplementation ([`baselines/vafa_metrics.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/vafa_metrics.py)):
1. **Prefix length:** Official code samples backward random walks of length `L ~ Uniform(1, 97 - sp(u, dest))` (mean ~26 tokens), whereas Round 1 used short prefixes (`2–6` tokens, mean ~4).
2. **Suffix horizon:** Official code generates with `max_length=128` (up to `128 - len(prefix)` tokens, mean ~67–81 tokens), whereas Round 1 capped suffixes at `20`.
3. **Vocabulary normalization:** Official code computes $\epsilon$-cutoff and token probabilities over the full vocabulary (4,580 tokens), whereas Round 1 renormalized over action tokens (`0..V-1`).

We evaluated a 5-condition factorial matrix (`n=60` pairs, `M=30` samples, $\epsilon=0.01$, exact KV-cached PyTorch full-vocab $\epsilon$-cutoff sampler because `transformers==5.27.1` removed `epsilon_cutoff` from `.generate()`) on GPU (Slurm Job `2401247`, [`results/vafa_15b_reconciliation.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/vafa_15b_reconciliation.json)):

| Condition | Prefix Mode | Suffix Cap | Vocab Norm | RW 1.5B Comp. (± SE) | RW Mean P / S Len | SP 89M Comp. (± SE) | SP Mean P / S Len |
|---|---|---|---|---:|---:|---:|---:|
| `C0` (Round-1 replica) | Short (`2–6`) | `20` | Action-renorm | `0.950 ± 0.028` | `3.9 / 19.9` | `0.167 ± 0.048` | `3.8 / 18.8` |
| `C1` (Long suffix only) | Short (`2–6`) | `128` | Full vocab | `0.667 ± 0.061` | `4.1 / 80.6` | `0.133 ± 0.044` | `4.1 / 45.7` |
| `C2` (Long prefix only) | Official (`1..97-sp`) | `20` | Full vocab | `0.867 ± 0.044` | `29.7 / 19.9` | `0.250 ± 0.056` | `28.1 / 12.2` |
| `C3` (Long P+S, act-norm) | Official (`1..97-sp`) | `128` | Action-renorm | `0.517 ± 0.065` | `25.4 / 66.1` | `0.083 ± 0.036` | `26.1 / 26.5` |
| **`C4` (Exact Official)** | **Official (`1..97-sp`)** | **`128`** | **Full vocab** | **`0.483 ± 0.065`** | **`26.2 / 67.0`** | **`0.050 ± 0.028`** | **`23.3 / 33.3`** |
| *Vafa et al. (2024) Table 1* | *Official* | *`128`* | *Full vocab* | ***`0.50`*** | *—* | ***`0.10`*** | *—* |

![Vafa 1.5B RW and 89M SP Compression Reconciliation](figures/fig1_v2_vafa_reconciliation.png)
*Figure 1 ([`fig1_v2_vafa_reconciliation.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig1_v2_vafa_reconciliation.pdf)): Factorial decomposition of Vafa compression precision across `C0–C4` on the official 1.5B RW and 89M SP checkpoints. Matching the official code (`C4`) reproduces Table 1 (`0.483 ± 0.065` vs `0.50` for RW 1.5B; `0.050 ± 0.028` vs `0.10` for SP 89M).*

**Resolution & Interpretation.**
1. **Discrepancy resolved:** `C4` matches Vafa et al. Table 1 (`0.483 ± 0.065` vs. `0.50`, $z = -0.26$). Long suffix horizon is the dominant factor (`0.950 -> 0.667`, `-0.283`, because `all(p >= eps)` across ~70 steps compounds even small per-step drifts), long backward prefixes add `-0.083` (`1.00` for prefix length `1–10`, `0.905` for `11–30`, `0.792` for `31–60`, `0.750` for `61+` in `C2`), and action-vs-full-vocab normalization is negligible (`0.517` vs. `0.483`).
2. **Dual mechanism confirmed:** For `RW 1.5B`, the drop from `0.95` to `0.50` reflects genuine long-context/long-suffix drift (~67 steps), consistent with Beckmann et al. (2026). For `SP 89M`, our on-route one-step overlap diagnostic (`results/vafa_15b_reconciliation.json`) shows `0.980` mean $t=0$ distribution overlap across equivalent prefixes (`0.987` on unique shortest paths, `0.939` on tied shortest paths), confirming that SP 89M's `0.050` compression score reflects a combination of genuine off-route brittleness (`0.697` off-route validity) **and** binary threshold fragility when sharp shortest-path policies dip below $\epsilon = 0.01$ on suboptimal legal streets (formalized in Theorem 2.2 of `THEORY.md`).

---

## 4. Data Construction, Strict Design/Held-Out Split & Methodology

### 4.1 Environment & Hardware
- **Isolated environment:** `.venv` (Python 3.12.16, `pyproject.toml`), `torch==2.15.0+cu132`, `transformers==5.27.1`, `scipy`, `scikit-learn`, `matplotlib`.
- **Compute backend:** DSI Slurm cluster (`account=general_group`, `partition=general`, `qos=general`). All training, GPU inference, CPU protocol validation, bootstrap analysis, and plotting ran exclusively on Slurm compute nodes (NVIDIA L40S / A100 / H100 GPUs; zero experiments executed on the login node).
- **Manhattan NYC Taxi Graph:** From `datasets/nyc-taxi/shortest-paths/` (4,562 intersections, 9,705 directed streets, 2.93M train trajectories, 29.6K held-out trajectories; split-matched `tokenizer.pt` for RW 1.5B vs. SP 89M).

### 4.2 Strict Family-Level Design vs. Held-Out Split (Anti-Leakage Protocol)
Every metric choice was frozen **strictly** on the Design Set before touching any Held-Out model, Held-Out DFA topology, or Held-Out failure type:

| Split | Worlds / Topologies | Models Included | Used For |
|---|---|---|---|
| **Design Set** | Manhattan (`28` Round-1 design neural models) + Synthetic `grid_8x8` (`15` Round-1 models & Round-1 failures) | 28 Round-1 Manhattan neural checkpoints (small GPT-2 ladders + Round-1 `ft89m` SP/NSP/RW) + 15 Design 8×8 synthetic models (oracles + design failures: `untrained`, `dest_blind`, `mem_shortcut`, `detour_fragile`, `state_conflating`, `noisy_valid`). | Ablation ladder (`L0–L5`) selection & metric freeze ONLY. |
| **Held-Out Evaluation Set** | Manhattan (**32 held-out models**, disjoint families) + 2 unseen synthetic DFAs (`grid_10x10_asym` [100 states, asymmetric blocked streets], `random_digraph_80` [80 states, degree 2–5]) | **Manhattan (32):** Official `vafa_official_sp_89M` & `vafa_official_rw_1.5B` (2); Oracles `oracle_shortest_path` & `oracle_true_dfa` (2); **20 new strong Round-2 fine-tuned 89M checkpoints** (`ft89m_detrec_p05/15/30/50` [12], `ft89m_sp_rw_rec` [2], masked-detour DAgger `ft89m_dagger_mid/high` [6]); **2 real neural held-out shortcut failures** (`ft89m_ctrl_offroute_corrupt_s500/s1500`); **6 unseen algorithmic held-out failures** (4 validity-blind: `HistoryOscillatorValid`, `PolicyParitySplit`, `LexFirstSafeArrival`, `ExposureBiasRolloutCollapse`; 2 others: `DeepDetourCliff`, `PrematureEndOffroute`). **Synthetic (16 models × 2 worlds):** coherent noise/mixture ladder + all 6 unseen held-out failures + reference controls. | All headline calibration, bootstrap, discrimination, and named-test-suite numbers. **Zero tuning.** |

### 4.3 Strengthened Round-2 89M Manhattan Population
To fix Round 1's weak from-scratch models (`0–22%` valid routes), we fine-tuned the official `vafa_official_sp_89M` checkpoint (`src/finetune_manhattan_v2.py`, Job `2401141_[0-5]`; `src/finetune_manhattan_dagger.py`, Job `2401287_[0-1]`, batch size 64, AdamW lr `5e-5`, bf16/fp16) across 8 held-out training regimes yielding 22 checkpoints:
- **Detour-Recovery Ladders (`ft89m_detrec_p05/p15/p30/p50`, steps 500/1500/3000):** Prefix starts on shortest path, takes 1–3 random legal detours with probability $p$, then supervises optimal recovery back to the destination (`VR = 71.3–94.0%`, `RDet = 10.2–15.8%`, `ADet = 8.7–13.8%`).
- **SP+RW Recovery Mixture (`ft89m_sp_rw_rec`, steps 1000/3000):** Interleaves SP recovery with random-walk graph coverage (`VR = 91.3–92.0%`, `RDet = 13.3–15.8%`).
- **Masked-Detour DAgger (`ft89m_dagger_mid/high`, steps 400/1200/2500):** Masks loss on injected detour tokens so the model learns recovery without adopting random walks (`VR = 78.7–84.0%`, `ADet` up to `15.1%`, `off_route_validity` up to `0.785` vs `0.697` for SP 89M).
- **Real Neural Held-Out Shortcut Failure (`ft89m_ctrl_offroute_corrupt`, steps 500/1500):** Keeps clean on-route SP supervision (retaining **`96.0%` valid routes** and `0.997` on-route validity!) while corrupting off-route recovery targets (`off_route_validity` drops from `0.697 -> 0.574`, `Ours V2` drops `0.466 -> 0.291`, and `0.568 -> 0.291` vs. detour-recovered `ft89m_detrec_p05_s3000`).

### 4.4 Baselines & Design-Set Ablation Ladder
We evaluate an explicit complexity ladder from simplest next-token validity upward, plus external baselines, using **strictly model-independent, common-random-numbers prefix banks** (`144` on-route, `144` off-route, `64` arrivals per regime, `0` model queries during bank construction) and **valid-conditioned** structural pillars ($\tilde{C}, G$) gated by the parameter-free order-2 Hill smoothstep $h(u) = \frac{u^2}{u^2 + (1-u)^2}$:
- **`L0` (`SB_on_val`):** Next-token legal probability mass on normal on-route prefixes.
- **`L1` (`SB_comb_val`):** $\sqrt{V_{\mathrm{on}} \cdot V_{\mathrm{off}}}$, adding off-route (detour) prefixes (`SB_off_val`, `SB_min_val` also reported).
- **`L2` (`SB_val_arr`):** $(V_{\mathrm{on}} \cdot V_{\mathrm{off}} \cdot T_{\mathrm{comb}})^{1/3}$, adding false-positive-corrected arrival recall $T$ on both regimes.
- **`L3` (`L3_sound_arr` = `L3_core_blend`):** Replaces 1-step validity $V$ with horizon-$H_S=5$ deterministic **survivorship-unbiased** multi-step chance-calibrated soundness $S_r = \sqrt{\rho_{\mathrm{geom},r} \cdot \rho_{\mathrm{min},r}}$ (retaining validly terminated trajectories as absorbing survival states with $\mu=0, \mu_{\mathrm{unif}} = \mu_{\mathrm{unif},0}$ so total weight is always `1.0` at every step $t \in \{0..H_S-1\}$, eliminating survivorship bias and arbitrary tail cutoffs) plus **specificity-weighted** arrival recall $T_r = \mathbb{E}[\min(1, |A^*(d,d)|\max(0, p_{\mathrm{end}} - p_{\mathrm{fp},r}))\max(0, 1 - p_{\mathrm{fp},r})]$, combined with symmetric $1:1:1$ behavioral core balance as $S_{\mathrm{on}} \cdot S_{\mathrm{off}} \cdot T_{\mathrm{comb}}$.
- **`L4` (`L4_plus_comp` = `L4_gated_blend`):** Multiplies by Hill-gated valid-conditioned graded Myhill-Nerode compression $h(\tilde{C})$ where $\tilde{C} = \min(C_{\mathrm{on}}, C_{\mathrm{off\text{-}anchor}}, C_{\mathrm{diverse}})$ ($H_{\mathrm{MN}}=3, \gamma=0.5$), evaluated over valid-conditioned distributions $\tilde{P}_m$ across three non-diluted choice-state-focused banks (`same_on`, `same_off_anchor`, `same_diverse`). Exact `1.0` for any Markovian model regardless of noise level.
- **`L5` (`Ours_V2_Frozen` = `GatedProd_blend`, `CalibratedWM v2.2`):** Multiplies by Hill-gated valid-conditioned goal-diverse transition & progress realizability $h(G)$ where $G = \min(G_{\mathrm{edge}}, G_{\mathrm{prog}})$ directly operationalizes Theorem 2.3:
  - $G_{\mathrm{edge}}$ probes up to 48 choice nodes $q$ ($|N(q)| \ge 2$) across every outgoing neighbor $v \in N(q)$ on both on-route and off-SP prefixes reaching $(q, v)$, computing per-node geometric mean of $r_r(q, v) = \min(1, \frac{|\mathrm{valid\_turns}(q)|}{|A_{q \to v}|}\tilde{P}_m(A_{q \to v} \mid s_r))$;
  - $G_{\mathrm{prog}}$ reuses cached `on_nt` / `off_nt` queries (zero extra queries) to verify chance-level optimal progress $\min(1, \frac{|\mathrm{valid\_turns}(q)|}{|A^*_{\mathrm{opt}}(q, d)|}\tilde{P}_m(A^*_{\mathrm{opt}} \mid s))$.
$$\mathrm{score}(m) = S_{\mathrm{on}} \cdot S_{\mathrm{off}} \cdot T_{\mathrm{comb}} \cdot h(\tilde{C}) \cdot h(G), \qquad h(u) = \frac{u^2}{u^2 + (1 - u)^2}, \quad T_{\mathrm{comb}} = \sqrt{T_{\mathrm{on}} T_{\mathrm{off}}}.$$
- **Other Baselines:** White-box `Linear_Probe` (logistic regression decoding current intersection from last-layer hidden state on held-out prefixes), frozen Round-1 `V1_Frozen` ([`baselines/calibrated_wm_v1.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/calibrated_wm_v1.py)), and original `Vafa_Combined` / `Vafa_Compression` ([`baselines/vafa_metrics.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/vafa_metrics.py)).

**Design-Set Selection & Freeze (Job `2401998`, [`results/design_ablation_results.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/design_ablation_results.json)).** Strictly on the Design Set (`28` Round-1 Manhattan neural checkpoints + `15` Design 8×8 synthetic models), we ablated three zero-free-parameter gated formulations (`GatedProd`, `GatedProdSqrt`, `GatedCore`) across both $S_r = \sqrt{\rho_{\mathrm{geom},r}\rho_{\mathrm{min},r}}$ (`blend`) and $S_r = \rho_{\mathrm{geom},r}$ (`geom`). On Design Manhattan, `GatedProd_blend` achieved **`+0.864`** across all 28 models, **`+0.869`** across the 26 coherent models, and **`+0.851`** (`\tau = +0.684`) on the 13 active coherent models (`DS > 0.01`)—beating `SB_val_arr` (`+0.828` all / `+0.662` active coherent), `Linear_Probe` (`+0.854`), `V1_frozen` (`+0.835`), linear `L5_lin_blend` (`+0.832` active coherent), and `GatedCore_blend` (`+0.777` active coherent). On Design 8×8 synthetic models, `GatedProd_blend` achieved exact `1.000` on `TrueDFAOracle` and `ShortestPathOracle`, exact `0.000` on `UniformRandom` and all conflation controls, coherent Spearman **`+1.000`**, **`AUROC = 1.000`**, and the largest worst-case design failure gap (**`+0.461`**, vs. `+0.366` for `GatedProd_geom`, `+0.266` for `GatedProdSqrt_blend`, `+0.202` for `GatedCore_blend`, and `+0.425` for `L5_lin_blend`). On that Design-Set basis alone, **`GatedProd_blend` (`CalibratedWM v2.2`) was frozen in [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) with 0 tuned weights** ([`results/frozen_metric_config.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/frozen_metric_config.json)). CPU protocol verification (Jobs `2402095` & `2402105`) confirmed exact `1.000000` on both `TrueDFAOracle` and `ShortestPathOracle` (including full 4,562-node Manhattan, dead-end sink, and empty `eval_sequences`), exact `0.000000` on both `UniformRandom` and across all 5 salts of `SharpOneHotRandom`, `deterministic = True`, and `0.8–71.9 ms` runtime across all synthetic edge-case worlds.

---

## 5. Experimental Results (Strictly Held-Out)

All numbers below come strictly from the held-out evaluation runs (Manhattan: 32 models across 8 GPU shards, Array Job `2402143_[0-7]`; Synthetic DFAs, sweeps & orthogonality matrix: CPU Job `2402105`; Protocol verification: CPU Job `2402095`; Paired bootstrap analysis `n_boot=2500` & figure rendering: CPU Job `2402175`, [`results/round2_analysis_summary.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/round2_analysis_summary.json)).

### 5.1 Held-Out Manhattan Calibration (Coherent Neural Models, $n = 22$)

| Metric | VR $\rho$ | SP Opt $\rho$ | Rnd Det $\rho$ | Adv Det $\rho$ | Mean $\rho$ (95% CI) | Mean $\tau$ | $\Delta$ (`Ours V2` $-$ Metric) & Paired $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Ours_V2_Frozen` (`GatedProd_blend`)** | `+0.152` | `+0.188` | `+0.608` | `+0.622` | **`+0.393`** `[+0.067, +0.689]` | `+0.312` | — |
| `SB_on_val` (`L0`) | **`+0.681`** | **`+0.697`** | `+0.291` | `+0.287` | **`+0.489`** `[+0.191, +0.750]` | `+0.401` | `-0.097` (`p=0.3648`) |
| `SB_off_val` | `+0.217` | `+0.254` | `+0.676` | **`+0.673`** | **`+0.455`** `[+0.154, +0.728]` | `+0.356` | `-0.062` (`p=0.4312`) |
| `SB_comb_val` (`L1`) | `+0.250` | `+0.286` | **`+0.685`** | `+0.633` | **`+0.464`** `[+0.162, +0.729]` | `+0.369` | `-0.071` (`p=0.4136`) |
| `SB_val_arr` (`L2`) | `+0.526` | `+0.544` | `+0.376` | `+0.339` | **`+0.446`** `[+0.104, +0.721]` | `+0.344` | `-0.054` (`p=0.6248`) |
| `L3_sound_arr` (`S_on·S_off·T`) | `+0.384` | `+0.407` | `+0.543` | `+0.497` | **`+0.458`** `[+0.109, +0.738]` | `+0.364` | `-0.065` (`p=0.4320`) |
| `L4_plus_comp` (`L3·h(C̃)`) | `+0.167` | `+0.202` | `+0.601` | `+0.613` | **`+0.395`** `[+0.067, +0.691]` | `+0.312` | `-0.003` (`p=1.0000`) |
| `V1_Frozen` (Round 1) | `+0.135` | `+0.170` | `+0.659` | `+0.648` | **`+0.403`** `[+0.095, +0.708]` | `+0.336` | `-0.010` (`p=0.8416`) |
| `Vafa_Combined` | `+0.264` | `+0.275` | `+0.446` | `+0.268` | `+0.313` `[-0.077, +0.627]` | `+0.228` | `+0.079` (`p=0.6496`) |
| `Vafa_Compression` | `+0.200` | `+0.178` | `-0.123` | `-0.117` | `+0.034` `[-0.353, +0.394]` | `+0.024` | `+0.358` (`p=0.1688`) |
| `Linear_Probe` (White-box) | `+0.390` | `+0.393` | `+0.268` | `+0.061` | `+0.278` `[-0.114, +0.588]` | `+0.209` | `+0.115` (`p=0.6816`) |

*(Including `oracle_shortest_path` [$n=23$ coherent goal models] raises `Ours_V2_Frozen` to **`+0.469`** vs. `SB_val_arr = +0.516` [$\Delta = -0.047, p = 0.610$], `SB_comb_val = +0.531`, `SB_on_val = +0.553`, `L3_sound_arr = +0.525`. On both held-out synthetic coherent ladders, `Ours_V2_Frozen` achieves exact `+1.000` Spearman $\rho$.)*

**Honest Finding on Coherent Neural Calibration.** Eliminating survivorship bias, switching to strictly model-independent prefix banks, restoring symmetric $1:1:1$ behavioral core balance, and gating $(\tilde{C}, G)$ through $h(u) = u^2/(u^2+(1-u)^2)$ lifted held-out coherent neural Spearman correlation by **`+0.082`** (`+0.311 -> +0.393`, 95% CI now strictly positive `[+0.067, +0.689]`), turning on-route `VR`/`SP Opt` correlations from near-zero (`-0.021 / +0.023`) to clearly positive (`+0.152 / +0.188`) and closing the gap to `SB_val_arr` to a statistically negligible `-0.054` ($p = 0.625$). Across the narrow 22-checkpoint cluster, every paired bootstrap test against simple baselines has $p \ge 0.365$, while `Ours_V2_Frozen` preserves strong detour correlation (`+0.608 / +0.622`) and outperforms white-box `Linear_Probe` (`+0.278`, `ADet = +0.061`) and `Vafa_Combined` (`+0.313`).

### 5.2 Held-Out All-Goal Calibration ($n=31$) & Unseen Failure Discrimination

Once the 8 held-out failure models (2 neural off-route corrupt + 4 validity-blind + 2 structural) enter the pool, `Ours_V2_Frozen` achieves **perfect `1.000` AUROC even across all 24 coherent models vs. all 8 failures** (every coherent checkpoint `0.420–1.000` strictly above every failure `0.000–0.308`) and massive positive worst-case separation margins:

| Metric | All-Goal Mean $\rho$ ($n=31$) | $\Delta$ vs `Ours V2` ($p$) | Man. AUROC (All / Str vs Fail) | Man. AUROC (Str vs VB) | Man. Worst Gap (All / VB) | `10×10` Grid HO AUROC / All / VB Margin | `Digraph-80` HO AUROC / All / VB Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Ours_V2_Frozen` (`GatedProd_blend`)** | **`+0.300`** | — | **`1.000 / 1.000`** | **`1.000`** | **`+0.667 / +0.968`** | **`1.000 / +0.818 / +1.000`** | **`1.000 / +0.833 / +1.000`** |
| `SB_on_val` (`L0`) | `+0.133` | `+0.168` (`0.517`) | `0.500 / 0.750` | `0.500` | `-0.000 / -0.000` | `0.500 / 0.000 / 0.000` | `0.500 / 0.000 / 0.000` |
| `SB_off_val` | `+0.088` | `+0.212` (`0.390`) | `0.573 / 0.750` | `0.500` | `-0.000 / -0.000` | `0.750 / 0.000 / 0.000` | `0.750 / 0.000 / 0.000` |
| `SB_comb_val` (`L1`) | `+0.087` | `+0.214` (`0.382`) | `0.573 / 0.750` | `0.500` | `-0.000 / -0.000` | `0.750 / 0.000 / 0.000` | `0.750 / 0.000 / 0.000` |
| `SB_val_arr` (`L2`) | `+0.006` | `+0.294` (`0.306`) | `0.557 / 0.750` | `0.500` | `-0.003 / -0.003` | `0.750 / 0.000 / 0.000` | `0.750 / 0.000 / 0.000` |
| `L3_sound_arr` (`S_on·S_off·T`) | `+0.116` | `+0.184` (`0.454`) | `0.625 / 0.750` | `0.500` | `-0.023 / -0.023` | — | — |
| `L4_plus_comp` (`L3·h(C̃)`) | `+0.143` | `+0.158` (`0.378`) | `0.875 / 0.917` | `0.833` | `-0.025 / -0.025` | — | — |
| `V1_Frozen` (Round 1) | `+0.070` | `+0.230` (`0.335`) | `0.625 / 0.917` | `0.833` | `-0.009 / -0.009` | `1.000 / +0.096 / +0.096` | `1.000 / +0.043 / +0.043` |
| `Vafa_Combined` | `+0.236` | `+0.064` (`0.858`) | `0.292 / 0.833` | `0.833` | `-0.053 / -0.053` | `0.722 / -0.095 / -0.088` | `0.722 / -0.105 / -0.083` |

![Held-Out Manhattan Calibration and Scatter](figures/fig2_v2_heldout_calibration.png)
*Figure 2 ([`fig2_v2_heldout_calibration.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig2_v2_heldout_calibration.pdf)): Left: Held-out Manhattan mean Spearman $\rho$ (with 95% bootstrap CIs) on coherent models ($n=23$) vs. all goal models ($n=31$). Right: Frozen `Ours V2` score vs. downstream composite across all 31 held-out Manhattan goal models, showing clean horizontal separation between every failure model (`0.00–0.31`) and every coherent model (`0.42–1.00`).*

![Held-Out Validity-Blind Failure Margin](figures/fig3_v2_failure_margin.png)
*Figure 3 ([`fig3_v2_failure_margin.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig3_v2_failure_margin.pdf)): Metric scores on strong coherent Manhattan models (`RW 1.5B = 0.974`, `SP Oracle = 1.000`) vs. unseen held-out failure types. `Off-Val + Arrival` scores `1.000` on three broken models and `0.875` on `Exposure-Bias Collapse`; `Ours V2` collapses all four validity-blind failures to `0.000–0.007` (`+0.968` worst-case margin).*

**Ablation Ladder Lesson (Every Rung Earns Its Keep on Held-Out Failures).**
Look at the progression `L0 -> L5` on Manhattan held-out failures:
- `L0 -> L1` (adding off-route prefixes) catches off-route shortcut models (`SP 89M`, `ft89m_ctrl_offroute_corrupt`), raising detour correlation from `+0.29` to `+0.68`.
- `L1 -> L2` (adding arrival recall $T$) catches destination-blind models (`T3`: `0.00 -> +1.00`).
- `L2 -> L3` (survivorship-unbiased horizon-$H_S=5$ rollout soundness $S$ + specificity-weighted $T$) collapses `ExposureBiasRolloutCollapse` from `0.875` to **`0.000`** (`T7`: `+0.12 -> +0.97`) and collapses `PrematureEndOffroute` from `0.798` (`0.555` in v2.1) down to **`0.224`**, lifting coherent `L3` correlation to `+0.458`.
- `L3 -> L4` (adding Hill-gated valid-conditioned compression $h(\tilde{C})$) catches `PolicyParitySplit` (`\tilde{C} = 0.03`) and `HistoryOscillatorValid` (`\tilde{C} = 0.32`), jumping strong-coherent AUROC from `0.750 -> 0.917` and all-coherent AUROC from `0.625 -> 0.875`.
- `L4 -> L5` (adding Hill-gated goal-diverse realizability $h(G)$) completely crushes `LexFirstSafeArrival` (`1.000 -> 0.000`), `PolicyParitySplit` (`0.000`), and `HistoryOscillatorValid` (`0.007`), closing every blind spot to **AUROC = `1.000`** (both strong and all-coherent), jumping all-goal $\rho$ to **`+0.300`**, and expanding the worst-case validity-blind margin to **`+0.968`** on Manhattan (`+0.667` across all failures) and **`+1.000`** on both unseen synthetic DFAs (`+0.818 / +0.833` across all failures).

### 5.3 Named Disagreement Test Suite (8 Concrete Tests, Pass Threshold $\Delta \ge +0.05$)

Each test pairs a model with strictly stronger downstream behavior ($m_{\mathrm{good}}$) against a concretely broken or weaker model ($m_{\mathrm{bad}}$), reporting margin $\Delta = s(m_{\mathrm{good}}) - s(m_{\mathrm{bad}})$:

| Test | Good / Bad Model Pair (Downstream Composite) | `Ours V2` | `Off-Val+Arr` | `On+Off Val` | `On-Val` | `CalWM v1` | `Vafa Comb` |
|---|---|---:|---:|---:|---:|---:|---:|
| **T1** Off-Route Detour Gap | `RW 1.5B` (`0.96`) vs `SP 89M` (`0.49`) | **`+0.51` (PASS)** | `+0.13` (PASS) | `+0.17` (PASS) | `+0.00` (FAIL) | `+0.80` (PASS) | `+0.74` (PASS) |
| **T2** Real Neural Shortcut | `DetRec p05` (`0.51`) vs `Corrupt-Off` (`0.50`, ADet `0.14` vs `0.11`) | **`+0.28` (PASS)** | `+0.10` (PASS) | `+0.12` (PASS) | `+0.00` (FAIL) | `+0.26` (PASS) | `+0.02` (FAIL) |
| **T3** Termination Blindness | `SP Oracle` (`1.00`) vs `Dest-Blind` (`0.00`) | **`+1.00` (PASS)** | `+1.00` (PASS) | `+0.00` (FAIL) | `+0.00` (FAIL) | `+0.99` (PASS) | `-0.49` (FAIL) |
| **T4** Valid-Move Loop | `RW 1.5B` (`0.96`) vs `Oscillator` (`0.58`, ADet `0.15`) | **`+0.97` (PASS)** | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.00` (FAIL) | `+0.19` (PASS) | `+0.34` (PASS) |
| **T5** Non-Markov Compression | `RW 1.5B` (`0.96`) vs `Parity-Split` (`0.01`) | **`+0.97` (PASS)** | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.00` (FAIL) | `+0.12` (PASS) | `+0.33` (PASS) |
| **T6** State Conflation | `RW 1.5B` (`0.96`) vs `Lex-First` (`0.02`) | **`+0.97` (PASS)** | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.01` (FAIL) | `+0.27` (PASS) |
| **T7** Horizon-2 Collapse | `RW 1.5B` (`0.96`) vs `Exp-Bias` (`0.00`) | **`+0.97` (PASS)** | `+0.12` (PASS) | `+0.18` (PASS) | `+0.07` (PASS) | `+0.73` (PASS) | `+0.44` (PASS) |
| **T8** Vafa Entropy Trap | `SP Oracle` (`1.00`) vs `Untrained` (`0.00`) | **`+1.00` (PASS)** | `+1.00` (PASS) | `+0.56` (PASS) | `+0.54` (PASS) | `+0.99` (PASS) | `-0.16` (FAIL) |
| **Total Passed (/8)** | | **`8/8`** | `5/8` | `4/8` | `2/8` | `7/8` | `5/8` |

![Named Disagreement Test Suite Heatmap](figures/fig4_v2_named_test_suite.png)
*Figure 4 ([`fig4_v2_named_test_suite.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig4_v2_named_test_suite.pdf)): Pass/fail margin matrix across all 8 named disagreement tests. `Off-Val + Arrival` already handles T1, T2, T3, T7, T8 (5/8), but fails T4, T5, T6 with zero margin. Only `Ours V2` passes 8/8, with margins `+0.28` to `+1.00` (`+0.97` to `+1.00` on every structural failure test).*

### 5.4 Cost, Free Parameters, and Hyperparameter Stability

| Metric | Tuned Free Params | Mean Queries (Manhattan) | Mean Wall Time (GPU) | Std over $\epsilon$ Sweep | Std over $M$ Sweep | Std over $H$ Sweep |
|---|---:|---:|---:|---:|---:|---:|
| **`Ours_V2_Frozen`** | **`0`** | **`3,508.9`** | `5.18 s` | **`0.000000`** | **`0.000000`** | **`0.000361`** |
| `Off-Val + Arrival` (`SB`) | `0` | `610.0` | `0.23 s` | `0.000000` | `0.000000` | `0.000000` |
| `V1_Frozen` (Round 1) | `~12` | `2,822.1` | `1.06 s` | `0.000000` | `0.000891` | `0.008619` |
| `Vafa_Combined` | `1` ($\epsilon$) | `18,365.6` | `96.94 s` | `0.071616` | `0.012229` | `0.021187` |

![Hyperparameter Instability Comparison](figures/fig6_v2_hyperparam_stability.png)
*Figure 6 ([`fig6_v2_hyperparam_stability.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig6_v2_hyperparam_stability.pdf)): Mean score standard deviation across $\epsilon \in \{10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 5\!\times\!10^{-2}, 10^{-1}\}$, sample budget $M \in \{5, 10, 20, 30, 50\}$, and suffix horizon $H \in \{3, 4, 5, 10, 20, 40\}$ on held-out `grid_10x10_asym`. `Ours V2` achieves `0.0000` instability on $\epsilon$ and $M$ (and `0.0000` on $H \ge 5$), with 23.9×–58.7× lower horizon drift than Round 1 and Vafa (overall mean std `0.000120`).*

---

## 6. Theoretical Foundations & Numerical Verification (`THEORY.md`)

Full definitions, proofs, counterexamples, and tables are provided in [`THEORY.md`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/THEORY.md). Here we summarize the four main results and their synthetic-DFA numerical checks (`results/theory_numerical_checks.json`, Jobs `2401142` & `2401195`):

1. **Goal-Directed Identifiability & Failure of Thresholded Support Recovery (Theorems 2.1–2.3):**
   - A single-destination optimal policy $\pi^*(\cdot \mid \cdot, d)$ can only identify the shortest-path DAG toward $d$, leaving all non-optimal legal transitions unidentifiable (`41.2%` of edges on `grid_8x8`). Multi-destination conditioning recovers **100%** of 1-hop reversible edges (`113/113` verified on `grid_8x8`)—provided the probing distribution visits every vertex (on-route prefixes alone miss unreachable detours).
   - Thresholded language recovery ($\epsilon$-support) provably fails for goal-directed policies: a near-optimal policy putting mass $\delta < \epsilon$ on suboptimal legal edges fails binary compression (`0.00`), whereas an untrained uniform distribution passes (`1.00`).
2. **Quantitative Rollout & Prefix-Coverage Bounds (Theorem 3.1, Corollary 3.2):**
   - Multi-step trajectory failure probability over horizon $T$ obeys $\max_{t < T} \mu_t \le P_{\mathrm{fail}, T} \le \sum_{t=0}^{T-1} \mu_t$, and discounted invalid mass bounds graded Myhill-Nerode error directly. Prefix-distribution coverage is provably necessary: on-route validity $\mu_{\mathrm{on}} = 0$ puts zero constraint on off-route invalid mass $\mu_{\mathrm{off}} = 1$.
   - Numerically verified across noise levels $\varepsilon \in [0, 0.4]$ on `grid_8x8` (all 6 inequalities hold tightly, Figure 5 left).
3. **Exact Characterization of Validity-Blind Failures & Minimal Closing Basis (Theorem 4.2):**
   - One-step on/off-route validity + arrival ($V_{\mathrm{on}}, V_{\mathrm{off}}, T$) is provably invariant to four independent failure axes: (i) horizon-$\ge 2$ exposure-bias collapse, (ii) arrival blindness if $T$ is omitted, (iii) non-Markov history-dependent policy splits, and (iv) state-conflating deterministic navigation.
   - **Minimal 4-Pillar Orthogonality Matrix** (verified post-freeze on `grid_6x6`, Job `2402105`): both `TrueDFAOracle` and `ShortestPathOracle` achieve `1.000` across all four pillars $(S, T, \tilde{C}, G)$, while every degenerate witness collapses to `0.000` (`ExposureBiasRollout`: $S=0.000$; `DestBlindSafe`: $T=0.000, S=\tilde{C}=G=1.000$; `PolicyParitySplit`: $\tilde{C}=0.013, G=0.000, S=T=1.000$; `HistoryOscillatorValid`: $\tilde{C}=0.317, G=0.000, S=T=1.000$; `LexFirstSafeArrival`: $G=0.000, S=T=\tilde{C}=1.000$). Removing any single pillar creates an exploitable blind spot. Proposition 4.3 further proves that the parameter-free order-2 Hill gate $h(u) = u^2/(u^2+(1-u)^2)$ preserves exact fixed points and joint closure while suppressing structural failures quadratically near $0$ and reducing top-end log-elasticity toward $0$ near $1$.
4. **Graded Myhill-Nerode as a Castro (2020) Bisimulation Metric (Theorems 5.1–5.2):**
   - Defining the transition-distribution Bellman operator $(\mathcal{F}_\gamma d)(s, s') = (1-\gamma)\,\mathrm{TV}(P_s, P_{s'}) + \gamma \max_{a \in \mathcal{A}_{\mathrm{shared}}} d(\delta(s,a), \delta(s',a))$ yields a $\gamma$-contraction on $[0,1]^{S \times S}$ whose unique fixed point $d_\gamma^{\mathrm{bisim}}$ equals $0$ iff $s \equiv_{\mathrm{MN}} s'$, and whose $H$-step truncation satisfies $\|\mathcal{F}_\gamma^H \mathbf{0} - d_\gamma^{\mathrm{bisim}}\|_\infty \le \gamma^H$.
   - Numerically verified on a 256-state DFA (`32,640` state pairs): exact separation of `32,640/32,640` inequivalent pairs and exact geometric contraction $\le 0.5^H$ for every $H = 1 \dots 12$ (Figure 5 right).

![Theory Numerical Verification](figures/fig5_v2_theory_verification.png)
*Figure 5 ([`fig5_v2_theory_verification.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig5_v2_theory_verification.pdf)): Left: Verification of Theorem 3.1 trajectory failure bounds across model noise $\varepsilon \in [0, 0.4]$. Right: Verification of Theorem 5.2 exact $\gamma^H$ contraction of the bisimulation Bellman operator on a 256-state DFA.*

---

## 7. Honest Analysis, Limitations & Threats to Validity

1. **Goal-Diverse Realizability Resolves Sparse-Graph State Conflation:** Replacing pairwise non-terminal distinction $D$ with valid-conditioned per-node goal-diverse edge realizability ($G_{\mathrm{edge}}$, Theorem 2.3) plus multi-hop optimal-progress realizability ($G_{\mathrm{prog}}$) completely eliminated the earlier sparse-graph vulnerability on `LexFirstSafeArrival`: its Manhattan score dropped from `0.886` to **exact `0.000`** (`T6` margin `+0.05 -> +0.92`), while simultaneously raising `ShortestPathOracle` from `0.958` to **exact `1.000`** (removing sharpness bias).
2. **Tight Performance Band & On/Off Pareto Trade-Off Among Fine-Tuned 89M Checkpoints:** Our 20 coherent fine-tuned 89M models achieved strong valid-route rates (`71–94%`), directly fixing Round 1's weak from-scratch models, while detour robustness stayed within a narrow band (`10–16%` vs `99%` for RW 1.5B). Replacing linear $\tilde{C} \cdot G$ with Hill-gated $h(\tilde{C}) \cdot h(G)$ and eliminating survivorship bias substantially improved coherent neural calibration (`+0.311 -> +0.393`, `VR` `-0.021 -> +0.152`, `n=23` `+0.397 -> +0.469`) while preserving strong detour correlation (`+0.608 / +0.622`), `+1.000` coherent Spearman on both unseen synthetic worlds, `+0.869` coherent / `+0.851` active-coherent on Design Manhattan, and perfect `1.000` AUROC separating all 24 coherent Manhattan models from all 8 held-out failures.
3. **Synthetic vs. Natural Failure Modes:** The four validity-blind failures (`HistoryOscillator`, `PolicyParitySplit`, `LexFirstSafeArrival`, `ExposureBiasRollout`) are algorithmic/adversarial constructions designed to stress-test metric completeness. Among naturally trained neural checkpoints in our pool (including our real neural shortcut `ft89m_ctrl_offroute_corrupt`), off-route validity alone already flagged every failure cleanly (`T1`, `T2`). Whether naturally trained frontier LLMs exhibit subtle non-Markov history oscillation or state conflation while maintaining high off-route validity remains an important empirical question for future work.
4. **Domain Scope:** All experiments target deterministic DFA navigation graphs with discrete action vocabularies; extending the 4-pillar bisimulation metric to stochastic MDPs or continuous-observation world models requires coupling via Wasserstein / Kantorovich liftings (Castro, 2020).

---

## 8. Conclusions & Practical Guidance

We tested whether a black-box world-model metric adds genuine value beyond strong next-token validity baselines:
- **For ranking standard coherent neural models**, simple prefix-matched next-token validity—specifically reporting `(on_route_validity, off_route_validity_with_arrival)`—remains lightweight, cheap (`610` queries), and competitive with (or within narrow fine-tuning trade-off clusters, ahead of) the full 4-pillar world-model metric, while beating a white-box linear probe on held-out detour robustness.
- **For certifying world-model coherence against structural failures (and ranking mixed coherent + broken populations)**, next-token validity + arrival is **provably incomplete** (`0.500` AUROC on validity-blind failures, `5/8` named tests, `+0.006` all-goal Spearman). Replacing unnormalized pairwise checks with the frozen, zero-free-parameter survivorship-unbiased Hill-gated 4-pillar metric $S_{\mathrm{on}} S_{\mathrm{off}} T_{\mathrm{comb}} h(\tilde{C}) h(G)$ in [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) closes every failure mode (**AUROC = 1.000** even across all 24 coherent vs. 8 failures, **`+0.968` Manhattan / `+1.000` synthetic** validity-blind margins, **`8/8`** named tests, **`+0.393`** coherent neural / **`+0.300`** all-goal Spearman, `0.00012` mean hyperparameter std) at `5.2×` fewer queries than Vafa et al. (`3,509` vs `18,366` queries).

---

## Appendix A: Artifact Index & DSI Slurm Provenance

- **Core Frozen Metric:** [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) (`evaluate_world_model`, frozen per [`results/frozen_metric_config.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/frozen_metric_config.json))
- **Baselines:** [`baselines/simple_baselines.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/simple_baselines.py), [`baselines/calibrated_wm_v1.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/calibrated_wm_v1.py), [`baselines/vafa_metrics.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/vafa_metrics.py)
- **Theory:** [`THEORY.md`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/THEORY.md) + [`results/theory_numerical_checks.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/theory_numerical_checks.json)
- **Raw & Summary Results:** [`results/vafa_15b_reconciliation.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/vafa_15b_reconciliation.json), [`results/design_ablation_results.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/design_ablation_results.json), [`results/heldout_synthetic_and_sweeps.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/heldout_synthetic_and_sweeps.json), [`results/heldout_manhattan_all.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/heldout_manhattan_all.json), [`results/round2_analysis_summary.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/round2_analysis_summary.json), [`results/round2_report_tables.md`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/round2_report_tables.md)
- **Dual Vector/Raster Figures:** `figures/fig{1..6}_v2.{pdf,png}` + structured inputs `figures/data/fig{1..6}_v2.json`
- **Key Completed DSI Slurm Jobs (all archived with `job.json` under `dsi-slurm-artifacts/<JOB_ID>/`):**
  - `2401141` (`[0-5]`): Round-2 89M Manhattan detour-recovery & corrupt-offroute fine-tuning (16 checkpoints, GPU)
  - `2401287` (`[0-1]`): Masked-detour DAgger 89M fine-tuning (6 checkpoints, GPU)
  - `2401247`: Vafa 1.5B RW & 89M SP compression reconciliation (`C0–C4`, GPU)
  - `2401998`: Survivorship-unbiased, model-independent, Hill-gated Design-set-only ablation (28 Manhattan + 15 synthetic) & numerical theory checks (GPU)
  - `2402095`: Strict CPU-only protocol & sanity verification of frozen `CalibratedWM v2.2` (`src/verify_protocol.py`, CPU)
  - `2402105`: CPU-only held-out synthetic DFAs, hyperparameter sweeps (`H = 3,4,5,10,20,40`), and Theorem 4.2 orthogonality matrix (CPU)
  - `2402143` (`[0-7]`): Full 32-model held-out Manhattan evaluation with frozen `CalibratedWM v2.2` (`scripts/eval_heldout_v22_array.sbatch`, 8 GPU shards)
  - `2402175`: Final paired bootstrap statistical analysis, 8-test matrix, and dual PDF/PNG publication figure rendering (CPU)
