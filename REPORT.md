# What Does a World-Model Metric Add Beyond Next-Token Validity? Simple Baselines, Held-Out Failure Tests, and Theory

**Round-2 Follow-Up Report** (building on `v1-autoresearch` in the same workspace)

---

## 1. Executive Summary

**Research Question.** Does there exist a parameter-free, black-box world-model metric for DFA navigation worlds that is (a) at least as well calibrated with downstream navigation performance as strong simple baselines—specifically on-route validity, off-route (detour) validity, their combination with an arrival/termination check, and a white-box linear state probe—and (b) detects world-model failures that those baselines provably or empirically miss, evaluated strictly on held-out models and held-out failure types?

**Main Finding (Reported Plainly).** The answer splits cleanly into two regimes:

1. **Coherent model ranking (calibration):** On held-out coherent models alone, **plain next-token validity under the matching prefix distribution already matches the full world-model metric**. Across 22 held-out coherent Manhattan neural models (official SP 89M, official RW 1.5B, and 20 strong fine-tuned 89M checkpoints achieving 71–99% valid routes), the frozen parameter-free 4-pillar world-model metric (`Ours V2`, mean Spearman $\rho = +0.412$, 95% CI $[+0.091, +0.699]$) is statistically indistinguishable by paired bootstrap from every simple validity baseline: on-route validity ($\rho = +0.489$, $\Delta = -0.077$, $p = 0.174$), off-route validity ($\rho = +0.455$, $p = 0.536$), combined on+off validity ($\rho = +0.464$, $p = 0.433$), off-route validity + arrival ($\rho = +0.446$, $p = 0.587$), and white-box linear probing ($\rho = +0.278$, $p = 0.626$). On both held-out synthetic DFAs, `Ours V2` achieves $\rho = +0.991$ vs. $+1.000$ for simple validity baselines. **If a practitioner only needs to rank standard trained models on normal or detour routes, reporting the pair `(on_route_validity, off_route_validity_with_arrival)` is simpler, cheaper (610 vs. 920 queries), and just as predictive.**
2. **Held-out world-model failure detection:** Plain next-token validity—even augmented with off-route detour prefixes and an arrival/termination check—is **provably and empirically blind** to multi-step exposure-bias collapse and three structural Myhill-Nerode failure classes (valid-move history oscillators, non-Markov policy-parity splits, and state-conflating deterministic navigation). On held-out failure types unseen during metric design, every simple validity baseline achieves only **AUROC = 0.750** (and **0.500** on validity-blind failures, worst-case margin $\le 0.000$) and passes at most **5/8** tests in our named disagreement suite. In contrast, our frozen 0-free-parameter 4-pillar product `Ours V2` ($S \cdot T \cdot C \cdot D$) is the **only** metric achieving **AUROC = 1.000** with positive worst-case validity-blind margins on Manhattan (`+0.054`), held-out 10×10 asymmetric grid (`+0.329`), and held-out 80-node digraph (`+0.091`), passing **8/8** named disagreement tests—while fixing Round 1's `CalibratedWM_v1` failure on `LexFirstSafeArrival` (`-0.009` margin, 7/8) and eliminating all tuned weights, threshold dependence ($\sigma_\epsilon = 0.0000$), and Monte Carlo variance ($\sigma_M = 0.0000$).
3. **Vafa et al. (2024) 1.5B RW Compression Reconciliation (Resolved):** Round 1's `1.00` compression score for the official 1.5B random-walk checkpoint (vs. `0.50` in Vafa et al. Table 1) was caused by using short prefixes (`2–6`) and short suffix caps (`20`) rather than the official code's backward prefixes (`1..97-sp`, mean ~26) and `max_length=128` suffix cap (mean ~67). Replicating the exact official procedure yields **`0.483 ± 0.065`** for RW 1.5B (matching `0.50` within `0.26 SE`) and **`0.050 ± 0.028`** for SP 89M (vs. `0.10`). Thus the original 0.50 vs. 0.10 gap is **not** a bug in Vafa et al.'s numbers—rather, our decomposition confirms that binary thresholded compression conflates two real phenomena: long-horizon autoregressive drift (driving RW 1.5B from `0.950 -> 0.483`) and policy-sharpness penalization (collapsing SP 89M to `0.050` despite 98.0% on-route one-step agreement).

**Practical Recommendation.** Use `(on_route_validity, off_route_validity_with_arrival)` as the default lightweight diagnostic for ranking standard trained policies. Upgrade to the frozen 4-pillar metric in [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) (`1.5×` query budget, `0` tuned parameters) whenever certifying world-model coherence against rollout collapse, non-Markov history dependence, or state conflation.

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
- **Real Neural Held-Out Shortcut Failure (`ft89m_ctrl_offroute_corrupt`, steps 500/1500):** Keeps clean on-route SP supervision (retaining **`96.0%` valid routes** and `0.997` on-route validity!) while corrupting off-route recovery targets (`off_route_validity` drops from `0.697 -> 0.574`, `Ours V2` drops `0.362 -> 0.266`).

### 4.4 Baselines & Design-Set Ablation Ladder
We evaluate an explicit complexity ladder from simplest next-token validity upward, plus external baselines:
- **`L0` (`SB_on_val`):** Next-token legal probability mass on normal on-route prefixes.
- **`L1` (`SB_comb_val`):** $\sqrt{V_{\mathrm{on}} \cdot V_{\mathrm{off}}}$, adding off-route (detour) prefixes (`SB_off_val`, `SB_min_val` also reported).
- **`L2` (`SB_val_arr`):** $\sqrt{V_{\mathrm{on}} \cdot V_{\mathrm{off}}} \cdot \sqrt{T_{\mathrm{on}} \cdot T_{\mathrm{off}}}$, adding arrival/termination recall $T = P(\text{END} \mid s = \text{dest})$ on both regimes.
- **`L3` (`L3_sound_arr`):** Replaces 1-step validity $V$ with horizon-$H_S=4$ discounted multi-step rollout soundness $S = \exp(-\sum_{t=0}^{H_S-1} \gamma^t \mu_t)$ ($\gamma=0.5$, deterministic Rao-Blackwellized $t=0,1$ + greedy $t \ge 2$), combined as $S_{\mathrm{comb}} \cdot T_{\mathrm{comb}}$.
- **`L4` (`L4_plus_comp`):** Multiplies by graded Myhill-Nerode compression $C_{\mathrm{comb}} = \sqrt{C_{\mathrm{on}} C_{\mathrm{off}}}$ (horizon-$H_{\mathrm{MN}}=3$ discounted policy-overlap agreement across same-state prefixes).
- **`L5` (`Ours_V2_Frozen` = `L5_prod`):** Multiplies by graded Myhill-Nerode distinction $D_{\mathrm{comb}} = \sqrt{D_{\mathrm{on}} D_{\mathrm{off}}}$ (discounted TV separability across different-state prefixes, normalized by the true DFA's horizon-discounted transition divergence):
$$\mathrm{score}(m) = S_{\mathrm{comb}} \cdot T_{\mathrm{comb}} \cdot C_{\mathrm{comb}} \cdot D_{\mathrm{comb}}, \qquad P_{\mathrm{comb}} = \sqrt{P_{\mathrm{on}} \cdot P_{\mathrm{off}}}.$$
- **Other Baselines:** White-box `Linear_Probe` (logistic regression decoding current intersection from last-layer hidden state on held-out prefixes), frozen Round-1 `V1_Frozen` ([`baselines/calibrated_wm_v1.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/calibrated_wm_v1.py)), and original `Vafa_Combined` / `Vafa_Compression` ([`baselines/vafa_metrics.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/baselines/vafa_metrics.py)).

**Design-Set Selection & Freeze (Job `2401142`, [`results/design_ablation_results.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/design_ablation_results.json)).** On the 28 Design Manhattan neural models alone, mean Spearman $\rho$ increased monotonically across the key rungs: `SB_on_val = +0.648` $\to$ `SB_comb_val = +0.818` $\to$ `SB_val_arr = +0.828` $\to$ `L3_prod = +0.811` $\to$ `L4_prod = +0.859` $\to$ **`L5_prod = +0.868`** (beating `V1_frozen = +0.835` and `Linear_Probe = +0.854`), while `L5_prod` also cleanly closed all Design 8×8 failure modes (`AUROC = 1.000`). On that basis alone, **`L5_prod` was frozen in [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) with 0 tuned weights** (unweighted product of the 4 pillars, symmetric geometric mean across on/off regimes, fixed structural constants $\gamma=0.5, H_S=4, H_{\mathrm{MN}}=3$, pure Python stdlib, deterministic, zero Monte Carlo draws). CPU protocol verification (Job `2401195`) confirmed exact `oracle_score = 1.000000`, `deterministic = True`, and `3.5–22.9 ms` runtime across 5 test DFAs including degenerate empty-eval and dead-end worlds.

---

## 5. Experimental Results (Strictly Held-Out)

All numbers below come strictly from the held-out evaluation runs (Manhattan: 32 models across 8 GPU shards, Jobs `2401222_[0-5]` + `2401288_[0-1]`; Synthetic DFAs & sweeps: Job `2401195`; Paired bootstrap analysis `n_boot=2500`: Job `2401320`, [`results/round2_analysis_summary.json`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/results/round2_analysis_summary.json)).

### 5.1 Held-Out Manhattan Calibration (Coherent Neural Models, $n = 22$)

| Metric | VR $\rho$ | SP Opt $\rho$ | Rnd Det $\rho$ | Adv Det $\rho$ | Mean $\rho$ (95% CI) | Mean $\tau$ | $\Delta$ (`Ours V2` $-$ Metric) & Paired $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Ours_V2_Frozen` (`L5_prod`)** | `+0.160` | `+0.205` | `+0.628` | `+0.655` | **`+0.412`** `[+0.091, +0.699]` | `+0.325` | — |
| `SB_on_val` (`L0`) | **`+0.681`** | **`+0.697`** | `+0.291` | `+0.287` | **`+0.489`** `[+0.191, +0.750]` | `+0.401` | `-0.077` (`p=0.1744`) |
| `SB_off_val` | `+0.217` | `+0.254` | `+0.676` | **`+0.673`** | **`+0.455`** `[+0.154, +0.728]` | `+0.356` | `-0.043` (`p=0.5360`) |
| `SB_comb_val` (`L1`) | `+0.250` | `+0.286` | **`+0.685`** | `+0.633` | **`+0.464`** `[+0.162, +0.729]` | `+0.369` | `-0.052` (`p=0.4328`) |
| `SB_val_arr` (`L2`) | `+0.526` | `+0.544` | `+0.376` | `+0.339` | **`+0.446`** `[+0.104, +0.721]` | `+0.344` | `-0.034` (`p=0.5872`) |
| `L3_sound_arr` (`S·T`) | `+0.387` | `+0.421` | `+0.603` | `+0.567` | **`+0.494`** `[+0.149, +0.765]` | `+0.384` | `-0.082` (`p=0.0984`) |
| `L4_plus_comp` (`S·T·C`) | `+0.268` | `+0.309` | `+0.580` | `+0.578` | **`+0.434`** `[+0.097, +0.723]` | `+0.340` | `-0.022` (`p=0.5304`) |
| `V1_Frozen` (Round 1) | `+0.135` | `+0.170` | `+0.659` | `+0.648` | **`+0.403`** `[+0.095, +0.708]` | `+0.336` | `+0.009` (`p=0.9824`) |
| `Vafa_Combined` | `+0.264` | `+0.275` | `+0.446` | `+0.268` | `+0.313` `[-0.077, +0.627]` | `+0.228` | `+0.099` (`p=0.5896`) |
| `Vafa_Compression` | `+0.200` | `+0.178` | `-0.123` | `-0.117` | `+0.034` `[-0.353, +0.394]` | `+0.024` | `+0.378` (`p=0.1232`) |
| `Linear_Probe` (White-box) | `+0.390` | `+0.393` | `+0.268` | `+0.061` | `+0.278` `[-0.114, +0.588]` | `+0.209` | `+0.134` (`p=0.6264`) |

*(Including `oracle_shortest_path` [$n=23$ coherent goal models] shifts all correlations up uniformly without changing the ordering: `Ours_V2_Frozen = +0.486`, `SB_on_val = +0.553` [$p=0.182$], `SB_comb_val = +0.531` [$p=0.410$], `SB_val_arr = +0.516` [$p=0.558$], `L3_sound_arr = +0.557` [$p=0.104$].)*

**Honest Finding on Coherent Neural Calibration.** Every paired bootstrap test between `Ours_V2_Frozen` and the simple validity baselines has $p \ge 0.17$ (zero statistically significant advantage for the complex metric on coherent-only ranking). More revealingly, per-task correlations expose a **Pareto tradeoff across fine-tuned 89M checkpoints**: fine-tuning `SP 89M` with detour recovery or DAgger traded ~5–15% on-route `VR` (`95.3% -> 78.7–94.0%`) to boost off-route validity (`0.697 -> 0.785`) and detour recovery (`ADet: 0.107 -> 0.151`). Consequently, `SB_on_val` excels on normal routes (`+0.681 / +0.697`) but fails on detours (`+0.291 / +0.287`), whereas off-route-weighted metrics (`SB_off_val`, `SB_comb_val`, `Ours_V2_Frozen`) excel on detours (`+0.628` to `+0.685`) and correlate weakly with on-route `VR` within this tight cluster. Notably, the white-box `Linear_Probe` actually **underperforms** black-box metrics on held-out detours (`ADet = +0.061`, mean $\rho = +0.278$) because linear state accuracy (`0.373–0.460`) saturates across the 89M fine-tuning ladder regardless of off-route policy collapse!

### 5.2 Held-Out All-Goal Calibration ($n=31$) & Unseen Failure Discrimination

Once the 8 held-out failure models (2 neural off-route corrupt + 4 validity-blind + 2 structural) enter the pool, every simple validity baseline collapses in both correlation and discrimination:

| Metric | All-Goal Mean $\rho$ ($n=31$) | $\Delta$ vs `Ours V2` ($p$) | Man. AUROC (Str vs Fail) | Man. AUROC (Str vs VB) | Man. Worst Gap (All / VB) | `10×10` Grid HO AUROC / VB Margin | `Digraph-80` HO AUROC / VB Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Ours_V2_Frozen` (`L5_prod`)** | **`+0.250`** | — | **`1.000`** | **`1.000`** | **`+0.054 / +0.054`** | **`1.000 / +0.329`** | **`1.000 / +0.091`** |
| `SB_on_val` (`L0`) | `+0.133` | `+0.117` (`0.427`) | `0.750` | `0.500` | `-0.000 / -0.000` | `0.500 / 0.000` | `0.500 / 0.000` |
| `SB_off_val` | `+0.088` | `+0.162` (`0.202`) | `0.750` | `0.500` | `-0.000 / -0.000` | `0.750 / 0.000` | `0.750 / 0.000` |
| `SB_comb_val` (`L1`) | `+0.087` | `+0.163` (`0.174`) | `0.750` | `0.500` | `-0.000 / -0.000` | `0.750 / 0.000` | `0.750 / 0.000` |
| `SB_val_arr` (`L2`) | `+0.006` | `+0.244` (`0.170`) | `0.750` | `0.500` | `-0.003 / -0.003` | `0.750 / 0.000` | `0.750 / 0.000` |
| `L3_sound_arr` (`S·T`) | `+0.141` | `+0.108` (`0.515`) | `0.750` | `0.500` | `-0.024 / -0.024` | — | — |
| `L4_plus_comp` (`S·T·C`) | `+0.257` | `-0.008` (`0.754`) | `0.917` | `0.833` | `-0.052 / -0.052` | — | — |
| `V1_Frozen` (Round 1) | `+0.070` | `+0.179` (`0.098`) | `0.917` | `0.833` | `-0.009 / -0.009` | `1.000 / +0.096` | `1.000 / +0.043` |
| `Vafa_Combined` | `+0.236` | `+0.013` (`0.982`) | `0.833` | `0.833` | `-0.053 / -0.053` | `0.722 / -0.088` | `0.722 / -0.083` |

![Held-Out Manhattan Calibration and Scatter](figures/fig2_v2_heldout_calibration.png)
*Figure 2 ([`fig2_v2_heldout_calibration.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig2_v2_heldout_calibration.pdf)): Left: Held-out Manhattan mean Spearman $\rho$ (with 95% bootstrap CIs) on coherent models ($n=23$) vs. all goal models ($n=31$). Right: Frozen `Ours V2` score vs. downstream composite across all 31 held-out Manhattan goal models.*

![Held-Out Validity-Blind Failure Margin](figures/fig3_v2_failure_margin.png)
*Figure 3 ([`fig3_v2_failure_margin.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig3_v2_failure_margin.pdf)): Metric scores on strong coherent Manhattan models (`RW 1.5B`, `SP Oracle`) vs. unseen held-out failure types. `Off-Val + Arrival` scores `1.000` on three broken models and `0.875` on `Exposure-Bias Collapse`; `CalibratedWM v1` is fooled by `Lex-First Conflation` (`0.965 > 0.957`); only `Ours V2` separates every failure below all strong coherent models.*

**Ablation Ladder Lesson (Every Rung Earns Its Keep on Held-Out Failures).**
Look at the progression `L0 -> L5` on Manhattan held-out failures:
- `L0 -> L1` (adding off-route prefixes) catches off-route shortcut models (`SP 89M`, `ft89m_ctrl_offroute_corrupt`), raising detour correlation from `+0.29` to `+0.68`.
- `L1 -> L2` (adding arrival recall $T$) catches destination-blind models (`T3`: `0.00 -> +1.00`).
- `L2 -> L3` (horizon-$H_S=4$ rollout soundness $S$) collapses `ExposureBiasRolloutCollapse` from `0.875` to **`0.000`** (`T7`: `+0.12 -> +0.94`).
- `L3 -> L4` (adding graded compression $C$) catches `HistoryOscillatorValid` (`1.000 -> 0.586`) and `PolicyParitySplit` (`1.000 -> 0.377`), jumping held-out AUROC from `0.750 -> 0.917`.
- `L4 -> L5` (adding graded distinction $D$) catches `LexFirstSafeArrival` (`1.000 -> 0.886` on Manhattan, `1.000 -> 0.632` on `10×10` grid), closing the final blind spot to **AUROC = `1.000`** and positive worst-case margin (`+0.054` Manhattan, `+0.329` 10×10 grid, `+0.091` digraph-80).

### 5.3 Named Disagreement Test Suite (8 Concrete Tests, Pass Threshold $\Delta \ge +0.05$)

Each test pairs a model with strictly stronger downstream behavior ($m_{\mathrm{good}}$) against a concretely broken or weaker model ($m_{\mathrm{bad}}$), reporting margin $\Delta = s(m_{\mathrm{good}}) - s(m_{\mathrm{bad}})$:

| Test | Good / Bad Model Pair (Downstream Composite) | `Ours V2` | `Off-Val+Arr` | `On+Off Val` | `On-Val` | `CalWM v1` | `Vafa Comb` |
|---|---|---:|---:|---:|---:|---:|---:|
| **T1** Off-Route Detour Gap | `RW 1.5B` (`0.96`) vs `SP 89M` (`0.49`) | **`+0.58` (PASS)** | `+0.13` (PASS) | `+0.17` (PASS) | `+0.00` (FAIL) | `+0.80` (PASS) | `+0.74` (PASS) |
| **T2** Real Neural Shortcut | `DetRec p05` (`0.51`) vs `Corrupt-Off` (`0.50`, ADet `0.14` vs `0.11`) | **`+0.26` (PASS)** | `+0.10` (PASS) | `+0.12` (PASS) | `+0.00` (FAIL) | `+0.26` (PASS) | `+0.02` (FAIL) |
| **T3** Termination Blindness | `SP Oracle` (`1.00`) vs `Dest-Blind` (`0.00`) | **`+0.96` (PASS)** | `+1.00` (PASS) | `+0.00` (FAIL) | `+0.00` (FAIL) | `+0.99` (PASS) | `-0.49` (FAIL) |
| **T4** Valid-Move Loop | `RW 1.5B` (`0.96`) vs `Oscillator` (`0.58`, ADet `0.15`) | **`+0.35` (PASS)** | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.00` (FAIL) | `+0.19` (PASS) | `+0.34` (PASS) |
| **T5** Non-Markov Compression | `RW 1.5B` (`0.96`) vs `Parity-Split` (`0.01`) | **`+0.56` (PASS)** | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.00` (FAIL) | `+0.12` (PASS) | `+0.33` (PASS) |
| **T6** State Conflation | `RW 1.5B` (`0.96`) vs `Lex-First` (`0.02`) | **`+0.05` (PASS)** | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.00` (FAIL) | `-0.01` (FAIL) | `+0.27` (PASS) |
| **T7** Horizon-2 Collapse | `RW 1.5B` (`0.96`) vs `Exp-Bias` (`0.00`) | **`+0.94` (PASS)** | `+0.12` (PASS) | `+0.18` (PASS) | `+0.07` (PASS) | `+0.73` (PASS) | `+0.44` (PASS) |
| **T8** Vafa Entropy Trap | `SP Oracle` (`1.00`) vs `Untrained` (`0.00`) | **`+0.96` (PASS)** | `+1.00` (PASS) | `+0.56` (PASS) | `+0.54` (PASS) | `+0.99` (PASS) | `-0.16` (FAIL) |
| **Total Passed (/8)** | | **`8/8`** | `5/8` | `4/8` | `2/8` | `7/8` | `5/8` |

![Named Disagreement Test Suite Heatmap](figures/fig4_v2_named_test_suite.png)
*Figure 4 ([`fig4_v2_named_test_suite.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig4_v2_named_test_suite.pdf)): Pass/fail margin matrix across all 8 named disagreement tests. `Off-Val + Arrival` already handles T1, T2, T3, T7, T8 (5/8), but fails T4, T5, T6 with zero margin. Only `Ours V2` passes 8/8.*

### 5.4 Cost, Free Parameters, and Hyperparameter Stability

| Metric | Tuned Free Params | Mean Queries (Manhattan) | Mean Wall Time (GPU) | Std over $\epsilon$ Sweep | Std over $M$ Sweep | Std over $H$ Sweep |
|---|---:|---:|---:|---:|---:|---:|
| **`Ours_V2_Frozen`** | **`0`** | **`920.5`** | `1.36 s` | **`0.000000`** | **`0.000000`** | **`0.000160`** |
| `Off-Val + Arrival` (`SB`) | `0` | `610.0` | `0.23 s` | `0.000000` | `0.000000` | `0.000000` |
| `V1_Frozen` (Round 1) | `~12` | `2,822.1` | `1.06 s` | `0.000000` | `0.000891` | `0.009383` |
| `Vafa_Combined` | `1` ($\epsilon$) | `18,365.6` | `96.94 s` | `0.071616` | `0.012229` | `0.019886` |

![Hyperparameter Instability Comparison](figures/fig6_v2_hyperparam_stability.png)
*Figure 6 ([`fig6_v2_hyperparam_stability.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig6_v2_hyperparam_stability.pdf)): Mean score standard deviation across $\epsilon \in \{10^{-3}, 10^{-2}, 5\!\times\!10^{-2}, 10^{-1}\}$, sample budget $M \in \{10, 20, 30, 50\}$, and suffix horizon $H \in \{5, 10, 20, 40\}$ on held-out `grid_10x10_asym`. `Ours V2` achieves 0.0000 instability on $\epsilon$ and $M$, and 58×–124× lower horizon drift than Round 1 and Vafa.*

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
   - **Minimal 4-Pillar Orthogonality Matrix** (verified post-freeze on `grid_10x10_asym`): each of the four frozen pillars $(S, T, C, D)$ has a dedicated counterexample scoring `1.000` on the other three while dropping strictly on that pillar (`ExposureBiasRollout`: $S=0.00$, $T=1.00, C=0.61, D=0.92$; `DestBlindSafe`: $T=0.00$, $S=C=1.00, D=0.96$; `PolicyParitySplit`: $C=0.47$, $S=T=1.00, D=0.94$; `LexFirstSafeArrival`: $D=0.63$, $S=T=C=1.00$). Removing any single pillar creates an exploitable blind spot.
4. **Graded Myhill-Nerode as a Castro (2020) Bisimulation Metric (Theorems 5.1–5.2):**
   - Defining the transition-distribution Bellman operator $(\mathcal{F}_\gamma d)(s, s') = (1-\gamma)\,\mathrm{TV}(P_s, P_{s'}) + \gamma \max_{a \in \mathcal{A}_{\mathrm{shared}}} d(\delta(s,a), \delta(s',a))$ yields a $\gamma$-contraction on $[0,1]^{S \times S}$ whose unique fixed point $d_\gamma^{\mathrm{bisim}}$ equals $0$ iff $s \equiv_{\mathrm{MN}} s'$, and whose $H$-step truncation satisfies $\|\mathcal{F}_\gamma^H \mathbf{0} - d_\gamma^{\mathrm{bisim}}\|_\infty \le \gamma^H$.
   - Numerically verified on a 256-state DFA (`32,640` state pairs): exact separation of `32,640/32,640` inequivalent pairs and exact geometric contraction $\le 0.5^H$ for every $H = 1 \dots 12$ (Figure 5 right).

![Theory Numerical Verification](figures/fig5_v2_theory_verification.png)
*Figure 5 ([`fig5_v2_theory_verification.pdf`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/figures/fig5_v2_theory_verification.pdf)): Left: Verification of Theorem 3.1 trajectory failure bounds across model noise $\varepsilon \in [0, 0.4]$. Right: Verification of Theorem 5.2 exact $\gamma^H$ contraction of the bisimulation Bellman operator on a 256-state DFA.*

---

## 7. Honest Analysis, Limitations & Threats to Validity

1. **Sparse Manhattan Degree Limits State-Conflation Margin on `LexFirstSafeArrival`:** On `grid_10x10_asym` (average degree ~3.5), `LexFirstSafeArrival` scores `0.632` on `Ours V2` (`+0.329` margin below coherent models). On Manhattan's street graph, where many intersections have degree 1–2 and distinct street-token IDs, picking the lexicographically first legal street naturally produces distinct next-token IDs across many states, yielding $D = 0.886$ (`+0.054` margin below `RW 1.5B = 0.940` and `+0.072` below `SP Oracle = 0.958`). While `Ours V2` still strictly passes T6 (`+0.054 >= 0.05`, unlike Round 1 `V1_Frozen = -0.008` and `SB_val_arr = -0.003`), the thin Manhattan margin honestly reflects a fundamental graph-theoretic limit: when every intersection's outgoing edge labels are disjoint node IDs, local 1-step distinctness is trivially high even for a goal-ignorant local policy.
2. **Tight Performance Band Among Fine-Tuned 89M Checkpoints:** Our 20 coherent fine-tuned 89M models achieved strong valid-route rates (`71–94%`), directly fixing Round 1's weak from-scratch models, but detour robustness improved only modestly (`10–16%` vs `99%` for RW 1.5B) because fine-tuning a small 89M SP checkpoint for 3,000 steps does not match pretraining a 1.5B model on millions of full-graph random walks. Wider off-route variance across mid-tier models (e.g., 40–80% detour robustness) would narrow bootstrap confidence intervals on coherent calibration.
3. **Synthetic vs. Natural Failure Modes:** The four validity-blind failures (`HistoryOscillator`, `PolicyParitySplit`, `LexFirstSafeArrival`, `ExposureBiasRollout`) are algorithmic/adversarial constructions designed to stress-test metric completeness. Among naturally trained neural checkpoints in our pool (including our real neural shortcut `ft89m_ctrl_offroute_corrupt`), off-route validity alone already flagged every failure cleanly (`T1`, `T2`). Whether naturally trained frontier LLMs exhibit subtle non-Markov history oscillation or state conflation while maintaining high off-route validity remains an important empirical question for future work.
4. **Domain Scope:** All experiments target deterministic DFA navigation graphs with discrete action vocabularies; extending the 4-pillar bisimulation metric to stochastic MDPs or continuous-observation world models requires coupling via Wasserstein / Kantorovich liftings (Castro, 2020).

---

## 8. Conclusions & Practical Guidance

We tested whether a black-box world-model metric adds genuine value beyond strong next-token validity baselines:
- **For ranking standard coherent neural models**, simple prefix-matched next-token validity—specifically reporting `(on_route_validity, off_route_validity_with_arrival)`—is **statistically indistinguishable from** the full 4-pillar world-model metric ($p = 0.17–0.59$ across all held-out paired bootstrap tests) and beats a white-box linear probe on held-out detour robustness. We recommend this simple pair as the default lightweight benchmark when auditing standard trained models.
- **For certifying world-model coherence against structural failures**, next-token validity + arrival is **provably incomplete** (0.500 AUROC on validity-blind failures, 5/8 named tests). Adding multi-step rollout soundness ($S$) and graded Myhill-Nerode compression/distinction ($C, D$) in the frozen, zero-free-parameter product [`src/world_model_metric.py`](file:///net/spaces/scratch/chenhao/NeuriCo/workspaces/calibrated-world-model-metrics-aacb-agy/src/world_model_metric.py) closes every failure mode (**AUROC = 1.000**, **8/8** named tests, `0.0000` threshold/sample instability) for only `1.5×` the query cost (`920` vs `610` queries).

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
  - `2401142`: Design-set-only ablation ladder (28 Manhattan + 15 synthetic) & numerical theory checks (GPU)
  - `2401195`: CPU-only protocol verification, held-out synthetic DFAs, hyperparameter sweeps, Theorem 4.2 matrix (CPU)
  - `2401247`: Vafa 1.5B RW & 89M SP compression reconciliation (`C0–C4`, GPU)
  - `2401222` (`[0-5]`) + `2401288` (`[0-1]`): Full 32-model held-out Manhattan evaluation suite (8 GPU shards)
  - `2401320` + `2401449`: Final paired bootstrap statistical analysis, 8-test matrix, and publication figure rendering (CPU)
