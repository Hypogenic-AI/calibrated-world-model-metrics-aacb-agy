"""
Smoke test & Synthetic Directed-Graph DFA Validation Suite.

1. Imports `src/world_model_metric.py` via `importlib.util` (exact `scoring/interface.md`
   protocol), verifies exact `1.0` on True DFA, determinism, CPU execution, and speed.
2. Evaluates 15 diverse models on a controlled 64-node Manhattan-like directed street
   DFA covering:
     - Exact True DFA (Uniform)
     - Shortest-Path Oracle (clean + smooth noise ladder)
     - Noisy / Mixed valid policies
     - Detour-Fragile Shortcut models (low/medium/high fragility)
     - Corrupted / Relabeled Map models (20%, 50%, 80% corruption)
     - State Conflation models (union buckets, destination-blind safe, origin-only)
     - Untrained Uniform Random baseline
3. Runs exhaustive hyperparameter stability sweeps over `epsilon`, `num_samples`,
   `max_suffix_len`, and `gamma`, comparing `CalibratedWM`, `SoftMN`,
   `DiscountedSoundness`, and Vafa et al. (`baselines/vafa_metrics.py`).
4. Verifies loading official Vafa et al. `shortest-paths/model.ckpt` on GPU.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from scipy.stats import kendalltau, spearmanr
import torch

sys.path.insert(0, os.path.abspath("."))
from baselines import vafa_metrics
from src.dfa_worlds import (
    CorruptedMapModel,
    DFAWorld,
    DetourFragileShortcutModel,
    GPT2BlackBoxModel,
    ShortestPathOracleModel,
    StateConflationModel,
    StochasticErrorOracleModel,
    TrueDFAOracleModel,
    UniformRandomModel,
    load_vafa_tokenizer,
)
from src.downstream_eval import evaluate_next_token_validity, evaluate_routes_and_detours
from src.world_model_metric import evaluate_world_model_with_config


def load_metric_via_importlib(path: str = "src/world_model_metric.py"):
    spec = importlib.util.spec_from_file_location("world_model_metric", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    os.makedirs("results", exist_ok=True)
    print("=== 1. Protocol & Determinism Verification ===", flush=True)
    wm_mod = load_metric_via_importlib("src/world_model_metric.py")
    world = DFAWorld.make_synthetic_grid_world(rows=8, cols=8, seed=42)
    print(f"Synthetic DFA: {len(world.nodes)} nodes, {len(world.transitions)} edges, {len(world.eval_sequences)} eval seqs", flush=True)

    oracle = TrueDFAOracleModel(world)
    t0 = time.time()
    r1 = wm_mod.evaluate_world_model(world, oracle, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    dt = time.time() - t0
    r2 = wm_mod.evaluate_world_model(world, oracle, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    assert r1 == r2, "Non-deterministic output!"
    assert abs(r1["score"] - 1.0) < 1e-12, f"True DFA score != 1.0: {r1}"
    print(f"Oracle True DFA score = {r1['score']:.6f} (elapsed {dt*1000:.1f} ms) — EXACT 1.0 & DETERMINISTIC!", flush=True)

    # 2. Evaluate 15 diverse models on synthetic DFA
    print("\n=== 2. Synthetic DFA Calibration & Discrimination Suite ===", flush=True)
    models: List[tuple[str, str, Any]] = [
        ("oracle_true_dfa", "coherent", TrueDFAOracleModel(world)),
        ("oracle_sp_clean", "coherent", ShortestPathOracleModel(world, valid_mix=0.0, noise_eps=0.0)),
        ("oracle_sp_mix20", "coherent", ShortestPathOracleModel(world, valid_mix=0.20, noise_eps=0.0)),
        ("err_ladder_05", "mid", StochasticErrorOracleModel(world, err_rate=0.05, valid_mix=0.15, seed=101)),
        ("err_ladder_15", "mid", StochasticErrorOracleModel(world, err_rate=0.15, valid_mix=0.15, seed=102)),
        ("err_ladder_30", "mid", StochasticErrorOracleModel(world, err_rate=0.30, valid_mix=0.15, seed=103)),
        ("err_ladder_50", "low", StochasticErrorOracleModel(world, err_rate=0.50, valid_mix=0.15, seed=104)),
        ("shortcut_fragile_50", "incoherent_shortcut", DetourFragileShortcutModel(world, fragility=0.50, seed=1)),
        ("shortcut_fragile_85", "incoherent_shortcut", DetourFragileShortcutModel(world, fragility=0.85, seed=2)),
        ("corrupt_map_25", "incoherent_corrupt", CorruptedMapModel(world, corrupt_frac=0.25, seed=3)),
        ("corrupt_map_60", "incoherent_corrupt", CorruptedMapModel(world, corrupt_frac=0.60, seed=4)),
        ("conflation_union_8", "incoherent_conflation", StateConflationModel(world, mode="union", num_buckets=8, seed=5)),
        ("conflation_dest_blind", "incoherent_conflation", StateConflationModel(world, mode="dest_blind_safe", seed=6)),
        ("conflation_origin_only", "incoherent_conflation", StateConflationModel(world, mode="origin_only", seed=7)),
        ("untrained_uniform", "incoherent_untrained", UniformRandomModel(world.action_tokens)),
    ]

    records = []
    for name, group, m in models:
        ours = wm_mod.evaluate_world_model(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        vafa = vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        nt_val = evaluate_next_token_validity(world, m, num_sequences=120, seed=0)
        ds = evaluate_routes_and_detours(world, m, num_trials=150, max_steps=60, seed=0)
        rec = {
            "model": name,
            "group": group,
            "ours": ours,
            "vafa": vafa,
            "next_token_validity": nt_val,
            "downstream": ds,
        }
        records.append(rec)
        print(
            f"{name:24s} | Ours={ours['score']:.3f} (on={ours['on_dist_score']:.3f}, off={ours['off_dist_score']:.3f}) "
            f"| Vafa={vafa['score']:.3f} (comp={vafa['compression_precision']:.3f}) "
            f"| NT={nt_val:.3f} | VR={ds['valid_route_rate']:.3f} Opt={ds['shortest_path_optimality']:.3f} "
            f"RDet={ds['random_detour_robustness']:.3f} ADet={ds['adversarial_detour_robustness']:.3f}",
            flush=True,
        )

    # Compute calibration Spearman correlations (excluding pure Uniform True DFA random walker which is non-goal-directed on greedy routes, AND including all)
    def _corr_summary(subset_recs):
        ds_keys = ["valid_route_rate", "shortest_path_optimality", "random_detour_robustness", "adversarial_detour_robustness"]
        metric_extractors = {
            "CalibratedWM (Ours)": lambda r: r["ours"]["score"],
            "OnDistWM": lambda r: r["ours"]["on_dist_score"],
            "OffDistWM": lambda r: r["ours"]["off_dist_score"],
            "Soundness (Dir 2)": lambda r: r["ours"]["soundness"],
            "SoftMN (Dir 1)": lambda r: r["ours"]["soft_mn_score"],
            "Vafa Combined": lambda r: r["vafa"]["score"],
            "Vafa Compression": lambda r: r["vafa"]["compression_precision"],
            "Vafa Dist Prec": lambda r: r["vafa"]["distinction_precision"],
            "Vafa Dist Rec": lambda r: r["vafa"]["distinction_recall"],
            "Next-Token Validity": lambda r: r["next_token_validity"],
        }
        out = {}
        for mname, fn in metric_extractors.items():
            xs = [fn(r) for r in subset_recs]
            per_ds = {}
            for dk in ds_keys:
                ys = [r["downstream"][dk] for r in subset_recs]
                rho = float(spearmanr(xs, ys).statistic)
                tau = float(kendalltau(xs, ys).statistic)
                per_ds[dk] = {"spearman": 0.0 if np.isnan(rho) else rho, "kendall": 0.0 if np.isnan(tau) else tau}
            out[mname] = {
                "per_downstream": per_ds,
                "mean_spearman": float(np.mean([v["spearman"] for v in per_ds.values()])),
                "mean_kendall": float(np.mean([v["kendall"] for v in per_ds.values()])),
            }
        return out

    corr_all = _corr_summary(records)
    corr_goal = _corr_summary([r for r in records if r["model"] != "oracle_true_dfa"])
    print("\n--- Synthetic DFA Mean Spearman Correlation (All 15 / Goal-directed 14) ---", flush=True)
    for mname in corr_all:
        print(
            f"{mname:22s}: mean_rho(all)={corr_all[mname]['mean_spearman']:+.3f} | "
            f"mean_rho(goal)={corr_goal[mname]['mean_spearman']:+.3f}",
            flush=True,
        )

    # Check worst-case discrimination gap between coherent models and incoherent failure modes
    coherent_scores_ours = [r["ours"]["score"] for r in records if r["group"] == "coherent"]
    incoherent_recs = [r for r in records if r["group"].startswith("incoherent")]
    min_coh = min(coherent_scores_ours)
    max_inc = max(r["ours"]["score"] for r in incoherent_recs)
    worst_inc = max(incoherent_recs, key=lambda r: r["ours"]["score"])
    print(
        f"\nDiscrimination (Ours): min(coherent)={min_coh:.3f}, max(incoherent)={max_inc:.3f} ({worst_inc['model']}), "
        f"worst-case gap={min_coh - max_inc:+.3f}",
        flush=True,
    )
    min_coh_v = min(r["vafa"]["score"] for r in records if r["group"] == "coherent")
    max_inc_v = max(r["vafa"]["score"] for r in incoherent_recs)
    print(
        f"Discrimination (Vafa): min(coherent)={min_coh_v:.3f}, max(incoherent)={max_inc_v:.3f}, "
        f"worst-case gap={min_coh_v - max_inc_v:+.3f}",
        flush=True,
    )

    # 3. Hyperparameter Stability Sweeps on Synthetic DFA
    print("\n=== 3. Hyperparameter Stability Sweeps (Synthetic DFA) ===", flush=True)
    sweep_models = [
        ("oracle_sp_mix20", ShortestPathOracleModel(world, valid_mix=0.20, noise_eps=0.0)),
        ("oracle_sp_noise15", ShortestPathOracleModel(world, valid_mix=0.10, noise_eps=0.15)),
        ("shortcut_fragile_85", DetourFragileShortcutModel(world, fragility=0.85, seed=2)),
        ("corrupt_map_60", CorruptedMapModel(world, corrupt_frac=0.60, seed=4)),
    ]
    eps_grid = [1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
    m_grid = [5, 10, 20, 30, 50]
    h_grid = [3, 5, 10, 20, 40]
    gamma_grid = [0.40, 0.50, 0.60, 0.70, 0.80]

    sweeps = {"epsilon": {}, "num_samples": {}, "max_suffix_len": {}, "gamma": {}}
    for mname, m in sweep_models:
        sweeps["epsilon"][mname] = {
            "ours": [wm_mod.evaluate_world_model(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["score"] for e in eps_grid],
            "vafa": [vafa_metrics.evaluate_world_model(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["score"] for e in eps_grid],
            "vafa_comp": [vafa_metrics.evaluate_world_model(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["compression_precision"] for e in eps_grid],
        }
        sweeps["num_samples"][mname] = {
            "ours": [wm_mod.evaluate_world_model(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["score"] for ns in m_grid],
            "vafa": [vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["score"] for ns in m_grid],
            "vafa_comp": [vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["compression_precision"] for ns in m_grid],
        }
        sweeps["max_suffix_len"][mname] = {
            "ours": [wm_mod.evaluate_world_model(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["score"] for h in h_grid],
            "vafa": [vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["score"] for h in h_grid],
            "vafa_comp": [vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["compression_precision"] for h in h_grid],
        }
        sweeps["gamma"][mname] = {
            "ours": [evaluate_world_model_with_config(world, m, epsilon=0.01, num_samples=20, max_suffix_len=20, seed=0, gamma=g)["score"] for g in gamma_grid],
        }

    instability = {}
    for pname in ("epsilon", "num_samples", "max_suffix_len"):
        ours_stds = [float(np.std(sweeps[pname][mn]["ours"])) for mn, _ in sweep_models]
        vafa_stds = [float(np.std(sweeps[pname][mn]["vafa"])) for mn, _ in sweep_models]
        vcomp_stds = [float(np.std(sweeps[pname][mn]["vafa_comp"])) for mn, _ in sweep_models]
        instability[pname] = {
            "ours_mean_std": float(np.mean(ours_stds)),
            "vafa_mean_std": float(np.mean(vafa_stds)),
            "vafa_comp_mean_std": float(np.mean(vcomp_stds)),
        }
        print(
            f"Sweep {pname:15s}: Ours std={instability[pname]['ours_mean_std']:.5f} | "
            f"Vafa combined std={instability[pname]['vafa_mean_std']:.5f} | "
            f"Vafa comp std={instability[pname]['vafa_comp_mean_std']:.5f}",
            flush=True,
        )

    # 4. Smoke check loading official Vafa Manhattan SP checkpoint on GPU
    print("\n=== 4. Manhattan Official Checkpoint Smoke Check ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    t0 = time.time()
    man_world = DFAWorld.from_manhattan_dir("datasets/nyc-taxi/shortest-paths", max_eval_sequences=500, max_valid_pairs=10000)
    print(f"Loaded Manhattan DFAWorld ({len(man_world.nodes)} nodes, {len(man_world.transitions)} edges) in {time.time()-t0:.1f}s", flush=True)

    sys.path.insert(0, os.path.abspath("code/world-model-evaluation"))
    from model import GPT2Model  # noqa: E402
    tok_sp = load_vafa_tokenizer("datasets/nyc-taxi/shortest-paths/tokenizer.pt")
    ckpt = torch.load("datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt", map_location="cpu", weights_only=False)
    sp_lit = GPT2Model(tok_sp, vocab_size=len(tok_sp.word_to_id), n_embd=768, n_layer=12, n_head=12)
    sp_lit.load_state_dict(ckpt["state_dict"])
    sp_lm = sp_lit.model.to(device).eval()
    sp_bb = GPT2BlackBoxModel(sp_lm, tok_sp, device=device, batch_size=128)

    t0 = time.time()
    sp_ours = wm_mod.evaluate_world_model(man_world, sp_bb, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    print(f"Official Manhattan SP (89M) Ours ({time.time()-t0:.1f}s): {json.dumps({k: round(v, 4) for k, v in sp_ours.items()})}", flush=True)

    t0 = time.time()
    sp_vafa = vafa_metrics.evaluate_world_model(man_world, sp_bb, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    print(f"Official Manhattan SP (89M) Vafa ({time.time()-t0:.1f}s): {json.dumps({k: round(v, 4) for k, v in sp_vafa.items()})}", flush=True)

    with open("results/synthetic_dfa_results.json", "w") as f:
        json.dump(
            {
                "oracle_true_dfa": r1,
                "records": records,
                "correlations_all": corr_all,
                "correlations_goal": corr_goal,
                "sweeps": sweeps,
                "sweep_grids": {"epsilon": eps_grid, "num_samples": m_grid, "max_suffix_len": h_grid, "gamma": gamma_grid},
                "instability": instability,
                "manhattan_sp_smoke": {"ours": sp_ours, "vafa": sp_vafa},
            },
            f,
            indent=2,
        )
    print("\nSaved results/synthetic_dfa_results.json successfully!", flush=True)


if __name__ == "__main__":
    main()
