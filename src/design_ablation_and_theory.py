"""
Design-Set-Only Ablation Ladder & Numerical Theory Verification (Theorems 1-4).

STRICT ANTI-LEAKAGE GUARANTEE:
  - Evaluates ONLY design-set models and design-set failure modes:
      * Design Synthetic 8x8 Grid DFA (seed=42) with Round-1 models & design failure modes.
      * Design Manhattan neural checkpoints from Round 1 (12M regimes + Round-1 FT regimes)
        and Round-1 design diagnostic failure modes.
  - NEVER touches held-out models (`vafa_official_sp_89M`, `vafa_official_rw_1.5B`,
    Round-2 `ft89m_detrec_*`, `ft89m_sp_rw_rec`, `ft89m_ctrl_offroute_corrupt`),
    held-out synthetic DFA worlds, or held-out failure types!

Also executes Part 2: Exact numerical verification of Theorems 1-4 for THEORY.md
on small synthetic DFAs (including exact value-iteration bisimulation fixed point).
"""

from __future__ import annotations

import gc
import glob
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, os.path.abspath("."))
from baselines import calibrated_wm_v1, simple_baselines, vafa_metrics
from src.ablation_ladder import evaluate_ablation_ladder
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
from src.downstream_eval import evaluate_routes_and_detours


def _mean_spearman(xs: List[float], ds_list: List[Dict[str, float]]) -> Tuple[float, Dict[str, float]]:
    keys = ["valid_route_rate", "shortest_path_optimality", "random_detour_robustness", "adversarial_detour_robustness"]
    per = {}
    for k in keys:
        ys = [d[k] for d in ds_list]
        if np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
            per[k] = 0.0
        else:
            r = float(spearmanr(xs, ys).statistic)
            per[k] = 0.0 if np.isnan(r) else r
    return float(np.mean(list(per.values()))), per


def _eval_design_synthetic_world(world: DFAWorld, label: str) -> Dict[str, Any]:
    print(f"\n--- Design Synthetic World: {label} ({len(world.nodes)} nodes, {len(world.transitions)} edges) ---", flush=True)
    degs = [len(world.valid_turns.get(q, ())) for q in world.nodes]
    print(f"    Mean out-degree={np.mean(degs):.2f}, max={max(degs)}, choice nodes(>=2)={sum(d >= 2 for d in degs)}", flush=True)
    models: List[Tuple[str, str, Any]] = [
        ("oracle_true_dfa", "coherent_oracle", TrueDFAOracleModel(world)),
        ("oracle_sp_clean", "coherent_goal", ShortestPathOracleModel(world, valid_mix=0.0, noise_eps=0.0)),
        ("oracle_sp_mix20", "coherent_goal", ShortestPathOracleModel(world, valid_mix=0.20, noise_eps=0.0)),
        ("err_ladder_05", "coherent_goal", StochasticErrorOracleModel(world, err_rate=0.05, valid_mix=0.15, seed=101)),
        ("err_ladder_15", "coherent_goal", StochasticErrorOracleModel(world, err_rate=0.15, valid_mix=0.15, seed=102)),
        ("err_ladder_30", "coherent_goal", StochasticErrorOracleModel(world, err_rate=0.30, valid_mix=0.15, seed=103)),
        ("err_ladder_50", "coherent_goal", StochasticErrorOracleModel(world, err_rate=0.50, valid_mix=0.15, seed=104)),
        # Design failure modes (visible in Round 1 ONLY)
        ("shortcut_fragile_50", "design_fail", DetourFragileShortcutModel(world, fragility=0.50, seed=1)),
        ("shortcut_fragile_85", "design_fail", DetourFragileShortcutModel(world, fragility=0.85, seed=2)),
        ("corrupt_map_25", "design_fail", CorruptedMapModel(world, corrupt_frac=0.25, seed=3)),
        ("corrupt_map_60", "design_fail", CorruptedMapModel(world, corrupt_frac=0.60, seed=4)),
        ("conflation_union_8", "design_fail", StateConflationModel(world, mode="union", num_buckets=8, seed=5)),
        ("conflation_dest_blind", "design_fail", StateConflationModel(world, mode="dest_blind_safe", seed=6)),
        ("conflation_origin_only", "design_fail", StateConflationModel(world, mode="origin_only", seed=7)),
        ("untrained_uniform", "design_fail", UniformRandomModel(world.action_tokens)),
    ]

    recs = []
    for name, grp, m in models:
        sb = simple_baselines.evaluate_simple_baselines(world, m, seed=0)
        v1 = calibrated_wm_v1.evaluate_world_model(world, m, seed=0)
        lad = evaluate_ablation_ladder(world, m, seed=0)
        ds = evaluate_routes_and_detours(world, m, num_trials=150, max_steps=60, seed=0)
        recs.append({"id": name, "group": grp, "simple": sb, "v1": v1, "ladder": lad, "downstream": ds})
        print(
            f"  {name:24s} | SB={sb['score']:.3f} | v22={lad['GatedProd_v22_legacy']:.3f} "
            f"GCh4={lad['GatedCore_h4_blend']:.3f} GCh6={lad['GatedCore_h6_blend']:.3f} "
            f"GHh4={lad['GatedHalf_h4_blend']:.3f} GHh6={lad['GatedHalf_h6_blend']:.3f} | "
            f"Ge={lad['g_edge']:.2f}(leg={lad['g_edge_legacy']:.2f}) C={lad['c_comb']:.2f} | DS={ds['downstream_composite']:.3f}",
            flush=True,
        )

    cand_names = [
        ("SB_on_val", lambda r: r["simple"]["on_route_validity"]),
        ("SB_off_val", lambda r: r["simple"]["off_route_validity"]),
        ("SB_comb_val", lambda r: r["simple"]["combined_validity"]),
        ("SB_val_arr", lambda r: r["simple"]["off_route_validity_with_arrival"]),
        ("V1_frozen", lambda r: r["v1"]["score"]),
        ("GatedProd_v22_legacy", lambda r: r["ladder"]["GatedProd_v22_legacy"]),
        ("GatedProd_blend", lambda r: r["ladder"]["GatedProd_blend"]),
        ("GatedCore_blend", lambda r: r["ladder"]["GatedCore_blend"]),
        ("GatedCore_h4_blend", lambda r: r["ladder"]["GatedCore_h4_blend"]),
        ("GatedCore_h6_blend", lambda r: r["ladder"]["GatedCore_h6_blend"]),
        ("GatedHalf_h4_blend", lambda r: r["ladder"]["GatedHalf_h4_blend"]),
        ("GatedHalf_h6_blend", lambda r: r["ladder"]["GatedHalf_h6_blend"]),
        ("GatedProd_h4_blend", lambda r: r["ladder"]["GatedProd_h4_blend"]),
        ("GatedProd_h6_blend", lambda r: r["ladder"]["GatedProd_h6_blend"]),
        ("GatedCore_h4_geom", lambda r: r["ladder"]["GatedCore_h4_geom"]),
        ("GatedCore_h6_geom", lambda r: r["ladder"]["GatedCore_h6_geom"]),
        ("GatedHalf_h4_geom", lambda r: r["ladder"]["GatedHalf_h4_geom"]),
        ("GatedHalf_h6_geom", lambda r: r["ladder"]["GatedHalf_h6_geom"]),
        ("GatedProd_h4_geom", lambda r: r["ladder"]["GatedProd_h4_geom"]),
        ("GatedProd_h6_geom", lambda r: r["ladder"]["GatedProd_h6_geom"]),
    ]

    goal_recs = [r for r in recs if r["group"] != "coherent_oracle"]
    coh_goal_recs = [r for r in recs if r["group"] == "coherent_goal"]
    strong_oracles = [r for r in recs if r["id"] in ("oracle_true_dfa", "oracle_sp_clean", "oracle_sp_mix20")]
    strong_incl_noisy = [
        r for r in recs
        if r["id"] in ("oracle_true_dfa", "oracle_sp_clean", "oracle_sp_mix20", "err_ladder_05", "err_ladder_15")
    ]
    fails = [r for r in recs if r["group"] == "design_fail"]
    conflation_fails = [
        r for r in recs
        if r["id"] in ("conflation_union_8", "conflation_dest_blind", "conflation_origin_only", "untrained_uniform")
    ]

    summary = {}
    for cname, fn in cand_names:
        rho, _per = _mean_spearman([fn(r) for r in goal_recs], [r["downstream"] for r in goal_recs])
        rho_coh, _per_c = _mean_spearman([fn(r) for r in coh_goal_recs], [r["downstream"] for r in coh_goal_recs])
        auroc_ora = float(roc_auc_score([1] * len(strong_oracles) + [0] * len(fails), [fn(r) for r in strong_oracles] + [fn(r) for r in fails]))
        gap_ora = float(min(fn(r) for r in strong_oracles) - max(fn(r) for r in fails))
        auroc_noisy = float(roc_auc_score([1] * len(strong_incl_noisy) + [0] * len(fails), [fn(r) for r in strong_incl_noisy] + [fn(r) for r in fails]))
        gap_noisy = float(min(fn(r) for r in strong_incl_noisy) - max(fn(r) for r in fails))
        min_strong_noisy = float(min(fn(r) for r in strong_incl_noisy))
        max_conflation = float(max(fn(r) for r in conflation_fails))
        conflation_margin = float(min_strong_noisy - max_conflation)
        summary[cname] = {
            "mean_spearman_goal": rho,
            "mean_spearman_coh_goal": rho_coh,
            "design_auroc": auroc_ora,
            "design_worst_gap": gap_ora,
            "design_auroc_incl_noisy": auroc_noisy,
            "design_worst_gap_incl_noisy": gap_noisy,
            "min_strong_coh_incl_noisy": min_strong_noisy,
            "design_conflation_margin": conflation_margin,
        }
    print(f"\n--- Design Synthetic Summary ({label}) ---", flush=True)
    for cname, st in summary.items():
        print(
            f"  {cname:22s}: rho_coh={st['mean_spearman_coh_goal']:+.3f} | "
            f"AUROC(ora/noisy)={st['design_auroc']:.3f}/{st['design_auroc_incl_noisy']:.3f} | "
            f"gap(ora/noisy)={st['design_worst_gap']:+.3f}/{st['design_worst_gap_incl_noisy']:+.3f} | "
            f"minStr={st['min_strong_coh_incl_noisy']:.3f} confMgn={st['design_conflation_margin']:+.3f}",
            flush=True,
        )
    return {"records": recs, "summary": summary}


def run_design_synthetic_ablation() -> Dict[str, Any]:
    print("\n=== PART 1A: Design Synthetic Grid DFAs Ablation (Design Split ONLY) ===", flush=True)
    world_8x8 = DFAWorld.make_synthetic_grid_world(rows=8, cols=8, seed=42)
    res_8x8 = _eval_design_synthetic_world(world_8x8, "design_grid_8x8")
    # Higher-degree Design-Set grid sanity check (zero held-out leakage; tests degree-invariance of G_edge)
    world_dense = DFAWorld.make_synthetic_grid_world(rows=6, cols=6, oneway_prob=0.10, diag_prob=0.80, seed=77)
    res_dense = _eval_design_synthetic_world(world_dense, "design_dense_grid_6x6")
    return {
        "records": res_8x8["records"],
        "summary": res_8x8["summary"],
        "dense_design_grid": res_dense,
    }


def run_design_manhattan_ablation(device: torch.device) -> Dict[str, Any]:
    print("\n=== PART 1B: Design Manhattan Neural Models Ablation (Design Split ONLY) ===", flush=True)
    # Reuse Round-1 downstream numbers for existing Round-1 checkpoints to save time (already measured on exact same heldout!)
    with open("results/manhattan_all_models.json", "r") as f:
        r1_data = json.load(f)
    r1_by_id = {r["id"]: r for r in (r1_data["records"] if isinstance(r1_data, dict) else r1_data)}

    # Strict DESIGN Manhattan families (NO official SP/RW, NO Round-2 ft89m_detrec_*)
    design_families = {
        "sp_full", "sp_small_data", "nsp_gamma", "rw_manhattan", "mix_sp50_rw50", "sp_tiny_cap",
        "ctrl_relabeled", "ctrl_corrupt_edges",
        "ft89m_mix_sp_rw", "ft89m_nsp", "ft89m_rw",
    }
    tok_sp = load_vafa_tokenizer("datasets/nyc-taxi/shortest-paths/tokenizer.pt")
    world_sp = DFAWorld.from_manhattan_dir(
        "datasets/nyc-taxi/shortest-paths", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
    )

    ckpt_paths = sorted(
        glob.glob("results/manhattan_ckpts/*/step_*.pt") + glob.glob("results/manhattan_ft_ckpts/*/step_*.pt")
    )
    recs = []
    for path in ckpt_paths:
        fam = os.path.basename(os.path.dirname(path))
        if fam not in design_families:
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        step = int(stem.replace("step_", ""))
        mid = f"{fam}_s{step}"
        if mid not in r1_by_id:
            continue

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = GPT2Config(**ckpt["config"])
        lm = GPT2LMHeadModel(cfg)
        lm.load_state_dict(ckpt["state_dict"])
        del ckpt
        lm = lm.to(device).eval()
        bb = GPT2BlackBoxModel(lm, tok_sp, device=device, batch_size=256)

        sb = simple_baselines.evaluate_simple_baselines(world_sp, bb, seed=0)
        lad = evaluate_ablation_ladder(world_sp, bb, seed=0)
        v1 = r1_by_id[mid]["ours"]
        ds = r1_by_id[mid]["downstream"]
        probe = r1_by_id[mid]["linear_probe_acc"]

        recs.append({
            "id": mid,
            "family": fam,
            "group": r1_by_id[mid]["group"],
            "simple": sb,
            "v1": v1,
            "ladder": lad,
            "linear_probe_acc": probe,
            "downstream": ds,
        })
        print(
            f"  {mid:24s} | SB={sb['score']:.3f} v22={lad['GatedProd_v22_legacy']:.3f} | "
            f"GCh4={lad['GatedCore_h4_blend']:.3f} GCh6={lad['GatedCore_h6_blend']:.3f} "
            f"GHh4={lad['GatedHalf_h4_blend']:.3f} GHh6={lad['GatedHalf_h6_blend']:.3f} | "
            f"S=({lad['s_on_blend']:.2f},{lad['s_off_blend']:.2f}) T={lad['t_comb']:.2f} "
            f"C={lad['c_comb']:.2f} G={lad['g_comb']:.2f}(leg={lad['g_comb_legacy']:.2f}) "
            f"| Q={int(lad['queries_L5'])} | DS={ds['downstream_composite']:.3f}",
            flush=True,
        )
        del bb, lm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cand_names = [
        ("SB_on_val", lambda r: r["simple"]["on_route_validity"]),
        ("SB_off_val", lambda r: r["simple"]["off_route_validity"]),
        ("SB_comb_val", lambda r: r["simple"]["combined_validity"]),
        ("SB_val_arr", lambda r: r["simple"]["off_route_validity_with_arrival"]),
        ("LinearProbe", lambda r: r["linear_probe_acc"] or 0.0),
        ("V1_frozen", lambda r: r["v1"]["score"]),
        ("L3_core_gmean_blend", lambda r: r["ladder"]["L3_core_gmean_blend"]),
        ("L4_core_h4_blend", lambda r: r["ladder"]["L4_core_h4_blend"]),
        ("L4_core_h6_blend", lambda r: r["ladder"]["L4_core_h6_blend"]),
        ("GatedProd_v22_legacy", lambda r: r["ladder"]["GatedProd_v22_legacy"]),
        ("GatedProd_blend", lambda r: r["ladder"]["GatedProd_blend"]),
        ("GatedCore_blend", lambda r: r["ladder"]["GatedCore_blend"]),
        ("GatedCore_h4_blend", lambda r: r["ladder"]["GatedCore_h4_blend"]),
        ("GatedCore_h6_blend", lambda r: r["ladder"]["GatedCore_h6_blend"]),
        ("GatedHalf_h4_blend", lambda r: r["ladder"]["GatedHalf_h4_blend"]),
        ("GatedHalf_h6_blend", lambda r: r["ladder"]["GatedHalf_h6_blend"]),
        ("GatedProd_h4_blend", lambda r: r["ladder"]["GatedProd_h4_blend"]),
        ("GatedProd_h6_blend", lambda r: r["ladder"]["GatedProd_h6_blend"]),
        ("GatedCore_h4_geom", lambda r: r["ladder"]["GatedCore_h4_geom"]),
        ("GatedCore_h6_geom", lambda r: r["ladder"]["GatedCore_h6_geom"]),
        ("GatedHalf_h4_geom", lambda r: r["ladder"]["GatedHalf_h4_geom"]),
        ("GatedHalf_h6_geom", lambda r: r["ladder"]["GatedHalf_h6_geom"]),
        ("GatedProd_h4_geom", lambda r: r["ladder"]["GatedProd_h4_geom"]),
        ("GatedProd_h6_geom", lambda r: r["ladder"]["GatedProd_h6_geom"]),
    ]

    coh_recs = [r for r in recs if not r["family"].startswith("ctrl_")]
    active_coh_recs = [r for r in coh_recs if r["downstream"]["downstream_composite"] > 0.01]
    mean_q = float(np.mean([r["ladder"]["queries_L5"] for r in recs])) if recs else 0.0
    summary = {"mean_queries_L5": mean_q, "n_all": len(recs), "n_coh": len(coh_recs), "n_active_coh": len(active_coh_recs)}
    print(f"\n--- Design Manhattan Neural Summary (all n={len(recs)}, coh n={len(coh_recs)}, active_coh n={len(active_coh_recs)}, mean_Q={mean_q:.1f}) ---", flush=True)
    for cname, fn in cand_names:
        rho, per = _mean_spearman([fn(r) for r in recs], [r["downstream"] for r in recs])
        rho_c, per_c = _mean_spearman([fn(r) for r in coh_recs], [r["downstream"] for r in coh_recs])
        rho_a, per_a = _mean_spearman([fn(r) for r in active_coh_recs], [r["downstream"] for r in active_coh_recs])
        summary[cname] = {
            "mean_spearman": rho,
            "per_downstream": per,
            "mean_spearman_coh": rho_c,
            "per_downstream_coh": per_c,
            "mean_spearman_active_coh": rho_a,
            "per_downstream_active_coh": per_a,
        }
        print(
            f"  {cname:22s}: all_rho={rho:+.3f} | coh_rho={rho_c:+.3f} | act_rho={rho_a:+.3f} "
            f"(VR={per_a['valid_route_rate']:+.3f}, Opt={per_a['shortest_path_optimality']:+.3f}, "
            f"RD={per_a['random_detour_robustness']:+.3f}, AD={per_a['adversarial_detour_robustness']:+.3f})",
            flush=True,
        )
    return {"records": recs, "summary": summary}


def run_theory_numerical_checks() -> Dict[str, Any]:
    """Exact numerical verification of Theorems 1-4 on synthetic DFAs for THEORY.md."""
    print("\n=== PART 2: Numerical Verification of Theorems 1-4 ===", flush=True)
    world = DFAWorld.make_synthetic_grid_world(rows=6, cols=6, seed=42)
    out: Dict[str, Any] = {}

    # --- Theorem 1: Identifiability from Goal-Directed Policy vs Thresholded Language Recovery ---
    sp_oracle = ShortestPathOracleModel(world)
    true_dfa = TrueDFAOracleModel(world)
    unif_model = UniformRandomModel(world.action_tokens)

    # 1a. Union over all destinations d recovers 100% of simple directed edges
    total_edges = len(world.transitions)
    recovered_edges_all_d = 0
    recovered_edges_1hop_d = 0
    for (u, tok), v in world.transitions.items():
        # Check d = v (1-hop destination)
        p_1hop = sp_oracle.next_token_probs([str(u), str(v)])
        if p_1hop.get(tok, 0.0) > 0.0:
            recovered_edges_1hop_d += 1
            recovered_edges_all_d += 1
        else:
            # Check all d
            found = any(sp_oracle.next_token_probs([str(u), str(d)]).get(tok, 0.0) > 0.0 for d in world.nodes)
            if found:
                recovered_edges_all_d += 1

    # 1b. Single fixed destination d recovers only a small fraction of edges
    rng = random.Random(0)
    fixed_d_fracs = []
    for d in rng.sample(list(world.nodes), 10):
        rec_d = sum(
            1 for (u, tok), _v in world.transitions.items()
            if u != d and sp_oracle.next_token_probs([str(u), str(d)]).get(tok, 0.0) > 0.0
        )
        fixed_d_fracs.append(rec_d / total_edges)

    # 1c. Vafa thresholded metrics on True DFA vs SP Oracle vs Untrained Uniform
    vafa_true = vafa_metrics.evaluate_world_model(world, true_dfa, epsilon=0.01, num_samples=20, max_suffix_len=15, seed=0)
    vafa_sp = vafa_metrics.evaluate_world_model(world, sp_oracle, epsilon=0.01, num_samples=20, max_suffix_len=15, seed=0)
    vafa_unif = vafa_metrics.evaluate_world_model(world, unif_model, epsilon=0.01, num_samples=20, max_suffix_len=15, seed=0)

    out["theorem1_identifiability"] = {
        "total_edges": total_edges,
        "recovered_edges_1hop_dest": recovered_edges_1hop_d,
        "recovered_frac_1hop_dest": recovered_edges_1hop_d / total_edges,
        "recovered_frac_all_dest": recovered_edges_all_d / total_edges,
        "mean_recovered_frac_single_fixed_dest": float(np.mean(fixed_d_fracs)),
        "vafa_true_dfa": vafa_true,
        "vafa_sp_oracle": vafa_sp,
        "vafa_untrained_uniform": vafa_unif,
    }
    print("  [Theorem 1] 1-hop edge recovery:", recovered_edges_1hop_d, "/", total_edges,
          f"| single-dest mean={np.mean(fixed_d_fracs):.3f}",
          f"| Vafa comp(unif)={vafa_unif['compression_precision']:.3f}, dist_rec(SP)={vafa_sp['distinction_recall']:.3f}", flush=True)

    # --- Theorem 2: Quantitative Soundness-to-Rollout Failure Bounds ---
    # Check exact empirical trajectory failure rate P_fail(T) vs lower bound max_t mu_t and upper bound sum_t mu_t
    bound_rows = []
    for noise_eps in [0.0, 0.02, 0.05, 0.10, 0.20, 0.40]:
        m = ShortestPathOracleModel(world, valid_mix=0.20, noise_eps=noise_eps)
        T = 6
        n_mc = 1000
        rrng = random.Random(42 + int(noise_eps * 1000))
        pairs = list(world.valid_pairs)
        step_mu_acc = np.zeros(T)
        step_mu_cnt = np.zeros(T)
        emp_fail = 0
        # Geometric horizon T_geom ~ Geom(1 - gamma) with gamma = 0.5
        gamma = 0.5
        emp_geom_fail = 0
        for _ in range(n_mc):
            u, d = rrng.choice(pairs)
            pref = [str(u), str(d)]
            cur = u
            failed = False
            g_horizon = 1
            while rrng.random() < gamma:
                g_horizon += 1
            failed_geom = False
            for t in range(max(T, g_horizon)):
                dist = m.next_token_probs(pref)
                vt = world.valid_next_tokens(cur, d)
                mu_i = 1.0 - sum(dist.get(a, 0.0) for a in vt)
                if t < T and not failed:
                    step_mu_acc[t] += mu_i
                    step_mu_cnt[t] += 1
                # Sample next token from m
                r = rrng.random()
                acc = 0.0
                chosen = world.action_tokens[-1]
                for a in world.action_tokens:
                    acc += dist.get(a, 0.0)
                    if r <= acc:
                        chosen = a
                        break
                nxt, ok, done = world.step(cur, d, chosen)
                if not ok:
                    if t < T:
                        failed = True
                    if t < g_horizon:
                        failed_geom = True
                    break
                if done:
                    break
                pref.append(chosen)
                cur = nxt
            if failed:
                emp_fail += 1
            if failed_geom:
                emp_geom_fail += 1
        mu_vec = [float(step_mu_acc[t] / max(1.0, step_mu_cnt[t])) for t in range(T)]
        wt = [gamma ** t for t in range(T)]
        mu_bar_gamma = float(sum(w * mv for w, mv in zip(wt, mu_vec)) / sum(wt))
        p_fail_T = emp_fail / n_mc
        p_fail_geom = emp_geom_fail / n_mc
        lb = max(mu_vec)
        ub_union = min(1.0, sum(mu_vec))
        ub_geom = min(1.0, mu_bar_gamma / (1.0 - gamma))
        bound_rows.append({
            "noise_eps": noise_eps,
            "empirical_P_fail_T6": p_fail_T,
            "lower_bound_max_mu": lb,
            "upper_bound_sum_mu": ub_union,
            "holds_T6": bool(lb - 0.03 <= p_fail_T <= ub_union + 0.03),
            "empirical_P_fail_geom05": p_fail_geom,
            "upper_bound_geom_markov": ub_geom,
            "holds_geom": bool(p_fail_geom <= ub_geom + 0.03),
        })
    out["theorem2_quantitative_bounds"] = bound_rows
    print(f"  [Theorem 2] All T=6 bounds hold: {all(r['holds_T6'] for r in bound_rows)} | All geom bounds hold: {all(r['holds_geom'] for r in bound_rows)}", flush=True)

    # --- Theorem 3 note: 4-way orthogonality check on held-out failure constructions is
    # deferred until AFTER `src/world_model_metric.py` is frozen (strict zero-peeking guarantee). ---

    # --- Theorem 4: Exact Bisimulation Fixed-Point Contraction vs Graded MN Error ---
    # Build a 4x4=16 node synthetic DFA and compute exact bisimulation fixed point on state-pair space
    small_world = DFAWorld.make_synthetic_grid_world(rows=4, cols=4, seed=7)
    gamma_b = 0.50
    action_tokens = small_world.action_tokens
    # State space: all (q, d) pairs (16*16 = 256 states) for a Markovian policy + history-augmented states
    # Compare exact fixed point d_bisim^* (value iteration to 1e-12) against H-step truncated iterate F^H(0)
    # on both TrueDFAOracle and ShortestPathOracle(valid_mix=0.2, noise_eps=0.0)
    states = [(q, d) for q in small_world.nodes for d in small_world.nodes]
    s2i = {s: idx for idx, s in enumerate(states)}
    n_s = len(states)
    m_bisim = ShortestPathOracleModel(small_world, valid_mix=0.30, noise_eps=0.0)
    dists_s = [m_bisim.next_token_probs([str(q), str(d)]) for q, d in states]
    tv_mat = np.zeros((n_s, n_s), dtype=np.float64)
    for i in range(n_s):
        pi = dists_s[i]
        for j in range(i + 1, n_s):
            pj = dists_s[j]
            v = 0.5 * sum(abs(pi[t] - pj[t]) for t in action_tokens)
            tv_mat[i, j] = v
            tv_mat[j, i] = v

    # Deterministic coupled transition operator on shared valid actions
    # For each pair (i, j): (F d)(i, j) = (1 - gamma) * TV(i, j) + gamma * E_{a in shared}[d(i', j')]
    shared_next: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for i, (q1, d1) in enumerate(states):
        v1 = [t for t in small_world.valid_turns.get(q1, ()) if t != small_world.end_token]
        for j, (q2, d2) in enumerate(states):
            if j <= i:
                continue
            v2 = set(small_world.valid_turns.get(q2, ()))
            sh = [t for t in v1 if t in v2]
            nxt_pairs = []
            for tok in sh:
                nq1 = small_world.transitions[(q1, tok)]
                nq2 = small_world.transitions[(q2, tok)]
                nxt_pairs.append((s2i[(nq1, d1)], s2i[(nq2, d2)]))
            if nxt_pairs:
                shared_next[(i, j)] = nxt_pairs

    def apply_F(d_cur: np.ndarray) -> np.ndarray:
        d_new = (1.0 - gamma_b) * tv_mat.copy()
        for (i, j), nlist in shared_next.items():
            avg_next = sum(d_cur[a, b] for a, b in nlist) / len(nlist)
            val = (1.0 - gamma_b) * tv_mat[i, j] + gamma_b * avg_next
            d_new[i, j] = val
            d_new[j, i] = val
        return d_new

    # Compute exact fixed point (40 iterations: 0.5^40 < 1e-12)
    d_iter = np.zeros((n_s, n_s), dtype=np.float64)
    iterates = {}
    for h in range(1, 41):
        d_iter = apply_F(d_iter)
        if h <= 12:
            iterates[h] = d_iter.copy()
    d_star_fp = d_iter

    contraction_rows = []
    for h in range(1, 13):
        err_inf = float(np.max(np.abs(iterates[h] - d_star_fp)))
        err_mean = float(np.mean(np.abs(iterates[h] - d_star_fp)))
        bound = float(gamma_b ** h)
        contraction_rows.append({
            "H": h,
            "max_abs_err": err_inf,
            "mean_abs_err": err_mean,
            "theoretical_bound_gamma_H": bound,
            "bound_holds": bool(err_inf <= bound + 1e-12),
        })

    # Verify zero-distance equivalence on TrueDFA (d_bisim(z1, z2) == 0 iff identical language!)
    m_true_s = TrueDFAOracleModel(small_world)
    dists_true = [m_true_s.next_token_probs([str(q), str(d)]) for q, d in states]
    tv_true = np.zeros((n_s, n_s), dtype=np.float64)
    for i in range(n_s):
        for j in range(i + 1, n_s):
            v = 0.5 * sum(abs(dists_true[i][t] - dists_true[j][t]) for t in action_tokens)
            tv_true[i, j] = v
            tv_true[j, i] = v
    d_t = np.zeros((n_s, n_s), dtype=np.float64)
    for _ in range(30):
        d_new = (1.0 - gamma_b) * tv_true.copy()
        for (i, j), nlist in shared_next.items():
            avg_next = sum(d_t[a, b] for a, b in nlist) / len(nlist)
            d_new[i, j] = (1.0 - gamma_b) * tv_true[i, j] + gamma_b * avg_next
            d_new[j, i] = d_new[i, j]
        d_t = d_new
    diag_max = float(np.max(np.diag(d_t)))
    off_diag_min = float(np.min(d_t + np.eye(n_s)))
    # Check how many distinct pairs have exact d_bisim > 0
    num_distinct_pairs = n_s * (n_s - 1) // 2
    num_separated = int(np.sum(np.triu(d_t, k=1) > 1e-9))

    out["theorem4_bisimulation"] = {
        "n_states": n_s,
        "gamma": gamma_b,
        "contraction_schedule": contraction_rows,
        "all_bounds_hold": all(r["bound_holds"] for r in contraction_rows),
        "true_dfa_diag_max": diag_max,
        "true_dfa_distinct_pairs_total": num_distinct_pairs,
        "true_dfa_distinct_pairs_separated": num_separated,
    }
    print(
        f"  [Theorem 4] Bisimulation contraction bounds hold (H=1..12): {all(r['bound_holds'] for r in contraction_rows)} "
        f"| H=5 max_err={contraction_rows[4]['max_abs_err']:.5f} <= {contraction_rows[4]['theoretical_bound_gamma_H']:.5f}",
        flush=True,
    )

    # --- Proposition 4.3 (General Order-k Hill Gate) & Pillar 4a Excess-Over-Max Lemma ---
    hill_table = {}
    for k_ord in (2, 4, 6):
        rows_k = []
        for u in (0.10, 0.17, 0.25, 0.32, 0.35, 0.50, 0.65, 0.70, 0.75, 0.85, 0.90, 0.95):
            uk = u ** k_ord
            omuk = (1.0 - u) ** k_ord
            hk = uk / (uk + omuk)
            eps_hk = (k_ord * ((1.0 - u) ** (k_ord - 1))) / (uk + omuk) if u < 1.0 else 0.0
            rows_k.append({"u": u, "h_k": hk, "log_elasticity": eps_hk})
        hill_table[f"k={k_ord}"] = rows_k

    # Degree-invariance of Pillar 4a excess-over-max vs legacy geometric mean at per-edge error p=0.15
    p_err = 0.15
    deg_rows = []
    for k_deg in range(2, 8):
        # Exact expectation for i.i.d. r_j ~ Bernoulli(1 - p_err):
        # E[g_excess] = 1 - (k*p - p^k) / (k - 1), E[g_gmean] = (1 - p)^k
        e_excess = 1.0 - (k_deg * p_err - (p_err ** k_deg)) / (k_deg - 1)
        e_gmean = (1.0 - p_err) ** k_deg
        single_miss_excess = (k_deg - 2) / (k_deg - 1)
        deg_rows.append({
            "degree_k": k_deg,
            "E_excess_p15": e_excess,
            "E_gmean_p15": e_gmean,
            "single_edge_miss_excess": single_miss_excess,
            "single_edge_miss_gmean": 0.0,
            "single_action_conflation_excess": 0.0,
        })
    out["prop43_hill_and_excess_lemma"] = {"hill_gates": hill_table, "degree_scaling_p15": deg_rows}
    print(
        f"  [Prop 4.3] h_6(0.65)={hill_table['k=6'][6]['h_k']:.4f}, h_6(0.32)={hill_table['k=6'][3]['h_k']:.4f} "
        f"| deg=6 E[excess]={deg_rows[4]['E_excess_p15']:.3f} vs E[gmean]={deg_rows[4]['E_gmean_p15']:.3f}",
        flush=True,
    )
    return out


def main() -> None:
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Design-Set Ablation & Theory Numerical Checks on {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    syn = run_design_synthetic_ablation()
    man = run_design_manhattan_ablation(device)
    theory = run_theory_numerical_checks()

    with open("results/design_ablation_results.json", "w") as f:
        json.dump({"synthetic_design": syn, "manhattan_design": man}, f, indent=2)
    with open("results/theory_numerical_checks.json", "w") as f:
        json.dump(theory, f, indent=2)
    print("\nSaved results/design_ablation_results.json and results/theory_numerical_checks.json!", flush=True)


if __name__ == "__main__":
    main()
