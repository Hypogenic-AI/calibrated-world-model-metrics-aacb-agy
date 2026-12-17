"""
Held-Out Synthetic DFA Benchmark, 8-Test Named Disagreement Suite,
Hyperparameter Instability Sweeps, Protocol Verification, and
Post-Freeze Theorem 3 Orthogonality Matrix.

Runs strictly on CPU (conforming to `scoring/interface.md`) in a Slurm job
after `src/world_model_metric.py` is frozen.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath("."))
from baselines import calibrated_wm_v1, simple_baselines, vafa_metrics
from src.ablation_ladder import evaluate_ablation_ladder
from src.dfa_worlds import (
    CorruptedMapModel,
    DFAWorld,
    DetourFragileShortcutModel,
    ShortestPathOracleModel,
    StateConflationModel,
    StochasticErrorOracleModel,
    TrueDFAOracleModel,
    UniformRandomModel,
)
from src.downstream_eval import evaluate_routes_and_detours
from src.failure_modes import (
    DeepDetourCliffModel,
    ExposureBiasRolloutCollapseModel,
    HistoryOscillatorValidModel,
    LexFirstSafeArrivalModel,
    PolicyParitySplitModel,
    PrematureEndOffrouteModel,
    make_asymmetric_grid_world,
    make_random_digraph_world,
)


def load_frozen_metric(path: str = "src/world_model_metric.py"):
    spec = importlib.util.spec_from_file_location("world_model_metric_frozen", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_protocol_strict(wm_mod: Any) -> Dict[str, Any]:
    """Verify strict `scoring/interface.md` compliance across diverse edge-case worlds."""
    print("=== 1. Strict Protocol & Determinism Verification (CPU) ===", flush=True)
    worlds = {
        "grid_8x8": DFAWorld.make_synthetic_grid_world(rows=8, cols=8, seed=42),
        "grid_10x10_asym": make_asymmetric_grid_world(seed=101),
        "random_digraph_80": make_random_digraph_world(seed=202),
        "cycle_4_empty_eval": DFAWorld(
            action_tokens=("E", "W", "end"),
            end_token="end",
            nodes=(0, 1, 2, 3),
            valid_turns={0: ("E",), 1: ("E", "W"), 2: ("E", "W"), 3: ("W",)},
            transitions={(0, "E"): 1, (1, "E"): 2, (1, "W"): 0, (2, "E"): 3, (2, "W"): 1, (3, "W"): 2},
            valid_pairs=((0, 2), (0, 3), (1, 3), (3, 0), (2, 0)),
            eval_sequences=(),
        ),
        "dead_end_sink": DFAWorld(
            action_tokens=("E", "S", "end"),
            end_token="end",
            nodes=(0, 1, 2),
            valid_turns={0: ("E", "S"), 1: ("E",), 2: ()},
            transitions={(0, "E"): 1, (0, "S"): 2, (1, "E"): 0},
            valid_pairs=((0, 1), (1, 0), (0, 2)),
            eval_sequences=(("0", "1", "E", "end"), ("1", "0", "E", "end")),
        ),
    }

    checks = {}
    for wname, w in worlds.items():
        oracle = TrueDFAOracleModel(w)
        t0 = time.time()
        r1 = wm_mod.evaluate_world_model(w, oracle, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        dt_ms = (time.time() - t0) * 1000.0
        r2 = wm_mod.evaluate_world_model(w, oracle, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        assert isinstance(r1, dict), f"Not a dict on {wname}"
        assert "score" in r1, f"Missing 'score' on {wname}"
        assert all(isinstance(v, float) and math.isfinite(v) for v in r1.values()), f"Non-finite value on {wname}: {r1}"
        assert 0.0 <= r1["score"] <= 1.0, f"Score out of [0,1] on {wname}: {r1['score']}"
        assert r1 == r2, f"Non-deterministic on {wname}"
        assert abs(r1["score"] - 1.0) < 1e-12, f"True DFA oracle != 1.0 on {wname}: {r1['score']}"
        sp_res = wm_mod.evaluate_world_model(w, ShortestPathOracleModel(w), epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        assert abs(sp_res["score"] - 1.0) < 1e-12, f"SP oracle != 1.0 on {wname}: {sp_res['score']}"
        checks[wname] = {"oracle_score": r1["score"], "sp_oracle_score": sp_res["score"], "deterministic": True, "elapsed_ms": dt_ms}
        print(f"  [{wname:20s}] oracle={r1['score']:.6f} | sp={sp_res['score']:.6f} | deterministic=True | {dt_ms:.1f} ms", flush=True)
    return checks


def run_heldout_synthetic_worlds(wm_mod: Any) -> Dict[str, Any]:
    """Evaluate held-out coherent models and held-out failure modes on TWO unseen DFA topologies."""
    print("\n=== 2. Held-Out Synthetic DFA Topologies (Asymmetric 10x10 Grid & 80-Node Random Digraph) ===", flush=True)
    worlds = {
        "grid_10x10_asym": make_asymmetric_grid_world(rows=10, cols=10, seed=101),
        "random_digraph_80": make_random_digraph_world(n_nodes=80, seed=202),
    }

    all_out: Dict[str, Any] = {}
    for wname, world in worlds.items():
        print(f"\n--- World: {wname} ({len(world.nodes)} nodes, {len(world.transitions)} edges) ---", flush=True)
        models: List[Tuple[str, str, Any]] = [
            # Held-out coherent ladder
            ("oracle_true_dfa", "heldout_oracle", TrueDFAOracleModel(world)),
            ("oracle_sp_clean", "heldout_coherent", ShortestPathOracleModel(world, valid_mix=0.0, noise_eps=0.0)),
            ("oracle_sp_mix20", "heldout_coherent", ShortestPathOracleModel(world, valid_mix=0.20, noise_eps=0.0)),
            ("err_ladder_05", "heldout_coherent", StochasticErrorOracleModel(world, err_rate=0.05, valid_mix=0.15, seed=301)),
            ("err_ladder_10", "heldout_coherent", StochasticErrorOracleModel(world, err_rate=0.10, valid_mix=0.15, seed=302)),
            ("err_ladder_20", "heldout_coherent", StochasticErrorOracleModel(world, err_rate=0.20, valid_mix=0.15, seed=303)),
            ("err_ladder_35", "heldout_coherent", StochasticErrorOracleModel(world, err_rate=0.35, valid_mix=0.15, seed=304)),
            ("err_ladder_50", "heldout_coherent", StochasticErrorOracleModel(world, err_rate=0.50, valid_mix=0.15, seed=305)),
            # Held-out failure types (UNSEEN during metric design)
            ("ho_history_oscillator_valid", "heldout_fail_validity_blind", HistoryOscillatorValidModel(world)),
            ("ho_policy_parity_split", "heldout_fail_validity_blind", PolicyParitySplitModel(world)),
            ("ho_lex_first_safe_arrival", "heldout_fail_validity_blind", LexFirstSafeArrivalModel(world)),
            ("ho_exposure_bias_rollout", "heldout_fail_validity_blind", ExposureBiasRolloutCollapseModel(world)),
            ("ho_deep_detour_cliff", "heldout_fail_other", DeepDetourCliffModel(world, seed=77)),
            ("ho_premature_end_offroute", "heldout_fail_other", PrematureEndOffrouteModel(world, premature_prob=0.45)),
            # Reference design failure modes (tagged clearly for comparison)
            ("ref_dest_blind_safe", "design_fail_ref", StateConflationModel(world, mode="dest_blind_safe", seed=6)),
            ("ref_shortcut_fragile_85", "design_fail_ref", DetourFragileShortcutModel(world, fragility=0.85, seed=2)),
            ("ref_corrupt_map_50", "design_fail_ref", CorruptedMapModel(world, corrupt_frac=0.50, seed=4)),
            ("ref_untrained_uniform", "design_fail_ref", UniformRandomModel(world.action_tokens)),
        ]

        recs = []
        for mid, grp, m in models:
            v2 = wm_mod.evaluate_world_model(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
            sb = simple_baselines.evaluate_simple_baselines(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
            lad = evaluate_ablation_ladder(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
            v1 = calibrated_wm_v1.evaluate_world_model(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
            vf = vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
            ds = evaluate_routes_and_detours(world, m, num_trials=150, max_steps=60, seed=0)
            recs.append({
                "id": mid,
                "group": grp,
                "ours_v2": v2,
                "simple_baselines": sb,
                "ablation_ladder": lad,
                "v1_frozen": v1,
                "vafa": vf,
                "downstream": ds,
            })
            print(
                f"  {mid:28s} | V2={v2['score']:.3f} SB={sb['score']:.3f} V1={v1['score']:.3f} Vafa={vf['score']:.3f} "
                f"| VR={ds['valid_route_rate']:.2f} RD={ds['random_detour_robustness']:.2f} AD={ds['adversarial_detour_robustness']:.2f}",
                flush=True,
            )

        # Compute held-out AUROC and validity-blind margin
        strong_coh = [r for r in recs if r["id"] in ("oracle_true_dfa", "oracle_sp_clean", "oracle_sp_mix20")]
        ho_fails = [r for r in recs if r["group"].startswith("heldout_fail")]
        vb_fails = [r for r in recs if r["group"] == "heldout_fail_validity_blind"]
        coh_goal = [r for r in recs if r["group"] == "heldout_coherent"]

        extractors = {
            "ours_v2": lambda r: r["ours_v2"]["score"],
            "SB_on_val": lambda r: r["simple_baselines"]["on_route_validity"],
            "SB_off_val": lambda r: r["simple_baselines"]["off_route_validity"],
            "SB_comb_val": lambda r: r["simple_baselines"]["combined_validity"],
            "SB_val_arr": lambda r: r["simple_baselines"]["off_route_validity_with_arrival"],
            "V1_frozen": lambda r: r["v1_frozen"]["score"],
            "Vafa_combined": lambda r: r["vafa"]["score"],
            "Vafa_comp": lambda r: r["vafa"]["compression_precision"],
        }
        summary = {}
        ds_keys = ["valid_route_rate", "shortest_path_optimality", "random_detour_robustness", "adversarial_detour_robustness"]
        for mname, fn in extractors.items():
            xs = [fn(r) for r in coh_goal]
            rhos = []
            for dk in ds_keys:
                ys = [r["downstream"][dk] for r in coh_goal]
                rv = float(spearmanr(xs, ys).statistic) if np.std(xs) > 1e-12 and np.std(ys) > 1e-12 else 0.0
                rhos.append(0.0 if np.isnan(rv) else rv)
            y_true = [1] * len(strong_coh) + [0] * len(ho_fails)
            y_sc = [fn(r) for r in strong_coh] + [fn(r) for r in ho_fails]
            auroc = float(roc_auc_score(y_true, y_sc))
            gap_all = float(min(fn(r) for r in strong_coh) - max(fn(r) for r in ho_fails))
            gap_vb = float(min(fn(r) for r in strong_coh) - max(fn(r) for r in vb_fails))
            summary[mname] = {
                "mean_spearman_coh": float(np.mean(rhos)),
                "heldout_auroc": auroc,
                "heldout_worst_gap": gap_all,
                "validity_blind_margin": gap_vb,
            }
        all_out[wname] = {"records": recs, "summary": summary}
    return all_out


def run_hyperparam_sweeps(wm_mod: Any) -> Dict[str, Any]:
    """Run hyperparameter sweeps across epsilon, num_samples, max_suffix_len on held-out synthetic world."""
    print("\n=== 3. Held-Out Hyperparameter Instability Sweeps ===", flush=True)
    world = make_asymmetric_grid_world(rows=10, cols=10, seed=101)
    sweep_models = [
        ("oracle_sp_mix20", ShortestPathOracleModel(world, valid_mix=0.20, noise_eps=0.0)),
        ("err_ladder_15", StochasticErrorOracleModel(world, err_rate=0.15, valid_mix=0.15, seed=310)),
        ("ho_history_oscillator", HistoryOscillatorValidModel(world)),
        ("ho_exposure_bias", ExposureBiasRolloutCollapseModel(world)),
        ("ho_lex_first", LexFirstSafeArrivalModel(world)),
    ]
    eps_grid = [1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
    m_grid = [5, 10, 20, 30, 50]
    h_grid = [3, 4, 5, 10, 20, 40]

    sweeps: Dict[str, Any] = {"epsilon": {}, "num_samples": {}, "max_suffix_len": {}}
    for mname, m in sweep_models:
        sweeps["epsilon"][mname] = {
            "ours_v2": [wm_mod.evaluate_world_model(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["score"] for e in eps_grid],
            "v1_frozen": [calibrated_wm_v1.evaluate_world_model(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["score"] for e in eps_grid],
            "sb_val_arr": [simple_baselines.evaluate_simple_baselines(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["score"] for e in eps_grid],
            "vafa": [vafa_metrics.evaluate_world_model(world, m, epsilon=e, num_samples=20, max_suffix_len=20, seed=0)["score"] for e in eps_grid],
        }
        sweeps["num_samples"][mname] = {
            "ours_v2": [wm_mod.evaluate_world_model(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["score"] for ns in m_grid],
            "v1_frozen": [calibrated_wm_v1.evaluate_world_model(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["score"] for ns in m_grid],
            "sb_val_arr": [simple_baselines.evaluate_simple_baselines(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["score"] for ns in m_grid],
            "vafa": [vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)["score"] for ns in m_grid],
        }
        sweeps["max_suffix_len"][mname] = {
            "ours_v2": [wm_mod.evaluate_world_model(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["score"] for h in h_grid],
            "v1_frozen": [calibrated_wm_v1.evaluate_world_model(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["score"] for h in h_grid],
            "sb_val_arr": [simple_baselines.evaluate_simple_baselines(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["score"] for h in h_grid],
            "vafa": [vafa_metrics.evaluate_world_model(world, m, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)["score"] for h in h_grid],
        }

    instability = {}
    for pname in ("epsilon", "num_samples", "max_suffix_len"):
        instability[pname] = {}
        for mk in ("ours_v2", "v1_frozen", "sb_val_arr", "vafa"):
            instability[pname][mk] = float(np.mean([np.std(sweeps[pname][mn][mk]) for mn, _ in sweep_models]))
        print(f"  Sweep {pname:15s}: " + " | ".join(f"{k}={v:.6f}" for k, v in instability[pname].items()), flush=True)
    return {"grids": {"epsilon": eps_grid, "num_samples": m_grid, "max_suffix_len": h_grid}, "sweeps": sweeps, "instability": instability}


def run_theorem3_postfreeze_orthogonality(wm_mod: Any) -> Dict[str, Any]:
    """Post-freeze numerical verification of Theorem 4.2 (Four-Way Minimality Matrix)."""
    print("\n=== 4. Post-Freeze Theorem 4.2 Four-Way Orthogonality Verification (6x6 Synthetic DFA) ===", flush=True)
    world = DFAWorld.make_synthetic_grid_world(rows=6, cols=6, seed=42)
    models = {
        "true_dfa_oracle": TrueDFAOracleModel(world),
        "oracle_sp_clean": ShortestPathOracleModel(world),
        "fail_soundness_horizon2 (ExposureBiasRollout)": ExposureBiasRolloutCollapseModel(world),
        "fail_arrival_only (DestBlindSafe)": StateConflationModel(world, mode="dest_blind_safe", seed=0),
        "fail_compression_only (PolicyParitySplit)": PolicyParitySplitModel(world),
        "fail_compression_detour (HistoryOscillator)": HistoryOscillatorValidModel(world),
        "fail_distinction_only (LexFirstSafeArrival)": LexFirstSafeArrivalModel(world),
    }
    out = {}
    for name, m in models.items():
        v2 = wm_mod.evaluate_world_model(world, m, seed=0)
        sb = simple_baselines.evaluate_simple_baselines(world, m, seed=0)
        lad = evaluate_ablation_ladder(world, m, seed=0)
        ds = evaluate_routes_and_detours(world, m, num_trials=120, max_steps=60, seed=0)
        out[name] = {
            "ours_v2": v2["score"],
            "SB_off_val_arr": sb["score"],
            "S_multistep": lad["s_comb"],
            "T_arrival": lad["t_comb"],
            "C_compression": lad["c_comb"],
            "D_distinction": lad["d_comb"],
            "valid_route_rate": ds["valid_route_rate"],
            "adv_detour": ds["adversarial_detour_robustness"],
        }
        print(
            f"  {name:44s} | V2={v2['score']:.3f} SB={sb['score']:.3f} | "
            f"S={lad['s_comb']:.3f} T={lad['t_comb']:.3f} C={lad['c_comb']:.3f} D={lad['d_comb']:.3f} | "
            f"VR={ds['valid_route_rate']:.2f} AD={ds['adversarial_detour_robustness']:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    os.makedirs("results", exist_ok=True)
    wm_mod = load_frozen_metric("src/world_model_metric.py")
    proto = verify_protocol_strict(wm_mod)
    ho_syn = run_heldout_synthetic_worlds(wm_mod)
    sweeps = run_hyperparam_sweeps(wm_mod)
    ortho = run_theorem3_postfreeze_orthogonality(wm_mod)

    with open("results/heldout_synthetic_and_sweeps.json", "w") as f:
        json.dump(
            {
                "protocol_verification": proto,
                "heldout_synthetic_worlds": ho_syn,
                "hyperparam_sweeps": sweeps,
                "theorem3_orthogonality_matrix": ortho,
            },
            f,
            indent=2,
        )
    print("\nSaved results/heldout_synthetic_and_sweeps.json successfully!", flush=True)


if __name__ == "__main__":
    main()
