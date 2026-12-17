"""
Exact aggregation ablation over pillar weights (w_S, w_C, w_D) and joint coherence
exponent alpha_on using already-computed per-pillar scores from Manhattan (41 models)
and Synthetic DFA (15 models).

Note: Per-pillar scores (s_on, s_off, c_on, c_off, d_on, d_off) are completely
invariant to (weights, alpha_on), so re-aggregating them is bit-for-bit identical
to calling `evaluate_world_model_with_config(..., weights=w, on_dist_alpha=a)`.
"""

from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def _wgm(vals: Tuple[float, float, float], w: Tuple[float, float, float]) -> float:
    tot = sum(w)
    ls = 0.0
    for v, wi in zip(vals, w):
        if wi <= 0.0:
            continue
        vc = max(0.0, min(1.0, float(v)))
        if vc <= 0.0:
            return 0.0
        ls += (wi / tot) * math.log(vc)
    return float(max(0.0, min(1.0, math.exp(ls))))


def _reagg_score(ours: Dict[str, float], weights: Tuple[float, float, float], alpha_on: float) -> Tuple[float, float, float]:
    on_s = _wgm((ours["on_dist_soundness"], ours["on_dist_compression"], ours["on_dist_distinction"]), weights)
    off_s = _wgm((ours["off_dist_soundness"], ours["off_dist_compression"], ours["off_dist_distinction"]), weights)
    if on_s <= 0.0 or off_s <= 0.0:
        return 0.0, on_s, off_s
    return float(max(0.0, min(1.0, (on_s ** alpha_on) * off_s))), on_s, off_s


def _safe_rho(x: List[float], y: List[float]) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    v = float(spearmanr(x, y).statistic)
    return 0.0 if np.isnan(v) else v


def main() -> None:
    # Load Manhattan shards
    man_recs: List[Dict[str, Any]] = []
    for sp in sorted(glob.glob("results/manhattan_eval_shard_*.json")):
        man_recs.extend(json.load(open(sp))["records"])
    by_id = {r["id"]: r for r in man_recs}
    man_recs = [by_id[k] for k in sorted(by_id.keys())]

    neural_recs = [r for r in man_recs if r["linear_probe_acc"] is not None]
    goal_recs = [r for r in man_recs if r["id"] != "oracle_true_dfa"]
    coh_recs = [
        r for r in man_recs
        if r["group"] == "oracle_coherent" or (r["group"] == "coherent_trained" and (r["step"] == -1 or r["step"] >= 3000))
    ]
    inc_recs = [r for r in man_recs if r["group"].startswith("incoherent")]

    synth_data = json.load(open("results/synthetic_dfa_results.json"))
    synth_all = synth_data["records"]
    synth_goal = [r for r in synth_all if r["model"] != "oracle_true_dfa"]
    synth_coh = [r for r in synth_all if r["group"] == "coherent"]
    synth_inc = [r for r in synth_all if r["group"].startswith("incoherent")]

    ds_keys = ["valid_route_rate", "shortest_path_optimality", "random_detour_robustness", "adversarial_detour_robustness"]

    weight_grid = [
        (0.40, 0.20, 0.40),
        (0.40, 0.25, 0.35),
        (0.45, 0.30, 0.25),
    ]
    alpha_grid = [0.85, 0.90, 1.00]

    print("=== AGGREGATION ABLATION: MANHATTAN (n=34 neural / n=40 goal) & SYNTHETIC (n=14 goal / n=15 all) ===")
    print(
        f"{'weights':18s} {'alpha':>5s} | "
        f"{'ManN_rho':>8s} {'VR':>6s} {'Opt':>6s} {'RDet':>6s} {'ADet':>6s} | "
        f"{'ManG_rho':>8s} {'ManGap':>7s} {'AUROC':>6s} | "
        f"{'SynG_rho':>8s} {'SynGap':>7s} {'SynShort':>8s}"
    )
    print("-" * 122)

    ablation_rows = []
    for w in weight_grid:
        for a in alpha_grid:
            # Manhattan neural
            xn = [_reagg_score(r["ours"], w, a)[0] for r in neural_recs]
            rhos_n = [_safe_rho(xn, [r["downstream"][dk] for r in neural_recs]) for dk in ds_keys]
            mean_rho_n = float(np.mean(rhos_n))

            # Manhattan goal
            xg = [_reagg_score(r["ours"], w, a)[0] for r in goal_recs]
            rhos_g = [_safe_rho(xg, [r["downstream"][dk] for r in goal_recs]) for dk in ds_keys]
            mean_rho_g = float(np.mean(rhos_g))

            # Manhattan discrimination
            c_sc = [_reagg_score(r["ours"], w, a)[0] for r in coh_recs]
            i_sc = [_reagg_score(r["ours"], w, a)[0] for r in inc_recs]
            man_gap = float(min(c_sc) - max(i_sc))
            man_auroc = float(roc_auc_score([1] * len(c_sc) + [0] * len(i_sc), c_sc + i_sc))

            # Synthetic goal & discrimination
            xs_g = [_reagg_score(r["ours"], w, a)[0] for r in synth_goal]
            rhos_sg = [_safe_rho(xs_g, [r["downstream"][dk] for r in synth_goal]) for dk in ds_keys]
            mean_rho_sg = float(np.mean(rhos_sg))

            sc_s = [_reagg_score(r["ours"], w, a)[0] for r in synth_coh]
            si_s = [_reagg_score(r["ours"], w, a)[0] for r in synth_inc]
            syn_gap = float(min(sc_s) - max(si_s))
            syn_short = float(min(sc_s) - max(_reagg_score(r["ours"], w, a)[0] for r in synth_inc if r["group"] == "incoherent_shortcut"))

            print(
                f"{str(w):18s} {a:5.2f} | "
                f"{mean_rho_n:+8.4f} {rhos_n[0]:+6.3f} {rhos_n[1]:+6.3f} {rhos_n[2]:+6.3f} {rhos_n[3]:+6.3f} | "
                f"{mean_rho_g:+8.4f} {man_gap:+7.4f} {man_auroc:6.3f} | "
                f"{mean_rho_sg:+8.4f} {syn_gap:+7.4f} {syn_short:+8.4f}"
            )
            ablation_rows.append(
                {
                    "weights": list(w),
                    "alpha_on": a,
                    "manhattan_neural_mean_rho": mean_rho_n,
                    "manhattan_neural_per_task": dict(zip(ds_keys, rhos_n)),
                    "manhattan_goal_mean_rho": mean_rho_g,
                    "manhattan_worst_gap": man_gap,
                    "manhattan_auroc": man_auroc,
                    "synthetic_goal_mean_rho": mean_rho_sg,
                    "synthetic_goal_per_task": dict(zip(ds_keys, rhos_sg)),
                    "synthetic_worst_gap": syn_gap,
                    "synthetic_shortcut_gap": syn_short,
                }
            )

    # Also print subgroup gaps on synthetic for default (0.40, 0.20, 0.40), alpha=0.90 and 1.00
    print("\n=== SYNTHETIC SUBGROUP GAPS (min_coherent - max_subgroup) ===")
    for w in [(0.40, 0.20, 0.40), (0.40, 0.25, 0.35)]:
        for a in [0.85, 0.90, 1.00]:
            min_c = min(_reagg_score(r["ours"], w, a)[0] for r in synth_coh)
            sub = {}
            for grp in sorted(set(r["group"] for r in synth_inc)):
                mx = max(_reagg_score(r["ours"], w, a)[0] for r in synth_inc if r["group"] == grp)
                sub[grp] = round(min_c - mx, 4)
            print(f"w={w}, alpha={a:.2f}: min_coh={min_c:.4f}, gaps={sub}")

    with open("results/aggregation_ablation.json", "w") as f:
        json.dump(ablation_rows, f, indent=2)
    print("\nSaved results/aggregation_ablation.json")


if __name__ == "__main__":
    main()
