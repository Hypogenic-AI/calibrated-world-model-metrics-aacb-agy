"""
Statistical Analysis & Publication-Quality Scientific Figures.

Merges all Manhattan evaluation shards (`results/manhattan_eval_shard_*.json`),
computes calibration statistics (Spearman rho, Kendall tau, 2000-resample
bootstrap 95% CIs, paired bootstrap significance tests vs Vafa et al.),
discriminative validity (coherent vs incoherent failure-mode separation & AUROC),
accuracy-vs-metric gap decomposition (metric artifact vs real detour incoherence),
and hyperparameter instability statistics.

Saves structured JSON figure specs under `figures/data/*.json` and renders
Okabe-Ito colorblind-safe, grayscale-safe, full-box-frame publication figures
as both vector PDF (TrueType fonttype 42) and 300-DPI PNG under `figures/`,
strictly following `.agents/skills/scientific-figures/SKILL.md`.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score


# Fixed Okabe-Ito colorblind-safe palette & typography rules
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "gray": "#4D4D4D",
}


def setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 15,
            "axes.labelsize": 17,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.2,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def apply_box_and_grid(ax: plt.Axes, grid_axis: str = "both") -> None:
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#222222")
        ax.spines[spine].set_linewidth(1.2)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999")


def save_dual(fig: plt.Figure, stem: str) -> None:
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = float(spearmanr(x, y).statistic)
    return 0.0 if np.isnan(val) else val


def safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    val = float(kendalltau(x, y).statistic)
    return 0.0 if np.isnan(val) else val


def bootstrap_calibration(
    records: List[Dict[str, Any]],
    metric_extractors: Dict[str, Callable[[Dict[str, Any]], float]],
    downstream_keys: List[str],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute Spearman rho & Kendall tau with 95% bootstrap CIs and paired p-values vs Vafa."""
    rng = np.random.RandomState(seed)
    n = len(records)
    boot_indices = rng.randint(0, n, size=(n_boot, n))

    # Pre-extract arrays
    m_vals = {name: np.array([fn(r) for r in records], dtype=float) for name, fn in metric_extractors.items()}
    d_vals = {dk: np.array([r["downstream"][dk] for r in records], dtype=float) for dk in downstream_keys}

    summary: Dict[str, Any] = {}
    boot_mean_rho: Dict[str, np.ndarray] = {}

    for mname, x in m_vals.items():
        per_ds = {}
        boot_rhos_all = np.zeros((n_boot, len(downstream_keys)), dtype=float)
        boot_taus_all = np.zeros((n_boot, len(downstream_keys)), dtype=float)

        for j, dk in enumerate(downstream_keys):
            y = d_vals[dk]
            rho = safe_spearman(x, y)
            tau = safe_kendall(x, y)
            for b in range(n_boot):
                idx = boot_indices[b]
                boot_rhos_all[b, j] = safe_spearman(x[idx], y[idx])
                boot_taus_all[b, j] = safe_kendall(x[idx], y[idx])
            per_ds[dk] = {
                "spearman": rho,
                "spearman_ci95": [float(np.percentile(boot_rhos_all[:, j], 2.5)), float(np.percentile(boot_rhos_all[:, j], 97.5))],
                "kendall": tau,
                "kendall_ci95": [float(np.percentile(boot_taus_all[:, j], 2.5)), float(np.percentile(boot_taus_all[:, j], 97.5))],
            }

        mean_rho = float(np.mean([per_ds[dk]["spearman"] for dk in downstream_keys]))
        mean_tau = float(np.mean([per_ds[dk]["kendall"] for dk in downstream_keys]))
        b_mean_rho = boot_rhos_all.mean(axis=1)
        b_mean_tau = boot_taus_all.mean(axis=1)
        boot_mean_rho[mname] = b_mean_rho

        summary[mname] = {
            "per_downstream": per_ds,
            "mean_spearman": mean_rho,
            "mean_spearman_ci95": [float(np.percentile(b_mean_rho, 2.5)), float(np.percentile(b_mean_rho, 97.5))],
            "mean_kendall": mean_tau,
            "mean_kendall_ci95": [float(np.percentile(b_mean_tau, 2.5)), float(np.percentile(b_mean_tau, 97.5))],
        }

    # Paired bootstrap p-values comparing each metric against Vafa Combined and Vafa Compression
    for ref_name in ("Vafa Combined", "Vafa Compression"):
        if ref_name not in boot_mean_rho:
            continue
        ref_b = boot_mean_rho[ref_name]
        for mname in summary:
            diff_b = boot_mean_rho[mname] - ref_b
            # Two-sided paired bootstrap p-value
            p_le0 = float(np.mean(diff_b <= 0.0))
            p_ge0 = float(np.mean(diff_b >= 0.0))
            p_two = min(1.0, 2.0 * min(p_le0, p_ge0))
            key = f"vs_{ref_name.lower().replace(' ', '_')}"
            summary[mname][key] = {
                "delta_mean_spearman": float(summary[mname]["mean_spearman"] - summary[ref_name]["mean_spearman"]),
                "delta_ci95": [float(np.percentile(diff_b, 2.5)), float(np.percentile(diff_b, 97.5))],
                "p_value_two_sided": p_two,
            }

    return summary


def main() -> None:
    setup_mpl_style()
    os.makedirs("figures/data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # 1. Load & merge Manhattan evaluation shards
    shard_paths = sorted(glob.glob("results/manhattan_eval_shard_*.json"))
    all_records: List[Dict[str, Any]] = []
    for sp in shard_paths:
        with open(sp, "r") as f:
            data = json.load(f)
            all_records.extend(data["records"])

    # Deduplicate by id & sort deterministically
    by_id = {r["id"]: r for r in all_records}
    records = [by_id[k] for k in sorted(by_id.keys())]
    print(f"Loaded {len(records)} unique Manhattan evaluated models from {len(shard_paths)} shards.")

    with open("results/manhattan_all_models.json", "w") as f:
        json.dump({"num_models": len(records), "records": records}, f, indent=2)

    downstream_keys = [
        "valid_route_rate",
        "shortest_path_optimality",
        "random_detour_robustness",
        "adversarial_detour_robustness",
    ]
    metric_extractors: Dict[str, Callable[[Dict[str, Any]], float]] = {
        "CalibratedWM (Ours)": lambda r: r["ours"]["score"],
        "On-Dist WM": lambda r: r["ours"]["on_dist_score"],
        "Off-Dist WM": lambda r: r["ours"]["off_dist_score"],
        "Soundness (Dir 2)": lambda r: r["ours"]["soundness"],
        "SoftMN (Dir 1)": lambda r: r["ours"]["soft_mn_score"],
        "Soft Compression": lambda r: r["ours"]["compression"],
        "Calibrated Distinction": lambda r: r["ours"]["distinction"],
        "Vafa Combined": lambda r: r["vafa"]["score"],
        "Vafa Compression": lambda r: r["vafa"]["compression_precision"],
        "Vafa Dist Prec": lambda r: r["vafa"]["distinction_precision"],
        "Vafa Dist Rec": lambda r: r["vafa"]["distinction_recall"],
        "Next-Token Validity": lambda r: r["next_token_validity"],
    }

    # Subsets:
    # (A) All Manhattan models except pure uniform random-walker oracle_true_dfa (which is non-goal-directed on greedy routes)
    # (B) All Manhattan models including oracle_true_dfa
    # (C) Neural GPT-2 models ONLY (where linear_probe_acc is also defined!)
    neural_records = [r for r in records if r["linear_probe_acc"] is not None]
    goal_records = [r for r in records if r["id"] != "oracle_true_dfa"]

    cal_goal = bootstrap_calibration(goal_records, metric_extractors, downstream_keys, n_boot=2000, seed=42)
    cal_all = bootstrap_calibration(records, metric_extractors, downstream_keys, n_boot=2000, seed=42)

    neural_extractors = dict(metric_extractors)
    neural_extractors["Linear State Probe"] = lambda r: float(r["linear_probe_acc"])
    cal_neural = bootstrap_calibration(neural_records, neural_extractors, downstream_keys, n_boot=2000, seed=42)

    # Discriminative validity: Coherent world models vs Incoherent failure modes
    coherent_groups = {"oracle_coherent", "coherent_trained"}
    # Use final/converged checkpoints for coherent_trained (step >= 3000 or -1)
    coh_recs = [
        r for r in records
        if r["group"] == "oracle_coherent" or (r["group"] == "coherent_trained" and (r["step"] == -1 or r["step"] >= 3000))
    ]
    inc_recs = [r for r in records if r["group"].startswith("incoherent")]

    discrimination = {}
    for mname, fn in metric_extractors.items():
        c_scores = [fn(r) for r in coh_recs]
        i_scores = [fn(r) for r in inc_recs]
        y_true = [1] * len(c_scores) + [0] * len(i_scores)
        y_score = c_scores + i_scores
        auroc = float(roc_auc_score(y_true, y_score)) if len(set(y_true)) == 2 else 0.5
        worst_gap = float(min(c_scores) - max(i_scores)) if c_scores and i_scores else 0.0
        mean_gap = float(np.mean(c_scores) - np.mean(i_scores)) if c_scores and i_scores else 0.0
        discrimination[mname] = {
            "min_coherent": float(min(c_scores)),
            "mean_coherent": float(np.mean(c_scores)),
            "max_incoherent": float(max(i_scores)),
            "mean_incoherent": float(np.mean(i_scores)),
            "worst_case_gap": worst_gap,
            "mean_gap": mean_gap,
            "auroc": auroc,
        }

    # Impossible street rate correlation (checking User Goal #3)
    imp_free = np.array([r["downstream"]["impossible_street_rate_free"] for r in goal_records])
    imp_det = np.array([r["downstream"]["impossible_street_rate_detour"] for r in goal_records])
    inv_mass_on = np.array([r["ours"]["on_dist_invalid_mass"] for r in goal_records])
    inv_mass_off = np.array([r["ours"]["off_dist_invalid_mass"] for r in goal_records])
    impossible_corr = {
        "on_invalid_vs_free_impossible_spearman": safe_spearman(inv_mass_on, imp_free),
        "off_invalid_vs_detour_impossible_spearman": safe_spearman(inv_mass_off, imp_det),
    }

    # Hyperparameter instability from sharded or merged manhattan_sweeps
    sweep_summary = {}
    sweeps_data = None
    sweep_shards = sorted(glob.glob("results/manhattan_sweep_*.json"))
    if sweep_shards:
        sweeps_data = {"grids": None, "models": {}}
        for sf in sweep_shards:
            with open(sf, "r") as f:
                sd = json.load(f)
            sweeps_data["grids"] = sd["grids"]
            sweeps_data["models"][sd["model_name"]] = sd["entry"]
        with open("results/manhattan_sweeps.json", "w") as f:
            json.dump(sweeps_data, f, indent=2)
    elif os.path.exists("results/manhattan_sweeps.json"):
        with open("results/manhattan_sweeps.json", "r") as f:
            sweeps_data = json.load(f)

    if sweeps_data is not None:
        for pname in ("epsilon", "num_samples", "max_suffix_len"):
            ostds, vstds, cstds = [], [], []
            for mname, mentry in sweeps_data["models"].items():
                ostds.append(float(np.std([pt["ours"] for pt in mentry[pname]])))
                vstds.append(float(np.std([pt["vafa"] for pt in mentry[pname]])))
                cstds.append(float(np.std([pt["vafa_comp"] for pt in mentry[pname]])))
            sweep_summary[pname] = {
                "ours_mean_std": float(np.mean(ostds)),
                "vafa_combined_mean_std": float(np.mean(vstds)),
                "vafa_comp_mean_std": float(np.mean(cstds)),
            }

    analysis_out = {
        "num_total_models": len(records),
        "num_goal_models": len(goal_records),
        "num_neural_models": len(neural_records),
        "calibration_goal_models": cal_goal,
        "calibration_all_models": cal_all,
        "calibration_neural_models": cal_neural,
        "discrimination": discrimination,
        "impossible_street_correlation": impossible_corr,
        "manhattan_sweep_instability": sweep_summary,
    }
    with open("results/analysis_summary.json", "w") as f:
        json.dump(analysis_out, f, indent=2)
    print("Saved results/analysis_summary.json")

    # =========================================================================
    # FIGURE 1: Calibration Comparison Bar Plot (Spearman rho across 4 downstream tasks)
    # =========================================================================
    plot_metrics = [
        ("CalibratedWM (Ours)", OKABE_ITO["blue"], ""),
        ("Soundness (Dir 2)", OKABE_ITO["green"], "///"),
        ("SoftMN (Dir 1)", OKABE_ITO["sky"], "..."),
        ("Vafa Compression", OKABE_ITO["vermilion"], "xxx"),
        ("Vafa Combined", OKABE_ITO["orange"], "\\\\"),
        ("Next-Token Validity", OKABE_ITO["purple"], "+++"),
        ("Linear State Probe", OKABE_ITO["gray"], "---"),
    ]
    ds_labels = ["Valid Route\nRate", "Shortest-Path\nOptimality", "Random\nDetour", "Adversarial\nDetour", "Mean\n(4 Tasks)"]

    fig1_json = {"categories": ds_labels, "series": []}
    for mname, col, hatch in plot_metrics:
        src = cal_neural[mname]
        vals = [src["per_downstream"][dk]["spearman"] for dk in downstream_keys] + [src["mean_spearman"]]
        lo = [src["per_downstream"][dk]["spearman_ci95"][0] for dk in downstream_keys] + [src["mean_spearman_ci95"][0]]
        hi = [src["per_downstream"][dk]["spearman_ci95"][1] for dk in downstream_keys] + [src["mean_spearman_ci95"][1]]
        fig1_json["series"].append({"name": mname, "y": vals, "ci_low": lo, "ci_high": hi, "color": col, "hatch": hatch})
    with open("figures/data/fig1_calibration_bars.json", "w") as f:
        json.dump(fig1_json, f, indent=2)

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    n_cat = len(ds_labels)
    n_ser = len(plot_metrics)
    x = np.arange(n_cat)
    width = 0.82 / n_ser
    for idx, ser in enumerate(fig1_json["series"]):
        offset = (idx - (n_ser - 1) / 2.0) * width
        y = np.array(ser["y"])
        err_lo = np.maximum(0.0, y - np.array(ser["ci_low"]))
        err_hi = np.maximum(0.0, np.array(ser["ci_high"]) - y)
        ax.bar(
            x + offset,
            y,
            width=width * 0.94,
            label=ser["name"],
            color=ser["color"],
            hatch=ser["hatch"],
            edgecolor="#222222",
            linewidth=1.0,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels)
    ax.set_ylabel("Spearman Rank Correlation ($\\rho$)")
    ax.set_ylim(-0.05, 1.18)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    apply_box_and_grid(ax, grid_axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=4, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13)
    save_dual(fig, "figures/fig1_calibration_comparison")

    # =========================================================================
    # FIGURE 2: Calibration Scatter — Metric Score vs Downstream Composite (Ours vs Vafa)
    # =========================================================================
    fig2_data = []
    for r in goal_records:
        fig2_data.append(
            {
                "id": r["id"],
                "group": r["group"],
                "ours": r["ours"]["score"],
                "vafa_comp": r["vafa"]["compression_precision"],
                "vafa_comb": r["vafa"]["score"],
                "downstream_composite": r["downstream"]["downstream_composite"],
                "adv_detour": r["downstream"]["adversarial_detour_robustness"],
            }
        )
    with open("figures/data/fig2_calibration_scatter.json", "w") as f:
        json.dump(fig2_data, f, indent=2)

    group_style = {
        "oracle_coherent": ("Oracle SP", OKABE_ITO["green"], "*", 150),
        "coherent_trained": ("RW / NSP / Mix", OKABE_ITO["blue"], "o", 90),
        "trained_sp": ("Shortest Paths", OKABE_ITO["orange"], "s", 85),
        "trained_sp_small": ("SP (Small Data)", OKABE_ITO["sky"], "^", 85),
        "trained_sp_tiny": ("SP (4L Tiny)", OKABE_ITO["purple"], "D", 80),
        "incoherent_shortcut": ("Detour Shortcut", OKABE_ITO["vermilion"], "v", 95),
        "incoherent_corrupt": ("Corrupted Map", OKABE_ITO["vermilion"], "X", 100),
        "incoherent_relabeled": ("Relabeled Control", OKABE_ITO["vermilion"], "P", 100),
        "incoherent_conflation": ("State Conflation", OKABE_ITO["gray"], "X", 95),
        "incoherent_untrained": ("Untrained", "#222222", "d", 95),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), sharey=True)
    for ax_idx, (xkey, xlabel) in enumerate([
        ("vafa_comp", "Vafa Compression Precision (Baseline)"),
        ("ours", "CalibratedWM Score (Ours)"),
    ]):
        ax = axes[ax_idx]
        seen_labels = set()
        for pt in fig2_data:
            lbl, col, mk, sz = group_style.get(pt["group"], (pt["group"], OKABE_ITO["gray"], "o", 70))
            show_lbl = lbl if lbl not in seen_labels else None
            seen_labels.add(lbl)
            ax.scatter(
                pt[xkey],
                pt["downstream_composite"],
                c=col,
                marker=mk,
                s=sz,
                edgecolors="white",
                linewidths=0.9,
                label=show_lbl,
                zorder=3,
            )
        xs = np.array([p[xkey] for p in fig2_data])
        ys = np.array([p["downstream_composite"] for p in fig2_data])
        rho_c = safe_spearman(xs, ys)
        ax.text(
            0.05,
            0.91,
            f"Spearman $\\rho = {rho_c:.3f}$",
            transform=ax.transAxes,
            fontsize=15,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
        )
        ax.set_xlabel(xlabel)
        ax.set_xlim(-0.04, 1.05)
        ax.set_ylim(-0.04, 1.05)
        apply_box_and_grid(ax, grid_axis="both")

    axes[0].set_ylabel("Downstream Composite Performance")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=5, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13)
    plt.tight_layout()
    save_dual(fig, "figures/fig2_calibration_scatter")

    # =========================================================================
    # FIGURE 3: Gap Decomposition — Metric Artifact vs Real Detour Incoherence
    # =========================================================================
    key_ids = [
        ("oracle_true_dfa", "True DFA\nOracle"),
        ("vafa_official_rw_1.5B", "Official\nRW 1.5B"),
        ("ft89m_mix_sp_rw_s1500", "FT Mix\n(89M)"),
        ("ft89m_nsp_s1200", "FT NSP\n(89M)"),
        ("vafa_official_sp_89M", "Official\nSP 89M"),
        ("ft89m_corrupt15_s800", "FT Corrupt\n(89M)"),
        ("diag_shortcut_fragile", "Detour\nShortcut"),
        ("ctrl_corrupt_edges_s3000", "Corrupt\nEdges"),
        ("ctrl_relabeled_s3000", "Relabeled\nNodes"),
        ("untrained_gpt2_89M", "Untrained\nGPT-2"),
    ]
    decomp_rows = []
    for mid, short_lbl in key_ids:
        if mid in by_id:
            r = by_id[mid]
            decomp_rows.append(
                {
                    "id": mid,
                    "label": short_lbl,
                    "vafa_comp": r["vafa"]["compression_precision"],
                    "on_dist": r["ours"]["on_dist_score"],
                    "off_dist": r["ours"]["off_dist_score"],
                    "unified": r["ours"]["score"],
                    "valid_route": r["downstream"]["valid_route_rate"],
                    "adv_detour": r["downstream"]["adversarial_detour_robustness"],
                }
            )
    with open("figures/data/fig3_gap_decomposition.json", "w") as f:
        json.dump(decomp_rows, f, indent=2)

    fig, ax = plt.subplots(figsize=(12.8, 5.2))
    x = np.arange(len(decomp_rows))
    w = 0.20
    ax.bar(x - 1.5 * w, [r["vafa_comp"] for r in decomp_rows], width=w, label="Vafa Compression", color=OKABE_ITO["vermilion"], hatch="xxx", edgecolor="#222222", linewidth=1.0)
    ax.bar(x - 0.5 * w, [r["on_dist"] for r in decomp_rows], width=w, label="CalibratedWM On-Dist", color=OKABE_ITO["green"], hatch="///", edgecolor="#222222", linewidth=1.0)
    ax.bar(x + 0.5 * w, [r["off_dist"] for r in decomp_rows], width=w, label="CalibratedWM Off-Dist (Detour)", color=OKABE_ITO["blue"], edgecolor="#222222", linewidth=1.0)
    ax.bar(x + 1.5 * w, [r["adv_detour"] for r in decomp_rows], width=w, label="Adversarial Detour Success", color=OKABE_ITO["orange"], hatch="...", edgecolor="#222222", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in decomp_rows], fontsize=13)
    ax.set_ylabel("Score / Success Rate")
    ax.set_ylim(0.0, 1.08)
    apply_box_and_grid(ax, grid_axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13)
    save_dual(fig, "figures/fig3_gap_decomposition")

    # =========================================================================
    # FIGURE 4: Training Progression Monotonicity Across Checkpoints
    # =========================================================================
    prog_families = [
        ("sp_full", "Shortest Paths (12M)", OKABE_ITO["orange"], "-", "s"),
        ("nsp_gamma", "Noisy SP (12M)", OKABE_ITO["green"], "--", "^"),
        ("rw_manhattan", "Random Walks (12M)", OKABE_ITO["blue"], "-.", "o"),
        ("mix_sp50_rw50", "SP+RW Mix (12M)", OKABE_ITO["purple"], ":", "D"),
    ]
    fig4_json = {"families": {}}
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for fam, lbl, col, ls, mk in prog_families:
        f_recs = sorted([r for r in records if r["family"] == fam], key=lambda r: r["step"])
        if not f_recs:
            continue
        steps = [r["step"] / 1000.0 for r in f_recs]
        ours_s = [r["ours"]["score"] for r in f_recs]
        vafa_c = [r["vafa"]["compression_precision"] for r in f_recs]
        ds_comp = [r["downstream"]["downstream_composite"] for r in f_recs]
        fig4_json["families"][fam] = {"steps_k": steps, "ours": ours_s, "vafa_comp": vafa_c, "downstream_composite": ds_comp}

        axes[0].plot(steps, ds_comp, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.6, markersize=9.0, markeredgecolor="white", markeredgewidth=1.0)
        axes[1].plot(steps, ours_s, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.6, markersize=9.0, markeredgecolor="white", markeredgewidth=1.0)
        axes[2].plot(steps, vafa_c, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.6, markersize=9.0, markeredgecolor="white", markeredgewidth=1.0)

    with open("figures/data/fig4_training_progression.json", "w") as f:
        json.dump(fig4_json, f, indent=2)

    ylabels = ["Downstream Composite", "CalibratedWM Score (Ours)", "Vafa Compression Precision"]
    for ax, yl in zip(axes, ylabels):
        ax.set_xlabel("Training Steps (thousands)")
        ax.set_ylabel(yl)
        ax.set_ylim(-0.04, 1.05)
        apply_box_and_grid(ax, grid_axis="both")
    axes[1].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.92, fontsize=12)
    plt.tight_layout()
    save_dual(fig, "figures/fig4_training_progression")

    # =========================================================================
    # FIGURE 5: Hyperparameter Stability Sweeps (epsilon, M, max_suffix_len) on Manhattan GPT-2
    # =========================================================================
    if sweeps_data is not None:
        with open("figures/data/fig5_hyperparam_sweeps.json", "w") as f:
            json.dump(sweeps_data, f, indent=2)

        plot_models = [
            ("vafa_official_rw_1.5B", "Official RW (1.5B)", OKABE_ITO["blue"], "o"),
            ("vafa_official_sp_89M", "Official SP (89M)", OKABE_ITO["vermilion"], "s"),
            ("mix_sp50_rw50_s6000", "SP+RW Mix (12M)", OKABE_ITO["green"], "^"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), sharey=True)
        sweep_specs = [
            ("epsilon", "Threshold $\\epsilon$", True),
            ("num_samples", "Sample Count $M$", False),
            ("max_suffix_len", "Max Suffix Horizon $H$", False),
        ]
        for ax, (pkey, xlabel, is_log) in zip(axes, sweep_specs):
            for mkey, mlbl, col, mk in plot_models:
                if mkey not in sweeps_data["models"]:
                    continue
                pts = sweeps_data["models"][mkey][pkey]
                xs = [p["val"] for p in pts]
                y_ours = [p["ours"] for p in pts]
                y_vcomp = [p["vafa_comp"] for p in pts]
                ax.plot(xs, y_ours, label=f"{mlbl} — Ours", color=col, linestyle="-", marker=mk, linewidth=2.6, markersize=8.5, markeredgecolor="white", markeredgewidth=1.0)
                ax.plot(xs, y_vcomp, label=f"{mlbl} — Vafa Comp.", color=col, linestyle="--", marker=mk, linewidth=2.2, markersize=7.5, alpha=0.80, markerfacecolor="white", markeredgewidth=1.4)
            if is_log:
                ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylim(-0.04, 1.06)
            apply_box_and_grid(ax, grid_axis="both")

        axes[0].set_ylabel("World-Model Metric Score")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13)
        plt.tight_layout()
        save_dual(fig, "figures/fig5_hyperparam_stability")

    # =========================================================================
    # FIGURE 6: Trajectory Failure-Rate Bound Verification (Goal #5)
    # =========================================================================
    fig6_pts = []
    for r in goal_records:
        fig6_pts.append(
            {
                "id": r["id"],
                "group": r["group"],
                "off_invalid_mass": r["ours"]["off_dist_invalid_mass"],
                "off_cal_invalid_mass": r["ours"].get("off_dist_cal_invalid_mass", r["ours"]["off_dist_invalid_mass"]),
                "failure_rate_bound": r["ours"]["failure_rate_bound"],
                "horizon2_predicted_fail": 1.0 - r["ours"]["off_dist_soundness"],
                "empirical_detour_fail": 1.0 - 0.5 * (
                    r["downstream"]["random_detour_robustness"] + r["downstream"]["adversarial_detour_robustness"]
                ),
                "impossible_street_detour": r["downstream"]["impossible_street_rate_detour"],
            }
        )
    with open("figures/data/fig6_failure_bound.json", "w") as f:
        json.dump(fig6_pts, f, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    # Panel A: Chance-calibrated (1 - off_soundness) vs Empirical Detour Failure Rate
    ax = axes[0]
    xs_a = np.array([p["horizon2_predicted_fail"] for p in fig6_pts])
    ys_a = np.array([p["empirical_detour_fail"] for p in fig6_pts])
    ax.plot([0, 1], [0, 1], linestyle="--", color=OKABE_ITO["gray"], linewidth=1.6, label="Horizon-2 Bound ($y = x$)")
    for p in fig6_pts:
        _, col, mk, sz = group_style.get(p["group"], ("", OKABE_ITO["blue"], "o", 75))
        ax.scatter(p["horizon2_predicted_fail"], p["empirical_detour_fail"], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, zorder=3)
    rho_a = safe_spearman(xs_a, ys_a)
    ax.text(0.48, 0.24, f"Spearman $\\rho = {rho_a:.3f}$", transform=ax.transAxes, fontsize=15, bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92})
    ax.set_xlabel("Implied Horizon-2 Failure $1 - (1 - \\bar{\\mu}_{\\mathrm{cal,off}})^2$")
    ax.set_ylabel("Empirical Detour Trajectory Failure Rate")
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(-0.04, 1.05)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.92)
    apply_box_and_grid(ax, grid_axis="both")

    # Panel B: Off-dist invalid mass vs Empirical Impossible-Street Transition Rate
    ax = axes[1]
    xs_b = np.array([p["off_invalid_mass"] for p in fig6_pts])
    ys_b = np.array([p["impossible_street_detour"] for p in fig6_pts])
    for p in fig6_pts:
        _, col, mk, sz = group_style.get(p["group"], ("", OKABE_ITO["blue"], "o", 75))
        ax.scatter(p["off_invalid_mass"], p["impossible_street_detour"], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, zorder=3)
    rho_b = safe_spearman(xs_b, ys_b)
    ax.text(0.05, 0.88, f"Spearman $\\rho = {rho_b:.3f}$", transform=ax.transAxes, fontsize=15, bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92})
    ax.set_xlabel("Discounted Off-Dist Invalid Mass ($\\bar{\\mu}_{\\mathrm{off}}$)")
    ax.set_ylabel("Empirical Impossible-Street Rate (Detours)")
    ax.set_xlim(-0.04, max(0.55, float(xs_b.max()) + 0.06))
    ax.set_ylim(-0.04, max(0.55, float(ys_b.max()) + 0.06))
    apply_box_and_grid(ax, grid_axis="both")

    plt.tight_layout()
    save_dual(fig, "figures/fig6_failure_bound")

    print("\n=== SUMMARY OF MANHATTAN CALIBRATION (NEURAL MODELS, n=%d) ===" % len(neural_records))
    for mname in cal_neural:
        s = cal_neural[mname]
        p_vc = s.get("vs_vafa_compression", {}).get("p_value_two_sided", 1.0)
        print(
            f"{mname:24s}: mean_rho={s['mean_spearman']:+.3f} "
            f"[{s['mean_spearman_ci95'][0]:+.3f}, {s['mean_spearman_ci95'][1]:+.3f}] | "
            f"mean_tau={s['mean_kendall']:+.3f} | p_vs_vafa_comp={p_vc:.4f}"
        )

    print("\n=== SUMMARY OF MANHATTAN CALIBRATION (ALL GOAL MODELS, n=%d) ===" % len(goal_records))
    for mname in cal_goal:
        s = cal_goal[mname]
        p_vc = s.get("vs_vafa_compression", {}).get("p_value_two_sided", 1.0)
        d = discrimination[mname]
        print(
            f"{mname:24s}: mean_rho={s['mean_spearman']:+.3f} "
            f"[{s['mean_spearman_ci95'][0]:+.3f}, {s['mean_spearman_ci95'][1]:+.3f}] | "
            f"worst_gap={d['worst_case_gap']:+.3f} | AUROC={d['auroc']:.3f} | p_vs_vafa_comp={p_vc:.4f}"
        )


if __name__ == "__main__":
    main()
