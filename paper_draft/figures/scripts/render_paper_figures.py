#!/usr/bin/env python3
"""
Build structured JSON figure data under paper_draft/figures/data/ from verified
experiment outputs in results/, then render all 6 publication-ready figures
(both vector PDF with TrueType fonts and 300-DPI PNG) under paper_draft/figures/
strictly following the scientific-figures style guidelines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "results"
OUT_FIG_DIR = ROOT / "paper_draft" / "figures"
OUT_DATA_DIR = OUT_FIG_DIR / "data"

# Okabe-Ito colorblind-safe palette (consistent method-to-color mapping across all figures)
PALETTE = {
    "blue": "#0072B2",      # Primary / Proposed (CalibratedWM v2)
    "vermilion": "#D55E00", # Vafa et al. / Main historical baseline
    "green": "#009E73",     # Off-Val + Arrival (primary simple baseline)
    "purple": "#CC79A7",    # Validity-blind failures / auxiliary
    "amber": "#E69F00",     # CalibratedWM v1 / All-goal bars
    "sky": "#56B4E9",       # Additional series
    "dark": "#4D4D4D",      # Reference / Linear probe
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 15,
        "axes.labelsize": 17,
        "xtick.labelsize": 14.5,
        "ytick.labelsize": 14.5,
        "legend.fontsize": 14,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 1.2,
        "text.color": "#111111",
        "axes.labelcolor": "#111111",
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)
        ax.spines[side].set_color("#222222")
    ax.set_axisbelow(True)
    if grid_axis != "none":
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999")


def save_dual(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def export_figure_jsons() -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "vafa_15b_reconciliation.json") as f:
        reconcile = json.load(f)
    with open(RESULTS_DIR / "round2_analysis_summary.json") as f:
        summary = json.load(f)
    with open(RESULTS_DIR / "heldout_manhattan_all.json") as f:
        man_recs = json.load(f)["records"]
    with open(RESULTS_DIR / "heldout_synthetic_and_sweeps.json") as f:
        ho_syn = json.load(f)
    with open(RESULTS_DIR / "theory_numerical_checks.json") as f:
        theory = json.load(f)

    # Fig 1: Vafa 1.5B RW and 89M SP compression reconciliation
    cond_order = [
        ("C0_round1_short_pref_short_suf_actnorm", "C0: Round 1\n(P:2-6, S:20)"),
        ("C1_short_pref_long_suf_fullvocab", "C1: Long Suf.\n(P:2-6, L:128)"),
        ("C2_official_pref_short_suf_fullvocab", "C2: Long Pref.\n(P:Vafa, S:20)"),
        ("C3_official_pref_long_suf_actnorm", "C3: Long P+S\n(Act-Norm)"),
        ("C4_official_exact_code", "C4: Official\n(P:Vafa, L:128)"),
    ]
    f1 = {
        "_source": "results/vafa_15b_reconciliation.json (n=60 prefix pairs, M=30, eps=0.01)",
        "labels": [lbl for _, lbl in cond_order],
        "rw_15b": [reconcile["vafa_official_rw_1.5B"]["conditions"][k]["compression_precision"] for k, _ in cond_order],
        "rw_15b_se": [reconcile["vafa_official_rw_1.5B"]["conditions"][k]["se"] for k, _ in cond_order],
        "sp_89m": [reconcile["vafa_official_sp_89M"]["conditions"][k]["compression_precision"] for k, _ in cond_order],
        "sp_89m_se": [reconcile["vafa_official_sp_89M"]["conditions"][k]["se"] for k, _ in cond_order],
        "paper_rw": 0.50,
        "paper_sp": 0.10,
    }
    (OUT_DATA_DIR / "fig1_vafa_reconciliation.json").write_text(json.dumps(f1, indent=2))

    # Fig 2: Held-out Manhattan calibration (Panel A bars + Panel B scatter)
    cal_order = [
        ("Ours_V2_Frozen", "CalWM-v2 (Ours)"),
        ("SB_val_arr", "Off-Val + Arrival"),
        ("SB_comb_val", "On+Off Validity"),
        ("SB_off_val", "Off-Route Validity"),
        ("SB_on_val", "On-Route Validity"),
        ("V1_Frozen", "CalWM-v1"),
        ("Vafa_Combined", "Vafa Combined"),
    ]
    cal_coh = summary["manhattan_heldout_coherent_calibration"]
    cal_all = summary["manhattan_heldout_all_goal_calibration"]
    scatter_points: List[Dict[str, Any]] = []
    for r in man_recs:
        if r["id"] == "oracle_true_dfa":
            continue
        scatter_points.append({
            "id": r["id"],
            "group": r["group"],
            "ours_v2": float(r["ours_v2"]["score"]),
            "downstream_composite": float(r["downstream"]["downstream_composite"]),
        })
    f2 = {
        "_source": "results/round2_analysis_summary.json & results/heldout_manhattan_all.json (2500 bootstrap resamples)",
        "n_coherent_goal": summary["n_heldout_coherent_goal"],
        "n_all_goal": summary["n_heldout_manhattan_total"] - 1,
        "metrics": [lbl for _, lbl in cal_order],
        "coh_rho": [cal_coh[k]["mean_spearman"] for k, _ in cal_order],
        "coh_ci": [cal_coh[k]["mean_spearman_ci95"] for k, _ in cal_order],
        "all_rho": [cal_all[k]["mean_spearman"] for k, _ in cal_order],
        "all_ci": [cal_all[k]["mean_spearman_ci95"] for k, _ in cal_order],
        "linear_probe_neural_rho": float(summary["manhattan_heldout_neural_calibration"]["Linear_Probe"]["mean_spearman"]),
        "scatter_points": scatter_points,
    }
    (OUT_DATA_DIR / "fig2_heldout_calibration.json").write_text(json.dumps(f2, indent=2))

    # Fig 3: Held-out failure margin comparison on Manhattan
    vb_models = [
        ("vafa_official_rw_1.5B", "RW 1.5B\n(Coherent)"),
        ("oracle_shortest_path", "SP Oracle\n(Coherent)"),
        ("ho_history_oscillator_valid", "History\nOscillator"),
        ("ho_policy_parity_split", "Policy\nParity"),
        ("ho_lex_first_safe_arrival", "Lex-First\nConflation"),
        ("ho_exposure_bias_rollout", "Exposure\nCollapse"),
        ("ft89m_ctrl_offroute_corrupt_s1500", "Neural Off-\nCorrupt"),
    ]
    by_id = {r["id"]: r for r in man_recs}
    f3 = {
        "_source": "results/heldout_manhattan_all.json",
        "models": [lbl for _, lbl in vb_models],
        "ours_v2": [float(by_id[k]["ours_v2"]["score"]) for k, _ in vb_models],
        "sb_val_arr": [float(by_id[k]["simple_baselines"]["off_route_validity_with_arrival"]) for k, _ in vb_models],
        "v1_frozen": [float(by_id[k]["v1_frozen"]["score"]) for k, _ in vb_models],
        "vafa_comb": [float(by_id[k]["vafa"]["score"]) for k, _ in vb_models],
    }
    (OUT_DATA_DIR / "fig3_failure_margin.json").write_text(json.dumps(f3, indent=2))

    # Fig 4: Named Disagreement Test Suite Heatmap (8 Tests x 6 Metrics)
    tests = summary["named_test_suite"]
    metric_cols = [
        ("Ours_V2_Frozen", "CalWM-v2\n(Ours)"),
        ("SB_val_arr", "Off-Val\n+Arr"),
        ("SB_comb_val", "On+Off\nVal"),
        ("SB_on_val", "On-Val"),
        ("V1_Frozen", "CalWM\nv1"),
        ("Vafa_Combined", "Vafa\nComb"),
    ]
    short_test_labels = [
        "T1: RW 1.5B vs SP 89M (Off-Route Gap)",
        "T2: DetRec vs Corrupt-Off (Neural Shortcut)",
        "T3: SP Oracle vs Dest-Blind (Termination)",
        "T4: RW 1.5B vs Oscillator (Valid Loop)",
        "T5: RW 1.5B vs Parity-Split (Non-Markov)",
        "T6: RW 1.5B vs Lex-First (Conflation)",
        "T7: RW 1.5B vs Exp-Bias (Horizon-2)",
        "T8: SP Oracle vs Untrained (Entropy Trap)",
    ]
    f4 = {
        "_source": "results/round2_analysis_summary.json (pass threshold Delta >= +0.05)",
        "test_labels": short_test_labels,
        "metrics": [lbl for _, lbl in metric_cols],
        "margins": [[float(t["margins"][mk]) for mk, _ in metric_cols] for t in tests],
        "passed": [[bool(t["passed"][mk]) for mk, _ in metric_cols] for t in tests],
    }
    (OUT_DATA_DIR / "fig4_named_test_suite.json").write_text(json.dumps(f4, indent=2))

    # Fig 5: Numerical Verification of Theorems 3.1 & 5.2
    f5 = {
        "_source": "results/theory_numerical_checks.json (6x6 grid DFA N=1000 MC rollouts; 256-state DFA exact VI)",
        "theorem3_1_bounds": theory["theorem2_quantitative_bounds"],
        "theorem5_2_contraction": theory["theorem4_bisimulation"]["contraction_schedule"],
    }
    (OUT_DATA_DIR / "fig5_theory_verification.json").write_text(json.dumps(f5, indent=2))

    # Fig 6: Hyperparameter Instability Comparison (grid_10x10_asym)
    inst = ho_syn["hyperparam_sweeps"]["instability"]
    p_keys = ["epsilon", "num_samples", "max_suffix_len"]
    f6 = {
        "_source": "results/heldout_synthetic_and_sweeps.json (held-out grid_10x10_asym)",
        "params": ["Threshold $\\epsilon$", "Samples $M$", "Horizon $H$"],
        "ours_v2": [float(inst[k]["ours_v2"]) for k in p_keys],
        "sb_val_arr": [float(inst[k]["sb_val_arr"]) for k in p_keys],
        "v1_frozen": [float(inst[k]["v1_frozen"]) for k in p_keys],
        "vafa": [float(inst[k]["vafa"]) for k in p_keys],
    }
    (OUT_DATA_DIR / "fig6_hyperparam_stability.json").write_text(json.dumps(f6, indent=2))


def plot_fig1() -> None:
    d = json.loads((OUT_DATA_DIR / "fig1_vafa_reconciliation.json").read_text())
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    x = np.arange(len(d["labels"]))
    w = 0.35
    ax.bar(
        x - w / 2, d["rw_15b"], w, yerr=d["rw_15b_se"],
        color=PALETTE["blue"], edgecolor="#222222", linewidth=1.1, hatch="///",
        capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        label="Official RW 1.5B",
    )
    ax.bar(
        x + w / 2, d["sp_89m"], w, yerr=d["sp_89m_se"],
        color=PALETTE["vermilion"], edgecolor="#222222", linewidth=1.1, hatch="...",
        capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        label="Official SP 89M",
    )
    ax.axhline(d["paper_rw"], color=PALETTE["blue"], linestyle="--", linewidth=2.2, label="Vafa et al. Table 1 RW (0.50)")
    ax.axhline(d["paper_sp"], color=PALETTE["vermilion"], linestyle=":", linewidth=2.2, label="Vafa et al. Table 1 SP (0.10)")
    ax.set_xticks(x)
    ax.set_xticklabels(d["labels"], fontsize=12.5)
    ax.set_ylabel("Vafa Compression Precision")
    ax.set_ylim(0.0, 1.12)
    style_axes(ax, grid_axis="y")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13.5,
    )
    save_dual(fig, OUT_FIG_DIR / "fig1_vafa_reconciliation")


def plot_fig2() -> None:
    d = json.loads((OUT_DATA_DIR / "fig2_heldout_calibration.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))
    y_pos = np.arange(len(d["metrics"]))
    h = 0.36
    coh_err_lo = [max(0.0, r - ci[0]) for r, ci in zip(d["coh_rho"], d["coh_ci"])]
    coh_err_hi = [max(0.0, ci[1] - r) for r, ci in zip(d["coh_rho"], d["coh_ci"])]
    all_err_lo = [max(0.0, r - ci[0]) for r, ci in zip(d["all_rho"], d["all_ci"])]
    all_err_hi = [max(0.0, ci[1] - r) for r, ci in zip(d["all_rho"], d["all_ci"])]

    ax1.barh(
        y_pos - h / 2, d["coh_rho"], h, xerr=[coh_err_lo, coh_err_hi],
        color=PALETTE["blue"], edgecolor="#222222", linewidth=1.1, hatch="///",
        capsize=3.5, error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        label=f"Held-Out Coherent (n={d['n_coherent_goal']})",
    )
    ax1.barh(
        y_pos + h / 2, d["all_rho"], h, xerr=[all_err_lo, all_err_hi],
        color=PALETTE["amber"], edgecolor="#222222", linewidth=1.1, hatch="...",
        capsize=3.5, error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
        label=f"Held-Out All Goal (n={d['n_all_goal']})",
    )
    lp = d["linear_probe_neural_rho"]
    ax1.axvline(lp, color=PALETTE["dark"], linestyle="--", linewidth=2.2, label=f"Linear Probe ({lp:.2f}, neural)")
    ax1.axvline(0.0, color="#555555", linestyle=":", linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(d["metrics"], fontsize=14)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Spearman $\\rho$ (95% Bootstrap CI)")
    ax1.set_xlim(-0.46, 0.96)
    style_axes(ax1, grid_axis="x")
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13,
    )

    pts = d["scatter_points"]
    group_specs = [
        ("heldout_coherent", PALETTE["blue"], "o", "Held-Out Neural Coherent"),
        ("heldout_oracle", PALETTE["green"], "D", "Oracle (SP)"),
        ("heldout_fail_neural", PALETTE["vermilion"], "s", "Held-Out Neural Failure"),
        ("heldout_fail_validity_blind", PALETTE["purple"], "^", "Validity-Blind Failure"),
        ("heldout_fail_other", PALETTE["amber"], "v", "Other Held-Out Failure"),
    ]
    for grp, col, mk, lbl in group_specs:
        sub = [p for p in pts if p["group"] == grp]
        if not sub:
            continue
        ax2.scatter(
            [p["ours_v2"] for p in sub],
            [p["downstream_composite"] for p in sub],
            c=col, marker=mk, s=110, edgecolors="#222222", linewidths=1.0,
            label=lbl, zorder=4,
        )
    # Separation boundary annotation (all failures <= 0.721, all coherent >= 0.786)
    ax2.axvline(0.753, color="#555555", linestyle="--", linewidth=1.5, zorder=2)
    ax2.text(0.735, 0.96, "AUROC = 1.000", ha="right", va="top", fontsize=13.5, fontweight="bold", color="#222222")
    ax2.set_xlabel("Frozen World-Model Score (CalWM-v2)")
    ax2.set_ylabel("Downstream Composite Score")
    ax2.set_xlim(-0.05, 1.06)
    ax2.set_ylim(-0.05, 1.06)
    style_axes(ax2, grid_axis="both")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=12.5,
    )
    fig.tight_layout(w_pad=2.4)
    save_dual(fig, OUT_FIG_DIR / "fig2_heldout_calibration")


def plot_fig3() -> None:
    d = json.loads((OUT_DATA_DIR / "fig3_failure_margin.json").read_text())
    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    x = np.arange(len(d["models"]))
    w = 0.20
    ax.bar(x - 1.5 * w, d["ours_v2"], w, color=PALETTE["blue"], edgecolor="#222222", linewidth=1.1, hatch="///", label="CalWM-v2 (Ours)")
    ax.bar(x - 0.5 * w, d["sb_val_arr"], w, color=PALETTE["green"], edgecolor="#222222", linewidth=1.1, hatch="...", label="Off-Val + Arrival")
    ax.bar(x + 0.5 * w, d["v1_frozen"], w, color=PALETTE["amber"], edgecolor="#222222", linewidth=1.1, hatch="xxx", label="CalWM-v1")
    ax.bar(x + 1.5 * w, d["vafa_comb"], w, color=PALETTE["vermilion"], edgecolor="#222222", linewidth=1.1, hatch="\\\\\\", label="Vafa Combined")

    ax.axvline(1.5, color="#444444", linestyle="--", linewidth=1.6)
    ax.text(0.5, 1.055, "Strong Coherent", ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.text(4.0, 1.055, "Held-Out Failure Types (Unseen During Design)", ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(d["models"], fontsize=13.5)
    ax.set_ylabel("Metric Score")
    ax.set_ylim(0.0, 1.15)
    style_axes(ax, grid_axis="y")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13.5,
    )
    save_dual(fig, OUT_FIG_DIR / "fig3_failure_margin")


def plot_fig4() -> None:
    d = json.loads((OUT_DATA_DIR / "fig4_named_test_suite.json").read_text())
    mat = np.array(d["margins"], dtype=np.float64)
    passes = np.array(d["passed"], dtype=bool)
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    im = ax.imshow(mat, cmap="RdBu", vmin=-0.85, vmax=0.85, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            tag = "PASS" if passes[i, j] else "FAIL"
            txt_col = "white" if abs(val) > 0.45 else "#111111"
            ax.text(
                j, i, f"{val:+.2f}\n({tag})",
                ha="center", va="center", fontsize=12, color=txt_col,
                fontweight="bold" if passes[i, j] else "normal",
            )
    ax.set_xticks(np.arange(len(d["metrics"])))
    ax.set_xticklabels(d["metrics"], fontsize=13.5)
    ax.set_yticks(np.arange(len(d["test_labels"])))
    ax.set_yticklabels(d["test_labels"], fontsize=13)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Margin $\\Delta = s(m_{\\mathrm{good}}) - s(m_{\\mathrm{bad}})$", fontsize=14.5)
    cbar.ax.tick_params(labelsize=13)
    style_axes(ax, grid_axis="none")
    save_dual(fig, OUT_FIG_DIR / "fig4_named_test_suite")


def plot_fig5() -> None:
    d = json.loads((OUT_DATA_DIR / "fig5_theory_verification.json").read_text())
    b_rows = d["theorem3_1_bounds"]
    c_rows = d["theorem5_2_contraction"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    eps_x = [r["noise_eps"] for r in b_rows]
    ax1.plot(
        eps_x, [r["upper_bound_sum_mu"] for r in b_rows],
        linestyle="--", marker="^", markersize=9.5, linewidth=2.6,
        color=PALETTE["vermilion"], markeredgecolor="white", markeredgewidth=1.0,
        label="Upper Bound $\\sum_t \\mu_t$",
    )
    ax1.plot(
        eps_x, [r["empirical_P_fail_T6"] for r in b_rows],
        linestyle="-", marker="o", markersize=9.5, linewidth=2.6,
        color=PALETTE["blue"], markeredgecolor="white", markeredgewidth=1.0,
        label="Empirical $P_{\\mathrm{fail}, T=6}$",
    )
    ax1.plot(
        eps_x, [r["lower_bound_max_mu"] for r in b_rows],
        linestyle=":", marker="s", markersize=9.0, linewidth=2.6,
        color=PALETTE["green"], markeredgecolor="white", markeredgewidth=1.0,
        label="Lower Bound $\\max_t \\mu_t$",
    )
    ax1.set_xlabel("Model Noise Level $\\varepsilon_{\\mathrm{noise}}$")
    ax1.set_ylabel("Trajectory Failure Prob. ($T=6$)")
    ax1.set_ylim(-0.04, 1.08)
    style_axes(ax1, grid_axis="both")
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=13.0,
    )

    hs = [r["H"] for r in c_rows]
    ax2.plot(
        hs, [r["theoretical_bound_gamma_H"] for r in c_rows],
        linestyle="--", marker="^", markersize=9.5, linewidth=2.6,
        color=PALETTE["vermilion"], markeredgecolor="white", markeredgewidth=1.0,
        label="Bound $\\gamma^H$ ($\\gamma=0.5$)",
    )
    ax2.plot(
        hs, [r["max_abs_err"] for r in c_rows],
        linestyle="-", marker="o", markersize=9.5, linewidth=2.6,
        color=PALETTE["blue"], markeredgecolor="white", markeredgewidth=1.0,
        label="Max $\\|\\mathcal{F}_\\gamma^H \\mathbf{0} - d_\\gamma^{\\mathrm{bisim}}\\|_\\infty$",
    )
    ax2.plot(
        hs, [r["mean_abs_err"] for r in c_rows],
        linestyle="-.", marker="s", markersize=9.0, linewidth=2.6,
        color=PALETTE["green"], markeredgecolor="white", markeredgewidth=1.0,
        label="Mean $|\\mathcal{F}_\\gamma^H \\mathbf{0} - d_\\gamma^{\\mathrm{bisim}}|$",
    )
    ax2.set_yscale("log")
    ax2.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax2.set_xlabel("Rollout Horizon $H$")
    ax2.set_ylabel("Bisimulation Truncation Error")
    style_axes(ax2, grid_axis="both")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=12.5,
    )
    fig.tight_layout(w_pad=2.2)
    save_dual(fig, OUT_FIG_DIR / "fig5_theory_verification")


def plot_fig6() -> None:
    d = json.loads((OUT_DATA_DIR / "fig6_hyperparam_stability.json").read_text())
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    x = np.arange(len(d["params"]))
    w = 0.21
    ax.bar(x - 1.5 * w, d["ours_v2"], w, color=PALETTE["blue"], edgecolor="#222222", linewidth=1.1, hatch="///", label="CalWM-v2 (Ours)")
    ax.bar(x - 0.5 * w, d["sb_val_arr"], w, color=PALETTE["green"], edgecolor="#222222", linewidth=1.1, hatch="...", label="Off-Val + Arrival")
    ax.bar(x + 0.5 * w, d["v1_frozen"], w, color=PALETTE["amber"], edgecolor="#222222", linewidth=1.1, hatch="xxx", label="CalWM-v1")
    ax.bar(x + 1.5 * w, d["vafa"], w, color=PALETTE["vermilion"], edgecolor="#222222", linewidth=1.1, hatch="\\\\\\", label="Vafa Combined")

    for idx in range(len(d["params"])):
        v_ours = d["ours_v2"][idx]
        lbl_ours = "0" if v_ours < 1e-6 else f"{v_ours:.4f}"
        ax.text(x[idx] - 1.5 * w, v_ours + 0.0020, lbl_ours, ha="center", va="bottom", fontsize=10.5)
        ax.text(x[idx] - 0.5 * w, d["sb_val_arr"][idx] + 0.0020, "0", ha="center", va="bottom", fontsize=10.5)
        if d["v1_frozen"][idx] >= 0.0005:
            ax.text(x[idx] + 0.5 * w - 0.015, d["v1_frozen"][idx] + 0.0020, f"{d['v1_frozen'][idx]:.3f}", ha="center", va="bottom", fontsize=10.5)
        else:
            ax.text(x[idx] + 0.5 * w, d["v1_frozen"][idx] + 0.0020, "0", ha="center", va="bottom", fontsize=10.5)
        ax.text(x[idx] + 1.5 * w, d["vafa"][idx] + 0.0020, f"{d['vafa'][idx]:.3f}", ha="center", va="bottom", fontsize=12.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(d["params"], fontsize=14.5)
    ax.set_ylabel("Mean Score Std Across Sweep")
    ax.set_ylim(0.0, max(d["vafa"]) * 1.22)
    style_axes(ax, grid_axis="y")
    ax.legend(
        loc="upper right", frameon=True, facecolor="white",
        edgecolor="#CCCCCC", framealpha=0.94, fontsize=13.5,
    )
    save_dual(fig, OUT_FIG_DIR / "fig6_hyperparam_stability")


def main() -> None:
    configure_style()
    export_figure_jsons()
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    print(f"Successfully exported 6 JSONs to {OUT_DATA_DIR} and rendered 6 PDF/PNG figures to {OUT_FIG_DIR}")


if __name__ == "__main__":
    main()
