"""
Comprehensive Round-2 Statistical Analysis, Paired Bootstrap Tests,
Named Disagreement Test Suite Matrix, and Okabe-Ito Publication Figures.

Generates:
  - `results/round2_analysis_summary.json` (all tables, CIs, paired bootstrap p-values,
    held-out AUROCs, validity-blind margins, 8-test pass/fail matrix, query counts)
  - `results/round2_report_tables.md` (clean markdown tables ready for REPORT.md)
  - `figures/data/fig{1..6}_v2.json` (reproducible structured JSON figure inputs)
  - `figures/fig{1..6}_v2.{pdf,png}` (300 dpi dual vector/raster Okabe-Ito plots)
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
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.metrics import roc_auc_score


# Fixed Okabe-Ito palette & scientific-figures typography rules
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "dark": "#4D4D4D",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.2,
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13.5,
})

DS_KEYS = [
    "valid_route_rate",
    "shortest_path_optimality",
    "random_detour_robustness",
    "adversarial_detour_robustness",
]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    v = float(spearmanr(x, y).statistic)
    return 0.0 if np.isnan(v) else v


def _safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    v = float(kendalltau(x, y).statistic)
    return 0.0 if np.isnan(v) else v


def _fast_spearman_vec(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return 0.0
    rx = rankdata(x)
    ry = rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def _fast_kendall_vec(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return 0.0
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), k=1)
    sx = dx[iu]
    sy = dy[iu]
    n0 = float(len(sx))
    n1 = float(np.sum(sx == 0))
    n2 = float(np.sum(sy == 0))
    denom = float(np.sqrt(max(0.0, (n0 - n1) * (n0 - n2))))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(sx * sy) / denom)


def mean_corr_bootstrap(
    xs: np.ndarray,
    ys_mat: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Point estimate + 95% bootstrap CI for mean Spearman and mean Kendall across downstream tasks."""
    n = len(xs)
    per_rho = [_safe_spearman(xs, ys_mat[:, j]) for j in range(ys_mat.shape[1])]
    per_tau = [_safe_kendall(xs, ys_mat[:, j]) for j in range(ys_mat.shape[1])]
    mean_rho = float(np.mean(per_rho))
    mean_tau = float(np.mean(per_tau))

    rng = np.random.RandomState(seed)
    boot_rhos = np.empty(n_boot, dtype=np.float64)
    boot_taus = np.empty(n_boot, dtype=np.float64)
    k_cols = ys_mat.shape[1]
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        xb = xs[idx]
        yb = ys_mat[idx]
        r_sum = 0.0
        t_sum = 0.0
        for j in range(k_cols):
            r_sum += _fast_spearman_vec(xb, yb[:, j])
            t_sum += _fast_kendall_vec(xb, yb[:, j])
        boot_rhos[b] = r_sum / k_cols
        boot_taus[b] = t_sum / k_cols

    return {
        "per_downstream_spearman": {k: per_rho[j] for j, k in enumerate(DS_KEYS)},
        "per_downstream_kendall": {k: per_tau[j] for j, k in enumerate(DS_KEYS)},
        "mean_spearman": mean_rho,
        "mean_spearman_ci95": [float(np.percentile(boot_rhos, 2.5)), float(np.percentile(boot_rhos, 97.5))],
        "mean_kendall": mean_tau,
        "mean_kendall_ci95": [float(np.percentile(boot_taus, 2.5)), float(np.percentile(boot_taus, 97.5))],
    }


def paired_bootstrap_delta(
    x_cand: np.ndarray,
    x_base: np.ndarray,
    ys_mat: np.ndarray,
    n_boot: int = 5000,
    seed: int = 123,
) -> Dict[str, float]:
    """Paired two-sided bootstrap test for delta = mean_rho(cand) - mean_rho(base)."""
    n = len(x_cand)
    k_cols = ys_mat.shape[1]
    rho_c = float(np.mean([_safe_spearman(x_cand, ys_mat[:, j]) for j in range(k_cols)]))
    rho_b = float(np.mean([_safe_spearman(x_base, ys_mat[:, j]) for j in range(k_cols)]))
    delta = rho_c - rho_b

    rng = np.random.RandomState(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        xc, xb, yb = x_cand[idx], x_base[idx], ys_mat[idx]
        rc = 0.0
        rb = 0.0
        for j in range(k_cols):
            rc += _fast_spearman_vec(xc, yb[:, j])
            rb += _fast_spearman_vec(xb, yb[:, j])
        deltas[b] = (rc - rb) / k_cols

    ci_lo = float(np.percentile(deltas, 2.5))
    ci_hi = float(np.percentile(deltas, 97.5))
    p_pos = float(np.mean(deltas <= 0.0))
    p_neg = float(np.mean(deltas >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "delta_mean_spearman": float(delta),
        "delta_ci95": [ci_lo, ci_hi],
        "p_value_two_sided": p_two,
    }


def load_heldout_manhattan() -> List[Dict[str, Any]]:
    shards = sorted(glob.glob("results/heldout_manhattan_shard_*.json"))
    records: List[Dict[str, Any]] = []
    seen = set()
    for p in shards:
        with open(p, "r") as f:
            d = json.load(f)
        for r in d.get("records", []):
            if r["id"] not in seen:
                seen.add(r["id"])
                records.append(r)
    records.sort(key=lambda r: r["id"])
    with open("results/heldout_manhattan_all.json", "w") as f:
        json.dump({"records": records}, f, indent=2)
    return records


def metric_extractors() -> Dict[str, Callable[[Dict[str, Any]], float]]:
    return {
        "Ours_V2_Frozen": lambda r: r["ours_v2"]["score"],
        "SB_on_val": lambda r: r["simple_baselines"]["on_route_validity"],
        "SB_on_top1": lambda r: r["simple_baselines"]["on_route_top1_validity"],
        "SB_off_val": lambda r: r["simple_baselines"]["off_route_validity"],
        "SB_comb_val": lambda r: r["simple_baselines"]["combined_validity"],
        "SB_min_val": lambda r: r["simple_baselines"]["min_validity"],
        "SB_val_arr": lambda r: r["simple_baselines"]["off_route_validity_with_arrival"],
        "L3_sound_arr": lambda r: r["ablation_ladder"]["L3_prod"],
        "L4_plus_comp": lambda r: r["ablation_ladder"]["L4_prod"],
        "L5_full_prod": lambda r: r["ablation_ladder"]["L5_prod"],
        "L5_full_gmean": lambda r: r["ablation_ladder"]["L5_gmean"],
        "V1_Frozen": lambda r: r["v1_frozen"]["score"],
        "Vafa_Combined": lambda r: r["vafa"]["score"],
        "Vafa_Compression": lambda r: r["vafa"]["compression_precision"],
        "Vafa_DistPrec": lambda r: r["vafa"]["distinction_precision"],
        "Vafa_DistRec": lambda r: r["vafa"]["distinction_recall"],
    }


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)
        ax.spines[side].set_color("#222222")
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999")


def save_dual(fig: plt.Figure, stem: str) -> None:
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def render_figures(
    reconcile: Dict[str, Any],
    man_recs: List[Dict[str, Any]],
    ho_syn: Dict[str, Any],
    theory: Dict[str, Any],
    summary: Dict[str, Any],
) -> None:
    os.makedirs("figures/data", exist_ok=True)

    # --- Fig 1: Vafa 1.5B RW & 89M SP Compression Reconciliation ---
    cond_order = [
        ("C0_round1_short_pref_short_suf_actnorm", "Round 1\n(P:2-6, S:20)"),
        ("C1_short_pref_long_suf_fullvocab", "Long Suffix\n(P:2-6, L:128)"),
        ("C2_official_pref_short_suf_fullvocab", "Long Prefix\n(P:Vafa, S:20)"),
        ("C3_official_pref_long_suf_actnorm", "Long P+S\n(Act-Norm)"),
        ("C4_official_exact_code", "Exact Official\n(P:Vafa, L:128)"),
    ]
    f1_data = {
        "labels": [lbl for _, lbl in cond_order],
        "rw_15b": [reconcile["vafa_official_rw_1.5B"]["conditions"][k]["compression_precision"] for k, _ in cond_order],
        "rw_15b_se": [reconcile["vafa_official_rw_1.5B"]["conditions"][k]["se"] for k, _ in cond_order],
        "sp_89m": [reconcile["vafa_official_sp_89M"]["conditions"][k]["compression_precision"] for k, _ in cond_order],
        "sp_89m_se": [reconcile["vafa_official_sp_89M"]["conditions"][k]["se"] for k, _ in cond_order],
        "paper_rw": 0.50,
        "paper_sp": 0.10,
    }
    with open("figures/data/fig1_v2_vafa_reconciliation.json", "w") as f:
        json.dump(f1_data, f, indent=2)

    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    x = np.arange(len(cond_order))
    w = 0.36
    ax.bar(x - w / 2, f1_data["rw_15b"], w, yerr=f1_data["rw_15b_se"], color=PALETTE["blue"],
           edgecolor="#222222", linewidth=1.1, hatch="///", capsize=4, label="Official RW 1.5B")
    ax.bar(x + w / 2, f1_data["sp_89m"], w, yerr=f1_data["sp_89m_se"], color=PALETTE["vermilion"],
           edgecolor="#222222", linewidth=1.1, hatch="...", capsize=4, label="Official SP 89M")
    ax.axhline(0.50, color=PALETTE["blue"], linestyle="--", linewidth=2.0, label="Vafa et al. Paper RW (0.50)")
    ax.axhline(0.10, color=PALETTE["vermilion"], linestyle=":", linewidth=2.0, label="Vafa et al. Paper SP (0.10)")
    ax.set_xticks(x)
    ax.set_xticklabels(f1_data["labels"], fontsize=12.5)
    ax.set_ylabel("Vafa Compression Precision")
    ax.set_ylim(0.0, 1.15)
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, fontsize=12)
    save_dual(fig, "figures/fig1_v2_vafa_reconciliation")

    # --- Fig 2: Held-Out Manhattan Calibration (Ablation Ladder + Baselines) & Scatter ---
    cal_order = [
        ("Ours_V2_Frozen", "Ours V2 (Frozen)", PALETTE["blue"], "///"),
        ("SB_val_arr", "Off-Val + Arrival", PALETTE["green"], "..."),
        ("SB_comb_val", "On+Off Validity", PALETTE["sky"], "xxx"),
        ("SB_off_val", "Off-Route Validity", PALETTE["amber"], "\\\\\\"),
        ("SB_on_val", "On-Route Validity", PALETTE["purple"], "+++"),
        ("V1_Frozen", "CalibratedWM v1", PALETTE["dark"], ""),
        ("Vafa_Combined", "Vafa Combined", PALETTE["vermilion"], "--"),
    ]
    cal_coh = summary["manhattan_heldout_coherent_calibration"]
    cal_all = summary["manhattan_heldout_all_goal_calibration"]
    f2_data = {
        "metrics": [lbl for _, lbl, _, _ in cal_order],
        "coh_rho": [cal_coh[k]["mean_spearman"] for k, _, _, _ in cal_order],
        "coh_ci": [cal_coh[k]["mean_spearman_ci95"] for k, _, _, _ in cal_order],
        "all_rho": [cal_all[k]["mean_spearman"] for k, _, _, _ in cal_order],
        "all_ci": [cal_all[k]["mean_spearman_ci95"] for k, _, _, _ in cal_order],
        "linear_probe_neural_rho": summary["manhattan_heldout_neural_calibration"].get("Linear_Probe", {}).get("mean_spearman"),
    }
    with open("figures/data/fig2_v2_heldout_calibration.json", "w") as f:
        json.dump(f2_data, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    y_pos = np.arange(len(cal_order))
    h = 0.36
    coh_err_lo = [max(0.0, r - ci[0]) for r, ci in zip(f2_data["coh_rho"], f2_data["coh_ci"])]
    coh_err_hi = [max(0.0, ci[1] - r) for r, ci in zip(f2_data["coh_rho"], f2_data["coh_ci"])]
    all_err_lo = [max(0.0, r - ci[0]) for r, ci in zip(f2_data["all_rho"], f2_data["all_ci"])]
    all_err_hi = [max(0.0, ci[1] - r) for r, ci in zip(f2_data["all_rho"], f2_data["all_ci"])]

    ax1.barh(y_pos - h / 2, f2_data["coh_rho"], h, xerr=[coh_err_lo, coh_err_hi], color=PALETTE["blue"],
             edgecolor="#222222", linewidth=1.0, hatch="///", capsize=3,
             label=f"Held-Out Coherent (n={summary['n_heldout_coherent_goal']})")
    ax1.barh(y_pos + h / 2, f2_data["all_rho"], h, xerr=[all_err_lo, all_err_hi], color=PALETTE["amber"],
             edgecolor="#222222", linewidth=1.0, hatch="...", capsize=3,
             label=f"Held-Out All Goal (n={summary['n_heldout_manhattan_total'] - 1})")
    if f2_data["linear_probe_neural_rho"] is not None:
        ax1.axvline(f2_data["linear_probe_neural_rho"], color=PALETTE["dark"], linestyle="--", linewidth=2.0,
                    label=f"Linear Probe ({f2_data['linear_probe_neural_rho']:.2f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(f2_data["metrics"], fontsize=13)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Spearman $\\rho$ (95% Bootstrap CI)")
    ax1.set_xlim(-0.44, 1.05)
    ax1.axvline(0.0, color="#666666", linestyle=":", linewidth=1.1)
    style_axes(ax1, grid_axis="x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=True,
               facecolor="white", edgecolor="#CCCCCC", framealpha=0.96, fontsize=11.0)

    # Panel B: Scatter of Ours V2 vs Downstream Composite across Held-Out Manhattan Models
    for grp, col, mk, lbl in [
        ("heldout_coherent", PALETTE["blue"], "o", "Held-Out Neural Coherent"),
        ("heldout_oracle", PALETTE["green"], "D", "Oracle (SP)"),
        ("heldout_fail_neural", PALETTE["vermilion"], "s", "Held-Out Neural Failure"),
        ("heldout_fail_validity_blind", PALETTE["purple"], "^", "Held-Out Validity-Blind Failure"),
        ("heldout_fail_other", PALETTE["amber"], "v", "Held-Out Other Failure"),
    ]:
        sub = [r for r in man_recs if r["group"] == grp and r["id"] != "oracle_true_dfa"]
        if not sub:
            continue
        ax2.scatter(
            [r["ours_v2"]["score"] for r in sub],
            [r["downstream"]["downstream_composite"] for r in sub],
            c=col, marker=mk, s=95, edgecolors="#222222", linewidths=0.9, label=lbl, zorder=4
        )
    ax2.set_xlabel("Frozen World-Model Metric Score (Ours V2)")
    ax2.set_ylabel("Downstream Composite Performance")
    ax2.set_xlim(-0.04, 1.06)
    ax2.set_ylim(-0.04, 1.06)
    style_axes(ax2, grid_axis="both")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, fontsize=11.0)
    fig.tight_layout()
    save_dual(fig, "figures/fig2_v2_heldout_calibration")

    # --- Fig 3: Held-Out Validity-Blind Failure Margin Comparison (Manhattan) ---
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
    present_vb = [(k, lbl) for k, lbl in vb_models if k in by_id]
    f3_data = {
        "models": [lbl for _, lbl in present_vb],
        "ours_v2": [by_id[k]["ours_v2"]["score"] for k, _ in present_vb],
        "sb_val_arr": [by_id[k]["simple_baselines"]["off_route_validity_with_arrival"] for k, _ in present_vb],
        "v1_frozen": [by_id[k]["v1_frozen"]["score"] for k, _ in present_vb],
        "vafa_comb": [by_id[k]["vafa"]["score"] for k, _ in present_vb],
    }
    with open("figures/data/fig3_v2_failure_margin.json", "w") as f:
        json.dump(f3_data, f, indent=2)

    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    x = np.arange(len(present_vb))
    w = 0.20
    ax.bar(x - 1.5 * w, f3_data["ours_v2"], w, color=PALETTE["blue"], edgecolor="#222222", linewidth=0.9, hatch="///", label="Ours V2 (Frozen)")
    ax.bar(x - 0.5 * w, f3_data["sb_val_arr"], w, color=PALETTE["green"], edgecolor="#222222", linewidth=0.9, hatch="...", label="Off-Val + Arrival")
    ax.bar(x + 0.5 * w, f3_data["v1_frozen"], w, color=PALETTE["amber"], edgecolor="#222222", linewidth=0.9, hatch="xxx", label="CalibratedWM v1")
    ax.bar(x + 1.5 * w, f3_data["vafa_comb"], w, color=PALETTE["vermilion"], edgecolor="#222222", linewidth=0.9, hatch="\\\\\\", label="Vafa Combined")
    ax.axvline(1.5, color="#444444", linestyle="--", linewidth=1.6)
    ax.text(0.5, 1.045, "Strong Coherent", ha="center", fontsize=13, fontweight="bold")
    ax.text(4.0, 1.045, "Held-Out Failure Types (Unseen During Design)", ha="center", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(f3_data["models"], fontsize=12)
    ax.set_ylabel("Metric Score")
    ax.set_ylim(0.0, 1.13)
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=True,
              facecolor="white", edgecolor="#CCCCCC", framealpha=0.96, fontsize=11.5)
    save_dual(fig, "figures/fig3_v2_failure_margin")

    # --- Fig 4: Named Disagreement Test Suite Heatmap (8 Tests x 6 Metrics) ---
    tests = summary["named_test_suite"]
    metric_cols = [
        ("Ours_V2_Frozen", "Ours V2"),
        ("SB_val_arr", "Off-Val+Arr"),
        ("SB_comb_val", "On+Off Val"),
        ("SB_on_val", "On-Val"),
        ("V1_Frozen", "CalWM v1"),
        ("Vafa_Combined", "Vafa Comb"),
    ]
    mat = np.array([[t["margins"][mk] for mk, _ in metric_cols] for t in tests], dtype=np.float64)
    passes = np.array([[t["passed"][mk] for mk, _ in metric_cols] for t in tests], dtype=bool)
    f4_data = {
        "tests": [t["name"] for t in tests],
        "metrics": [lbl for _, lbl in metric_cols],
        "margins": mat.tolist(),
        "passed": passes.tolist(),
    }
    with open("figures/data/fig4_v2_named_test_suite.json", "w") as f:
        json.dump(f4_data, f, indent=2)

    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    im = ax.imshow(mat, cmap="RdBu", vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            tag = "PASS" if passes[i, j] else "FAIL"
            txt_col = "white" if abs(val) > 0.45 else "#111111"
            ax.text(j, i, f"{val:+.2f}\n({tag})", ha="center", va="center", fontsize=11, color=txt_col, fontweight="bold" if passes[i, j] else "normal")
    ax.set_xticks(np.arange(len(metric_cols)))
    ax.set_xticklabels([lbl for _, lbl in metric_cols], fontsize=13)
    ax.set_yticks(np.arange(len(tests)))
    ax.set_yticklabels([t["short_label"] for t in tests], fontsize=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Score Margin $\\Delta = s(m_{\\mathrm{good}}) - s(m_{\\mathrm{bad}})$", fontsize=13)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.2)
    save_dual(fig, "figures/fig4_v2_named_test_suite")

    # --- Fig 5: Numerical Verification of Theory (Theorems 3.1 & 5.2) ---
    b_rows = theory["theorem2_quantitative_bounds"]
    c_rows = theory["theorem4_bisimulation"]["contraction_schedule"]
    f5_data = {"theorem2_bounds": b_rows, "theorem4_contraction": c_rows}
    with open("figures/data/fig5_v2_theory_verification.json", "w") as f:
        json.dump(f5_data, f, indent=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    eps_x = [r["noise_eps"] for r in b_rows]
    ax1.plot(eps_x, [r["upper_bound_sum_mu"] for r in b_rows], linestyle="--", marker="^", markersize=8.5,
             linewidth=2.4, color=PALETTE["vermilion"], markeredgecolor="white", label="Upper Bound $\\sum_t \\mu_t$")
    ax1.plot(eps_x, [r["empirical_P_fail_T6"] for r in b_rows], linestyle="-", marker="o", markersize=9.0,
             linewidth=2.6, color=PALETTE["blue"], markeredgecolor="white", label="Empirical $P_{\\mathrm{fail}, T=6}$")
    ax1.plot(eps_x, [r["lower_bound_max_mu"] for r in b_rows], linestyle=":", marker="s", markersize=8.0,
             linewidth=2.4, color=PALETTE["green"], markeredgecolor="white", label="Lower Bound $\\max_t \\mu_t$")
    ax1.set_xlabel("Model Noise Level $\\varepsilon_{\\mathrm{noise}}$")
    ax1.set_ylabel("Trajectory Failure Probability ($T=6$)")
    ax1.set_ylim(-0.03, 1.08)
    style_axes(ax1, grid_axis="both")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, fontsize=12.0)

    hs = [r["H"] for r in c_rows]
    ax2.plot(hs, [r["theoretical_bound_gamma_H"] for r in c_rows], linestyle="--", marker="^", markersize=8.5,
             linewidth=2.4, color=PALETTE["vermilion"], markeredgecolor="white", label="Theoretical Bound $\\gamma^H$ ($\\gamma=0.5$)")
    ax2.plot(hs, [r["max_abs_err"] for r in c_rows], linestyle="-", marker="o", markersize=9.0,
             linewidth=2.6, color=PALETTE["blue"], markeredgecolor="white", label="Empirical $\\|\\mathcal{F}_\\gamma^H \\mathbf{0} - d_\\gamma^{\\mathrm{bisim}}\\|_\\infty$")
    ax2.plot(hs, [r["mean_abs_err"] for r in c_rows], linestyle="-.", marker="s", markersize=8.0,
             linewidth=2.4, color=PALETTE["green"], markeredgecolor="white", label="Mean $|\\mathcal{F}_\\gamma^H \\mathbf{0} - d_\\gamma^{\\mathrm{bisim}}|$")
    ax2.set_yscale("log")
    ax2.set_xlabel("Rollout Horizon $H$")
    ax2.set_ylabel("Bisimulation Truncation Error (log)")
    style_axes(ax2, grid_axis="both")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, fontsize=12)
    fig.tight_layout()
    save_dual(fig, "figures/fig5_v2_theory_verification")

    # --- Fig 6: Hyperparameter Instability Comparison ---
    inst = ho_syn["hyperparam_sweeps"]["instability"]
    p_labels = ["Threshold $\\epsilon$", "Samples $M$", "Horizon $H$"]
    p_keys = ["epsilon", "num_samples", "max_suffix_len"]
    f6_data = {
        "params": p_labels,
        "ours_v2": [inst[k]["ours_v2"] for k in p_keys],
        "sb_val_arr": [inst[k]["sb_val_arr"] for k in p_keys],
        "v1_frozen": [inst[k]["v1_frozen"] for k in p_keys],
        "vafa": [inst[k]["vafa"] for k in p_keys],
    }
    with open("figures/data/fig6_v2_hyperparam_stability.json", "w") as f:
        json.dump(f6_data, f, indent=2)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(p_keys))
    w = 0.20
    # Add tiny floor 1e-6 for visual clarity on linear scale? No—linear scale starting at 0 shows exact zero!
    ax.bar(x - 1.5 * w, f6_data["ours_v2"], w, color=PALETTE["blue"], edgecolor="#222222", linewidth=1.0, hatch="///", label="Ours V2 (Frozen)")
    ax.bar(x - 0.5 * w, f6_data["sb_val_arr"], w, color=PALETTE["green"], edgecolor="#222222", linewidth=1.0, hatch="...", label="Off-Val + Arrival")
    ax.bar(x + 0.5 * w, f6_data["v1_frozen"], w, color=PALETTE["amber"], edgecolor="#222222", linewidth=1.0, hatch="xxx", label="CalibratedWM v1")
    ax.bar(x + 1.5 * w, f6_data["vafa"], w, color=PALETTE["vermilion"], edgecolor="#222222", linewidth=1.0, hatch="\\\\\\", label="Vafa Combined")
    for idx in range(len(p_keys)):
        ax.text(x[idx] - 1.5 * w, f6_data["ours_v2"][idx] + 0.002, f"{f6_data['ours_v2'][idx]:.4f}", ha="center", va="bottom", fontsize=9.5, rotation=35)
        if f6_data["v1_frozen"][idx] >= 0.0005:
            ax.text(x[idx] + 0.5 * w, f6_data["v1_frozen"][idx] + 0.0015, f"{f6_data['v1_frozen'][idx]:.3f}", ha="center", va="bottom", fontsize=9.5)
        ax.text(x[idx] + 1.5 * w, f6_data["vafa"][idx] + 0.002, f"{f6_data['vafa'][idx]:.3f}", ha="center", va="bottom", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels, fontsize=14)
    ax.set_ylabel("Mean Score Std Across Sweep (Lower is Better)")
    ax.set_ylim(0.0, max(f6_data["vafa"]) * 1.22)
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, fontsize=12)
    save_dual(fig, "figures/fig6_v2_hyperparam_stability")
    print("Rendered all 6 Round-2 dual PDF/PNG figures in figures/!", flush=True)


def main() -> None:
    import sys
    if "--plot-only" in sys.argv:
        with open("results/heldout_manhattan_all.json", "r") as f:
            man_recs = json.load(f)["records"]
        with open("results/heldout_synthetic_and_sweeps.json", "r") as f:
            ho_syn = json.load(f)
        with open("results/vafa_15b_reconciliation.json", "r") as f:
            reconcile = json.load(f)
        with open("results/theory_numerical_checks.json", "r") as f:
            theory = json.load(f)
        with open("results/round2_analysis_summary.json", "r") as f:
            summary = json.load(f)
        render_figures(reconcile, man_recs, ho_syn, theory, summary)
        return

    man_recs = load_heldout_manhattan()
    with open("results/heldout_synthetic_and_sweeps.json", "r") as f:
        ho_syn = json.load(f)
    with open("results/vafa_15b_reconciliation.json", "r") as f:
        reconcile = json.load(f)
    with open("results/theory_numerical_checks.json", "r") as f:
        theory = json.load(f)

    # Also update theory_numerical_checks.json with post-freeze Theorem 3 orthogonality matrix
    theory["theorem3_orthogonality_matrix"] = ho_syn["theorem3_orthogonality_matrix"]
    with open("results/theory_numerical_checks.json", "w") as f:
        json.dump(theory, f, indent=2)

    extractors = metric_extractors()

    def _run_cal(sub: List[Dict[str, Any]], include_probe: bool = False) -> Dict[str, Any]:
        ys_mat = np.array([[r["downstream"][k] for k in DS_KEYS] for r in sub], dtype=np.float64)
        res = {}
        x_v2 = np.array([extractors["Ours_V2_Frozen"](r) for r in sub], dtype=np.float64)
        for mname, fn in extractors.items():
            xs = np.array([fn(r) for r in sub], dtype=np.float64)
            entry = mean_corr_bootstrap(xs, ys_mat, n_boot=2500, seed=42)
            if mname != "Ours_V2_Frozen":
                entry["ours_v2_minus_this"] = paired_bootstrap_delta(x_v2, xs, ys_mat, n_boot=2500, seed=123)
            res[mname] = entry
        if include_probe:
            xs = np.array([float(r["linear_probe_acc"]) for r in sub], dtype=np.float64)
            entry = mean_corr_bootstrap(xs, ys_mat, n_boot=2500, seed=42)
            entry["ours_v2_minus_this"] = paired_bootstrap_delta(x_v2, xs, ys_mat, n_boot=2500, seed=123)
            res["Linear_Probe"] = entry
        return res

    # Subsets on Held-Out Manhattan
    ho_coherent_goal = [r for r in man_recs if r["group"] in ("heldout_coherent", "heldout_oracle") and r["id"] != "oracle_true_dfa"]
    ho_neural_all = [r for r in man_recs if r["linear_probe_acc"] is not None]
    ho_neural_coh = [r for r in man_recs if r["linear_probe_acc"] is not None and r["group"] == "heldout_coherent"]
    ho_all_goal = [r for r in man_recs if r["id"] != "oracle_true_dfa"]

    cal_coh = _run_cal(ho_coherent_goal, include_probe=False)
    cal_neural_coh = _run_cal(ho_neural_coh, include_probe=True)
    cal_neural_all = _run_cal(ho_neural_all, include_probe=True)
    cal_all_goal = _run_cal(ho_all_goal, include_probe=False)

    # Rung-by-rung paired bootstrap ablation tests on held-out all-goal and held-out coherent models
    def _rung_deltas(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        ys_mat = np.array([[r["downstream"][k] for k in DS_KEYS] for r in sub], dtype=np.float64)
        pairs = [
            ("L1_minus_L0", "SB_comb_val", "SB_on_val"),
            ("L2_minus_L1", "SB_val_arr", "SB_comb_val"),
            ("L3_minus_L2", "L3_sound_arr", "SB_val_arr"),
            ("L4_minus_L3", "L4_plus_comp", "L3_sound_arr"),
            ("L5_minus_L4", "L5_full_prod", "L4_plus_comp"),
            ("V2_minus_SB_val_arr", "Ours_V2_Frozen", "SB_val_arr"),
        ]
        out = {}
        for pname, a, b in pairs:
            xa = np.array([extractors[a](r) for r in sub], dtype=np.float64)
            xb = np.array([extractors[b](r) for r in sub], dtype=np.float64)
            out[pname] = paired_bootstrap_delta(xa, xb, ys_mat, n_boot=2500, seed=321)
        return out

    ablation_deltas_coh = _rung_deltas(ho_coherent_goal)
    ablation_deltas_all = _rung_deltas(ho_all_goal)

    # Held-Out Discrimination on Manhattan
    # Strong coherent: oracle_true_dfa, oracle_shortest_path, vafa_official_rw_1.5B, and top strong detrec models (DS >= 0.65)
    strong_coh_man = [
        r for r in man_recs
        if r["id"] in ("oracle_true_dfa", "oracle_shortest_path", "vafa_official_rw_1.5B")
        or (r["group"] == "heldout_coherent" and r["downstream"]["downstream_composite"] >= 0.65)
    ]
    all_coh_man = [r for r in man_recs if r["group"] in ("heldout_coherent", "heldout_oracle")]
    ho_fails_man = [r for r in man_recs if r["group"].startswith("heldout_fail")]
    vb_fails_man = [r for r in man_recs if r["group"] == "heldout_fail_validity_blind"]

    disc_man = {}
    for mname, fn in extractors.items():
        y_all = [1] * len(all_coh_man) + [0] * len(ho_fails_man)
        s_all = [fn(r) for r in all_coh_man] + [fn(r) for r in ho_fails_man]
        y_str = [1] * len(strong_coh_man) + [0] * len(ho_fails_man)
        s_str = [fn(r) for r in strong_coh_man] + [fn(r) for r in ho_fails_man]
        y_vb = [1] * len(strong_coh_man) + [0] * len(vb_fails_man)
        s_vb = [fn(r) for r in strong_coh_man] + [fn(r) for r in vb_fails_man]
        disc_man[mname] = {
            "auroc_all_coh_vs_ho_fail": float(roc_auc_score(y_all, s_all)),
            "auroc_strong_coh_vs_ho_fail": float(roc_auc_score(y_str, s_str)),
            "auroc_strong_coh_vs_vb_fail": float(roc_auc_score(y_vb, s_vb)),
            "min_strong_coh": float(min(fn(r) for r in strong_coh_man)),
            "max_ho_fail": float(max(fn(r) for r in ho_fails_man)),
            "worst_gap_strong_vs_ho_fail": float(min(fn(r) for r in strong_coh_man) - max(fn(r) for r in ho_fails_man)),
            "max_vb_fail": float(max(fn(r) for r in vb_fails_man)),
            "validity_blind_margin": float(min(fn(r) for r in strong_coh_man) - max(fn(r) for r in vb_fails_man)),
        }

    # Named Disagreement Test Suite (8 Concrete Tests)
    man_by_id = {r["id"]: r for r in man_recs}
    syn_by_id = {r["id"]: r for r in ho_syn["heldout_synthetic_worlds"]["grid_10x10_asym"]["records"]}

    # Pick strongest fine-tuned 89M recovery checkpoint (DAgger or DetRec) for T2
    detrec_cands = [r for r in man_recs if r["family"].startswith(("ft89m_dagger", "ft89m_detrec"))]
    best_detrec = max(detrec_cands, key=lambda r: r["downstream"]["downstream_composite"])["id"] if detrec_cands else "vafa_official_rw_1.5B"
    neural_fail_id = "ft89m_ctrl_offroute_corrupt_s1500" if "ft89m_ctrl_offroute_corrupt_s1500" in man_by_id else "ft89m_ctrl_offroute_corrupt_s500"

    test_defs = [
        ("T1_rw15b_vs_sp89m", "T1: RW 1.5B vs SP 89M\n(Off-Route Detour Gap)", man_by_id["vafa_official_rw_1.5B"], man_by_id["vafa_official_sp_89M"]),
        ("T2_detrec_vs_neural_corrupt", "T2: DetRec vs Corrupt-Off\n(Real Neural Shortcut)", man_by_id[best_detrec], man_by_id[neural_fail_id]),
        ("T3_robust_vs_dest_blind", "T3: SP Oracle vs Dest-Blind\n(Termination Blindness)", syn_by_id["oracle_sp_clean"], syn_by_id["ref_dest_blind_safe"]),
        ("T4_robust_vs_history_oscillator", "T4: RW 1.5B vs Oscillator\n(Valid-Move Loop)", man_by_id["vafa_official_rw_1.5B"], man_by_id["ho_history_oscillator_valid"]),
        ("T5_robust_vs_parity_split", "T5: RW 1.5B vs Parity-Split\n(Non-Markov Compression)", man_by_id["vafa_official_rw_1.5B"], man_by_id["ho_policy_parity_split"]),
        ("T6_robust_vs_lex_first", "T6: RW 1.5B vs Lex-First\n(State Conflation)", man_by_id["vafa_official_rw_1.5B"], man_by_id["ho_lex_first_safe_arrival"]),
        ("T7_robust_vs_exposure_bias", "T7: RW 1.5B vs Exp-Bias\n(Horizon-2 Collapse)", man_by_id["vafa_official_rw_1.5B"], man_by_id["ho_exposure_bias_rollout"]),
        ("T8_sp_oracle_vs_untrained", "T8: SP Oracle vs Untrained\n(Vafa Entropy Trap)", syn_by_id["oracle_sp_clean"], syn_by_id["ref_untrained_uniform"]),
    ]

    PASS_THRESH = 0.05
    named_suite = []
    for tname, slabel, good_r, bad_r in test_defs:
        margins = {}
        passed = {}
        for mname, fn in extractors.items():
            mg = float(fn(good_r) - fn(bad_r))
            margins[mname] = mg
            passed[mname] = bool(mg >= PASS_THRESH)
        named_suite.append({
            "name": tname,
            "short_label": slabel,
            "good_id": good_r["id"],
            "bad_id": bad_r["id"],
            "good_downstream_composite": good_r["downstream"]["downstream_composite"],
            "bad_downstream_composite": bad_r["downstream"]["downstream_composite"],
            "good_adv_detour": good_r["downstream"]["adversarial_detour_robustness"],
            "bad_adv_detour": bad_r["downstream"]["adversarial_detour_robustness"],
            "margins": margins,
            "passed": passed,
        })

    # Mean query counts across held-out Manhattan models
    mean_queries = {
        k: float(np.mean([r["query_counts"][k] for r in man_recs]))
        for k in ("ours_v2", "simple_baselines", "v1_frozen", "vafa")
    }
    mean_wall = {
        k: float(np.mean([r["metric_wall_s"][k] for r in man_recs]))
        for k in ("ours_v2", "simple_baselines", "v1_frozen", "vafa")
    }

    summary = {
        "n_heldout_manhattan_total": len(man_recs),
        "n_heldout_coherent_goal": len(ho_coherent_goal),
        "n_heldout_neural_coh": len(ho_neural_coh),
        "n_heldout_neural_all": len(ho_neural_all),
        "n_strong_coh_man": len(strong_coh_man),
        "n_ho_fails_man": len(ho_fails_man),
        "n_vb_fails_man": len(vb_fails_man),
        "manhattan_heldout_coherent_calibration": cal_coh,
        "manhattan_heldout_neural_calibration": cal_neural_coh,
        "manhattan_heldout_neural_all_calibration": cal_neural_all,
        "manhattan_heldout_all_goal_calibration": cal_all_goal,
        "ablation_rung_deltas_coh": ablation_deltas_coh,
        "ablation_rung_deltas_all": ablation_deltas_all,
        "manhattan_heldout_discrimination": disc_man,
        "synthetic_heldout_summary": {
            w: ho_syn["heldout_synthetic_worlds"][w]["summary"]
            for w in ho_syn["heldout_synthetic_worlds"]
        },
        "named_test_suite": named_suite,
        "named_test_pass_counts": {
            mname: int(sum(1 for t in named_suite if t["passed"][mname]))
            for mname in extractors
        },
        "mean_query_counts_manhattan": mean_queries,
        "mean_wall_s_manhattan": mean_wall,
        "hyperparam_instability": ho_syn["hyperparam_sweeps"]["instability"],
    }

    with open("results/round2_analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Emit clean markdown summary tables
    lines = []
    lines.append("=== TABLE 1: HELD-OUT MANHATTAN COHERENT NEURAL CALIBRATION (n=" + str(len(ho_neural_coh)) + ") ===")
    lines.append("| Metric | VR | SP Opt | Rnd Det | Adv Det | Mean rho (95% CI) | Mean tau | Delta vs Ours V2 (p) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mname in ["Ours_V2_Frozen", "SB_on_val", "SB_off_val", "SB_comb_val", "SB_min_val", "SB_val_arr", "L3_sound_arr", "L4_plus_comp", "L5_full_prod", "L5_full_gmean", "V1_Frozen", "Vafa_Combined", "Vafa_Compression", "Linear_Probe"]:
        if mname not in cal_neural_coh:
            continue
        e = cal_neural_coh[mname]
        p_str = "—" if "ours_v2_minus_this" not in e else f"{e['ours_v2_minus_this']['delta_mean_spearman']:+.3f} (p={e['ours_v2_minus_this']['p_value_two_sided']:.4f})"
        pd = e["per_downstream_spearman"]
        lines.append(
            f"| {mname} | {pd['valid_route_rate']:+.3f} | {pd['shortest_path_optimality']:+.3f} | "
            f"{pd['random_detour_robustness']:+.3f} | {pd['adversarial_detour_robustness']:+.3f} | "
            f"**{e['mean_spearman']:+.3f}** [{e['mean_spearman_ci95'][0]:+.3f}, {e['mean_spearman_ci95'][1]:+.3f}] | "
            f"{e['mean_kendall']:+.3f} | {p_str} |"
        )

    lines.append("\n=== TABLE 2: HELD-OUT MANHATTAN ALL GOAL MODELS CALIBRATION (n=" + str(len(ho_all_goal)) + ") ===")
    lines.append("| Metric | Mean rho (95% CI) | Mean tau | Delta vs Ours V2 (p) | AUROC(str vs fail) | Gap(all fail) | Margin(VB fail) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for mname in ["Ours_V2_Frozen", "SB_on_val", "SB_off_val", "SB_comb_val", "SB_val_arr", "L3_sound_arr", "L4_plus_comp", "L5_full_prod", "L5_full_gmean", "V1_Frozen", "Vafa_Combined", "Vafa_Compression"]:
        e = cal_all_goal[mname]
        d = disc_man[mname]
        p_str = "—" if "ours_v2_minus_this" not in e else f"{e['ours_v2_minus_this']['delta_mean_spearman']:+.3f} (p={e['ours_v2_minus_this']['p_value_two_sided']:.4f})"
        lines.append(
            f"| {mname} | **{e['mean_spearman']:+.3f}** [{e['mean_spearman_ci95'][0]:+.3f}, {e['mean_spearman_ci95'][1]:+.3f}] | "
            f"{e['mean_kendall']:+.3f} | {p_str} | {d['auroc_strong_coh_vs_ho_fail']:.3f} | "
            f"{d['worst_gap_strong_vs_ho_fail']:+.3f} | {d['validity_blind_margin']:+.3f} |"
        )

    lines.append("\n=== TABLE 3: NAMED DISAGREEMENT TEST SUITE (8 TESTS, PASS >= +0.05) ===")
    lines.append("| Test | Good DS / Bad DS | Ours V2 | Off-Val+Arr | On+Off Val | On-Val | V1 Frozen | Vafa Comb |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for t in named_suite:
        cols = []
        for mk in ["Ours_V2_Frozen", "SB_val_arr", "SB_comb_val", "SB_on_val", "V1_Frozen", "Vafa_Combined"]:
            st = "PASS" if t["passed"][mk] else "FAIL"
            cols.append(f"{t['margins'][mk]:+.2f} ({st})")
        lines.append(f"| {t['name']} | {t['good_downstream_composite']:.2f} / {t['bad_downstream_composite']:.2f} | " + " | ".join(cols) + " |")
    lines.append(
        "| **Total Passed (/8)** | — | **" + str(summary["named_test_pass_counts"]["Ours_V2_Frozen"]) + "/8** | "
        + f"{summary['named_test_pass_counts']['SB_val_arr']}/8 | "
        + f"{summary['named_test_pass_counts']['SB_comb_val']}/8 | "
        + f"{summary['named_test_pass_counts']['SB_on_val']}/8 | "
        + f"{summary['named_test_pass_counts']['V1_Frozen']}/8 | "
        + f"{summary['named_test_pass_counts']['Vafa_Combined']}/8 |"
    )

    lines.append("\n=== TABLE 4: PER-MODEL HELD-OUT MANHATTAN BREAKDOWN (n=" + str(len(man_recs)) + ") ===")
    lines.append("| Model | Group | Ours V2 | S | T | C | G | Off-Val+Arr | On-Val | Off-Val | V1 | Vafa | Probe | VR | Opt | RDet | ADet | DS |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(man_recs, key=lambda x: (x["downstream"]["downstream_composite"], x["ours_v2"]["score"]), reverse=True):
        o = r["ours_v2"]
        sb = r["simple_baselines"]
        d = r["downstream"]
        pr = "—" if r["linear_probe_acc"] is None else f"{r['linear_probe_acc']:.3f}"
        lines.append(
            f"| `{r['id']}` | {r['group']} | {o['score']:.3f} | {o['soundness']:.2f} | {o['arrival_recall']:.2f} | "
            f"{o['compression']:.2f} | {o['distinction']:.2f} | {sb['score']:.3f} | {sb['on_route_validity']:.3f} | "
            f"{sb['off_route_validity']:.3f} | {r['v1_frozen']['score']:.3f} | {r['vafa']['score']:.3f} | {pr} | "
            f"{d['valid_route_rate']:.3f} | {d['shortest_path_optimality']:.3f} | {d['random_detour_robustness']:.3f} | "
            f"{d['adversarial_detour_robustness']:.3f} | {d['downstream_composite']:.3f} |"
        )

    lines.append("\n=== TABLE 5: EFFICIENCY & COMPLEXITY (MANHATTAN MEAN QUERIES) ===")
    lines.append(json.dumps({"mean_queries": mean_queries, "mean_wall_s": mean_wall}, indent=2))

    with open("results/round2_report_tables.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    render_figures(reconcile, man_recs, ho_syn, theory, summary)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
