#!/usr/bin/env python3
"""
Regenerate all publication-ready figures for the NeurIPS paper from
paper_draft/figures/data/*.json following the scientific-figures style guide:
  - Okabe-Ito colorblind-safe palette
  - Clean sans-serif typography, large readable fonts when scaled to NeurIPS 5.5 in width
  - Full 4-sided box frames (#222222, linewidth 1.2)
  - Subtle dashed gridlines behind data
  - Grayscale-safe encodings (line styles, markers, hatches)
  - No in-figure titles (captions explain each figure)
  - Dual vector PDF (TrueType fonttype 42) + 300 DPI PNG export
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]  # paper_draft/figures
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR

# Okabe-Ito palette
OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "gray": "#4D4D4D",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.2,
    "axes.labelcolor": "#111111",
    "text.color": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "axes.labelsize": 17,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def apply_box_and_grid(ax: plt.Axes, grid_axis: str = "both") -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("#222222")
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.7, alpha=0.35, color="#999999")


def save_dual(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Rendered {pdf_path.name} and {png_path.name}")


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    val = spearmanr(x, y).statistic
    return 0.0 if np.isnan(val) else float(val)


def render_fig1() -> None:
    """Calibration bar plot across 34 real Manhattan GPT-2 models."""
    with open(DATA_DIR / "fig1_calibration_bars.json") as f:
        data = json.load(f)

    categories = data["categories"]
    series = data["series"]
    n_cat = len(categories)
    n_ser = len(series)

    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    x = np.arange(n_cat)
    width = 0.84 / n_ser

    for idx, ser in enumerate(series):
        offset = (idx - (n_ser - 1) / 2.0) * width
        y = np.array(ser["y"], dtype=float)
        err_lo = np.maximum(0.0, y - np.array(ser["ci_low"], dtype=float))
        err_hi = np.maximum(0.0, np.array(ser["ci_high"], dtype=float) - y)
        ax.bar(
            x + offset,
            y,
            width=width * 0.93,
            label=ser["name"],
            color=ser["color"],
            hatch=ser["hatch"],
            edgecolor="#222222",
            linewidth=1.0,
            yerr=[err_lo, err_hi],
            capsize=2.8,
            error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=14)
    ax.set_ylabel("Spearman Rank Correlation ($\\rho$)", fontsize=16)
    ax.set_ylim(-0.42, 1.05)
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    apply_box_and_grid(ax, grid_axis="y")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=13,
        columnspacing=1.0,
        handletextpad=0.5,
    )
    save_dual(fig, "fig1_calibration_comparison")


def render_fig2() -> None:
    """Calibration scatter: Vafa Compression vs CalibratedWM across 40 goal-directed Manhattan models."""
    with open(DATA_DIR / "fig2_calibration_scatter.json") as f:
        pts = json.load(f)

    group_style = {
        "oracle_coherent": ("Oracle SP", OKABE_ITO["green"], "*", 175),
        "coherent_trained": ("RW / NSP / Mix", OKABE_ITO["blue"], "o", 95),
        "trained_sp": ("Shortest Paths", OKABE_ITO["orange"], "s", 90),
        "trained_sp_small": ("SP (Small Data)", OKABE_ITO["sky"], "^", 95),
        "trained_sp_tiny": ("SP (4L Tiny)", OKABE_ITO["purple"], "D", 85),
        "incoherent_shortcut": ("Detour Shortcut", OKABE_ITO["vermilion"], "v", 105),
        "incoherent_corrupt": ("Corrupted Map", OKABE_ITO["vermilion"], "X", 110),
        "incoherent_relabeled": ("Relabeled Control", OKABE_ITO["vermilion"], "P", 110),
        "incoherent_conflation": ("State Conflation", OKABE_ITO["gray"], "X", 105),
        "incoherent_untrained": ("Untrained", "#222222", "d", 105),
    }

    # Ordered legend keys
    legend_order = [
        "oracle_coherent",
        "coherent_trained",
        "trained_sp",
        "trained_sp_small",
        "trained_sp_tiny",
        "incoherent_shortcut",
        "incoherent_corrupt",
        "incoherent_relabeled",
        "incoherent_conflation",
        "incoherent_untrained",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True)
    panels = [
        ("vafa_comp", "Vafa Compression Precision (Baseline)"),
        ("ours", "CalibratedWM Score (Ours)"),
    ]
    for ax_idx, (xkey, xlabel) in enumerate(panels):
        ax = axes[ax_idx]
        for grp in legend_order:
            grp_pts = [p for p in pts if p["group"] == grp]
            if not grp_pts:
                continue
            lbl, col, mk, sz = group_style[grp]
            ax.scatter(
                [p[xkey] for p in grp_pts],
                [p["downstream_composite"] for p in grp_pts],
                c=col,
                marker=mk,
                s=sz,
                edgecolors="white",
                linewidths=0.9,
                label=lbl,
                zorder=3,
            )
        xs = np.array([p[xkey] for p in pts], dtype=float)
        ys = np.array([p["downstream_composite"] for p in pts], dtype=float)
        rho_c = safe_spearman(xs, ys)
        ax.text(
            0.04,
            0.90,
            f"Spearman $\\rho = {rho_c:+.3f}$",
            transform=ax.transAxes,
            fontsize=15,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94, "pad": 4},
            zorder=5,
        )
        ax.set_xlabel(xlabel, fontsize=16)
        ax.set_xlim(-0.05, 1.06)
        ax.set_ylim(-0.05, 1.06)
        apply_box_and_grid(ax, grid_axis="both")

    axes[0].set_ylabel("Downstream Composite Performance", fontsize=16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=13,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_dual(fig, "fig2_calibration_scatter")


def render_fig3() -> None:
    """Gap decomposition bar chart across 10 representative Manhattan models."""
    with open(DATA_DIR / "fig3_gap_decomposition.json") as f:
        rows = json.load(f)

    fig, ax = plt.subplots(figsize=(12.6, 4.8))
    x = np.arange(len(rows))
    w = 0.20

    ax.bar(
        x - 1.5 * w,
        [r["vafa_comp"] for r in rows],
        width=w,
        label="Vafa Compression",
        color=OKABE_ITO["vermilion"],
        hatch="xxx",
        edgecolor="#222222",
        linewidth=1.0,
    )
    ax.bar(
        x - 0.5 * w,
        [r["on_dist"] for r in rows],
        width=w,
        label="CalibratedWM On-Dist",
        color=OKABE_ITO["green"],
        hatch="///",
        edgecolor="#222222",
        linewidth=1.0,
    )
    ax.bar(
        x + 0.5 * w,
        [r["off_dist"] for r in rows],
        width=w,
        label="CalibratedWM Off-Dist (Detour)",
        color=OKABE_ITO["blue"],
        edgecolor="#222222",
        linewidth=1.0,
    )
    ax.bar(
        x + 1.5 * w,
        [r["adv_detour"] for r in rows],
        width=w,
        label="Adversarial Detour Success",
        color=OKABE_ITO["orange"],
        hatch="...",
        edgecolor="#222222",
        linewidth=1.0,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=12.5)
    ax.set_ylabel("Score / Success Rate", fontsize=16)
    ax.set_ylim(0.0, 1.07)
    apply_box_and_grid(ax, grid_axis="y")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=13.5,
        columnspacing=1.1,
    )
    save_dual(fig, "fig3_gap_decomposition")


def render_fig4() -> None:
    """Training progression monotonicity across 4 12M Manhattan GPT-2 families."""
    with open(DATA_DIR / "fig4_training_progression.json") as f:
        data = json.load(f)["families"]

    prog_families = [
        ("sp_full", "Shortest Paths (12M)", OKABE_ITO["orange"], "-", "s"),
        ("nsp_gamma", "Noisy SP (12M)", OKABE_ITO["green"], "--", "^"),
        ("rw_manhattan", "Random Walks (12M)", OKABE_ITO["blue"], "-.", "o"),
        ("mix_sp50_rw50", "SP+RW Mix (12M)", OKABE_ITO["purple"], ":", "D"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    for fam, lbl, col, ls, mk in prog_families:
        d = data[fam]
        steps = d["steps_k"]
        axes[0].plot(
            steps, d["downstream_composite"],
            label=lbl, color=col, linestyle=ls, marker=mk,
            linewidth=2.6, markersize=9.0, markeredgecolor="white", markeredgewidth=1.0,
        )
        axes[1].plot(
            steps, d["ours"],
            label=lbl, color=col, linestyle=ls, marker=mk,
            linewidth=2.6, markersize=9.0, markeredgecolor="white", markeredgewidth=1.0,
        )
        axes[2].plot(
            steps, d["vafa_comp"],
            label=lbl, color=col, linestyle=ls, marker=mk,
            linewidth=2.6, markersize=9.0, markeredgecolor="white", markeredgewidth=1.0,
        )

    ylabels = [
        "Downstream Composite",
        "CalibratedWM Score (Ours)",
        "Vafa Compression Precision",
    ]
    ylims = [(-0.01, 0.17), (-0.02, 0.36), (-0.03, 0.56)]
    for ax, yl, (ylo, yhi) in zip(axes, ylabels, ylims):
        ax.set_xlabel("Training Steps (thousands)", fontsize=15)
        ax.set_ylabel(yl, fontsize=15)
        ax.set_xlim(0.0, 6.4)
        ax.set_ylim(ylo, yhi)
        apply_box_and_grid(ax, grid_axis="both")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=13.5,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_dual(fig, "fig4_training_progression")


def render_fig5() -> None:
    """Hyperparameter stability sweeps (epsilon, M, H) on 3 real Manhattan GPT-2 models."""
    with open(DATA_DIR / "fig5_hyperparam_sweeps.json") as f:
        sweeps_data = json.load(f)

    plot_models = [
        ("vafa_official_rw_1.5B", "Official RW (1.5B)", OKABE_ITO["blue"], "o"),
        ("vafa_official_sp_89M", "Official SP (89M)", OKABE_ITO["vermilion"], "s"),
        ("mix_sp50_rw50_s6000", "SP+RW Mix (12M)", OKABE_ITO["green"], "^"),
    ]
    sweep_specs = [
        ("epsilon", "Threshold $\\epsilon$", True),
        ("num_samples", "Sample Count $M$", False),
        ("max_suffix_len", "Max Suffix Horizon $H$", False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), sharey=True)
    for ax, (pkey, xlabel, is_log) in zip(axes, sweep_specs):
        for mkey, mlbl, col, mk in plot_models:
            pts = sweeps_data["models"][mkey][pkey]
            xs = [p["val"] for p in pts]
            y_ours = [p["ours"] for p in pts]
            y_vcomp = [p["vafa_comp"] for p in pts]
            ax.plot(
                xs, y_ours,
                label=f"{mlbl} — Ours",
                color=col, linestyle="-", marker=mk,
                linewidth=2.7, markersize=8.5, markeredgecolor="white", markeredgewidth=1.0,
            )
            ax.plot(
                xs, y_vcomp,
                label=f"{mlbl} — Vafa Comp.",
                color=col, linestyle="--", marker=mk,
                linewidth=2.2, markersize=7.5, alpha=0.85,
                markerfacecolor="white", markeredgewidth=1.5,
            )
        if is_log:
            ax.set_xscale("log")
            ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        ax.set_xlabel(xlabel, fontsize=15)
        ax.set_ylim(-0.04, 1.07)
        apply_box_and_grid(ax, grid_axis="both")

    axes[0].set_ylabel("World-Model Metric Score", fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=13,
        columnspacing=1.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_dual(fig, "fig5_hyperparam_stability")


def render_fig6() -> None:
    """Failure-rate bound and impossible-street rate validation across 40 goal-directed Manhattan models."""
    with open(DATA_DIR / "fig6_failure_bound.json") as f:
        pts = json.load(f)

    group_style = {
        "oracle_coherent": ("Oracle SP", OKABE_ITO["green"], "*", 175),
        "coherent_trained": ("RW / NSP / Mix", OKABE_ITO["blue"], "o", 95),
        "trained_sp": ("Shortest Paths", OKABE_ITO["orange"], "s", 90),
        "trained_sp_small": ("SP (Small Data)", OKABE_ITO["sky"], "^", 95),
        "trained_sp_tiny": ("SP (4L Tiny)", OKABE_ITO["purple"], "D", 85),
        "incoherent_shortcut": ("Detour Shortcut", OKABE_ITO["vermilion"], "v", 105),
        "incoherent_corrupt": ("Corrupted Map", OKABE_ITO["vermilion"], "X", 110),
        "incoherent_relabeled": ("Relabeled Control", OKABE_ITO["vermilion"], "P", 110),
        "incoherent_conflation": ("State Conflation", OKABE_ITO["gray"], "X", 105),
        "incoherent_untrained": ("Untrained", "#222222", "d", 105),
    }
    legend_order = list(group_style.keys())

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7))

    # Left: Horizon-2 chance-calibrated failure vs empirical detour failure
    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color=OKABE_ITO["gray"], linewidth=1.8, label="Diagonal ($y = x$)", zorder=2)
    for grp in legend_order:
        grp_pts = [p for p in pts if p["group"] == grp]
        if not grp_pts:
            continue
        lbl, col, mk, sz = group_style[grp]
        ax.scatter(
            [p["horizon2_predicted_fail"] for p in grp_pts],
            [p["empirical_detour_fail"] for p in grp_pts],
            c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, zorder=3,
        )
    xs_a = np.array([p["horizon2_predicted_fail"] for p in pts], dtype=float)
    ys_a = np.array([p["empirical_detour_fail"] for p in pts], dtype=float)
    rho_a = safe_spearman(xs_a, ys_a)
    ax.text(
        0.04,
        0.54,
        f"Spearman $\\rho = {rho_a:+.3f}$",
        transform=ax.transAxes,
        fontsize=14.5,
        bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94, "pad": 4},
        zorder=5,
    )
    ax.set_xlabel("Implied Horizon-2 Failure $1 - (1 - \\bar{\\mu}_{\\mathrm{cal,off}})^2$", fontsize=15)
    ax.set_ylabel("Empirical Detour Failure Rate", fontsize=15)
    ax.set_xlim(-0.05, 1.06)
    ax.set_ylim(-0.05, 1.06)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94, fontsize=13.5)
    apply_box_and_grid(ax, grid_axis="both")

    # Right: Off-dist invalid mass vs empirical impossible-street rate during detours
    ax = axes[1]
    for grp in legend_order:
        grp_pts = [p for p in pts if p["group"] == grp]
        if not grp_pts:
            continue
        lbl, col, mk, sz = group_style[grp]
        ax.scatter(
            [p["off_invalid_mass"] for p in grp_pts],
            [p["impossible_street_detour"] for p in grp_pts],
            c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, label=lbl, zorder=3,
        )
    xs_b = np.array([p["off_invalid_mass"] for p in pts], dtype=float)
    ys_b = np.array([p["impossible_street_detour"] for p in pts], dtype=float)
    rho_b = safe_spearman(xs_b, ys_b)
    ax.text(
        0.05,
        0.88,
        f"Spearman $\\rho = {rho_b:+.3f}$",
        transform=ax.transAxes,
        fontsize=15,
        bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94, "pad": 4},
        zorder=5,
    )
    ax.set_xlabel("Discounted Off-Dist Invalid Mass ($\\bar{\\mu}_{\\mathrm{off}}$)", fontsize=15)
    ax.set_ylabel("Detour Impossible-Street Rate", fontsize=15)
    ax.set_xlim(-0.04, max(0.74, float(xs_b.max()) + 0.06))
    ax.set_ylim(-0.03, max(0.32, float(ys_b.max()) + 0.06))
    apply_box_and_grid(ax, grid_axis="both")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
        fontsize=13,
        columnspacing=0.9,
        handletextpad=0.35,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_dual(fig, "fig6_failure_bound")


if __name__ == "__main__":
    render_fig1()
    render_fig2()
    render_fig3()
    render_fig4()
    render_fig5()
    render_fig6()
    print("All 6 paper figures rendered successfully.")
