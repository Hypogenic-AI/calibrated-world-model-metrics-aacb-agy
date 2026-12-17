"""Re-render Figure 6 cleanly from figures/data/fig6_failure_bound.json."""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.abspath("."))
from src.analyze_and_plot import OKABE_ITO, apply_box_and_grid, safe_spearman, save_dual, setup_mpl_style


def main() -> None:
    setup_mpl_style()
    fig6_pts = json.load(open("figures/data/fig6_failure_bound.json"))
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

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    ax = axes[0]
    xs_a = np.array([p["horizon3_predicted_fail"] for p in fig6_pts])
    ys_a = np.array([p["empirical_detour_fail"] for p in fig6_pts])
    ax.plot([0, 1], [0, 1], linestyle="--", color=OKABE_ITO["gray"], linewidth=1.6, label=r"Horizon-3 Lower Bound ($y = x$)")
    for p in fig6_pts:
        _, col, mk, sz = group_style.get(p["group"], ("", OKABE_ITO["blue"], "o", 75))
        ax.scatter(p["horizon3_predicted_fail"], p["empirical_detour_fail"], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, zorder=3)
    rho_a = safe_spearman(xs_a, ys_a)
    ax.text(0.54, 0.25, rf"Spearman $\rho = {rho_a:.3f}$", transform=ax.transAxes, fontsize=15, bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92})
    ax.set_xlabel(r"Implied Horizon-3 Failure $1 - (1 - \bar{\mu}_{\mathrm{off}})^3$")
    ax.set_ylabel("Empirical Detour Trajectory Failure Rate")
    ax.set_xlim(-0.04, 1.05)
    ax.set_ylim(-0.04, 1.05)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.92, fontsize=13)
    apply_box_and_grid(ax, grid_axis="both")

    ax = axes[1]
    xs_b = np.array([p["off_invalid_mass"] for p in fig6_pts])
    ys_b = np.array([p["impossible_street_detour"] for p in fig6_pts])
    for p in fig6_pts:
        _, col, mk, sz = group_style.get(p["group"], ("", OKABE_ITO["blue"], "o", 75))
        ax.scatter(p["off_invalid_mass"], p["impossible_street_detour"], c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.9, zorder=3)
    rho_b = safe_spearman(xs_b, ys_b)
    ax.text(0.05, 0.88, rf"Spearman $\rho = {rho_b:.3f}$", transform=ax.transAxes, fontsize=15, bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92})
    ax.set_xlabel(r"Discounted Off-Dist Invalid Mass ($\bar{\mu}_{\mathrm{off}}$)")
    ax.set_ylabel("Empirical Impossible-Street Rate (Detours)")
    ax.set_xlim(-0.04, max(0.55, float(xs_b.max()) + 0.06))
    ax.set_ylim(-0.04, max(0.55, float(ys_b.max()) + 0.06))
    apply_box_and_grid(ax, grid_axis="both")

    plt.tight_layout()
    save_dual(fig, "figures/fig6_failure_bound")
    print("Re-rendered figures/fig6_failure_bound.{pdf,png} cleanly!")


if __name__ == "__main__":
    main()
