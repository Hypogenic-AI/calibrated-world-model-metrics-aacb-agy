"""Print verified markdown tables from all JSON results for REPORT.md."""

from __future__ import annotations

import json
import os


def main() -> None:
    if os.path.exists("results/analysis_summary.json"):
        s = json.load(open("results/analysis_summary.json"))
        print("=== TABLE 1: MANHATTAN NEURAL MODELS CALIBRATION (n=%d) ===" % s["num_neural_models"])
        print("| Metric | Valid Route | SP Optimality | Random Detour | Adv. Detour | Mean $\\rho$ (95% CI) | Mean $\\tau$ | $p$ vs Vafa Comp |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mname, d in s["calibration_neural_models"].items():
            pd = d["per_downstream"]
            ci = d["mean_spearman_ci95"]
            p = d.get("vs_vafa_compression", {}).get("p_value_two_sided", 1.0)
            print(
                f"| {mname} | {pd['valid_route_rate']['spearman']:+.3f} | {pd['shortest_path_optimality']['spearman']:+.3f} | "
                f"{pd['random_detour_robustness']['spearman']:+.3f} | {pd['adversarial_detour_robustness']['spearman']:+.3f} | "
                f"**{d['mean_spearman']:+.3f}** [{ci[0]:+.3f}, {ci[1]:+.3f}] | {d['mean_kendall']:+.3f} | {p:.4f} |"
            )

        print("\n=== TABLE 2: ALL MANHATTAN GOAL MODELS CALIBRATION & DISCRIMINATION (n=%d) ===" % s["num_goal_models"])
        print("| Metric | Mean $\\rho$ (95% CI) | Mean $\\tau$ | Min Coherent | Max Incoherent | Worst Gap | AUROC | $p$ vs Vafa Comp |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mname, d in s["calibration_goal_models"].items():
            ci = d["mean_spearman_ci95"]
            disc = s["discrimination"][mname]
            p = d.get("vs_vafa_compression", {}).get("p_value_two_sided", 1.0)
            print(
                f"| {mname} | **{d['mean_spearman']:+.3f}** [{ci[0]:+.3f}, {ci[1]:+.3f}] | {d['mean_kendall']:+.3f} | "
                f"{disc['min_coherent']:.3f} | {disc['max_incoherent']:.3f} | {disc['worst_case_gap']:+.3f} | "
                f"{disc['auroc']:.3f} | {p:.4f} |"
            )

        print("\n=== IMPOSSIBLE STREET CORRELATIONS ===")
        print(json.dumps(s["impossible_street_correlation"], indent=2))
        print("\n=== MANHATTAN HYPERPARAM INSTABILITY ===")
        print(json.dumps(s["manhattan_sweep_instability"], indent=2))

    if os.path.exists("results/manhattan_all_models.json"):
        m = json.load(open("results/manhattan_all_models.json"))
        print("\n=== TABLE 3: PER-MODEL BREAKDOWN (n=%d) ===" % m["num_models"])
        print("| Model | Group | Ours | On-Dist | Off-Dist | Detour Gap | On Inv | Off Inv | Vafa Comp | Vafa Comb | NT Val | Probe | Valid Route | SP Opt | Rnd Det | Adv Det |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in sorted(m["records"], key=lambda x: -x["ours"]["score"]):
            o = r["ours"]
            v = r["vafa"]
            ds = r["downstream"]
            pr = f"{r['linear_probe_acc']:.3f}" if r["linear_probe_acc"] is not None else "—"
            print(
                f"| `{r['id']}` | {r['group']} | {o['score']:.3f} | {o['on_dist_score']:.3f} | {o['off_dist_score']:.3f} | "
                f"{o['detour_gap']:+.3f} | {o['on_dist_invalid_mass']:.3f} | {o['off_dist_invalid_mass']:.3f} | "
                f"{v['compression_precision']:.3f} | {v['score']:.3f} | {r['next_token_validity']:.3f} | {pr} | "
                f"{ds['valid_route_rate']:.3f} | {ds['shortest_path_optimality']:.3f} | "
                f"{ds['random_detour_robustness']:.3f} | {ds['adversarial_detour_robustness']:.3f} |"
            )

    if os.path.exists("results/vafa_map_reconstruction_stats.json"):
        print("\n=== VAFA MAP RECONSTRUCTION STATS ===")
        print(json.dumps(json.load(open("results/vafa_map_reconstruction_stats.json")), indent=2))


if __name__ == "__main__":
    main()
