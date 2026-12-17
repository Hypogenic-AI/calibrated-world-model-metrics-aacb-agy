"""Record final Slurm accounting state into `dsi-slurm-artifacts/<JOB_ID>/job.json`."""

from __future__ import annotations

import datetime
import json
import os
import subprocess
from typing import Dict

JOBS = [
    ("2401140", "scripts/reconcile_vafa_15b.sbatch", "Initial Vafa 1.5B reconciliation (cancelled: HF 5.x removed epsilon_cutoff)", False),
    ("2401141", "scripts/finetune_ladder_v2.sbatch", "Round 2 strong 89M Manhattan detour-recovery fine-tuning ladder (6 regimes)", True),
    ("2401142", "scripts/design_ablation_and_theory.sbatch", "Design-set-only ablation ladder and Theorems 1, 2, 4 numerical checks", False),
    ("2401195", "scripts/named_test_suite.sbatch", "CPU-only protocol verification, held-out synthetic DFAs, sweeps, and Theorem 4.2 matrix", False),
    ("2401200", "scripts/reconcile_vafa_15b.sbatch", "Reconcile Vafa 1.5B (failed on SimpleTokenizer.decode list input; fixed)", False),
    ("2401213", "scripts/reconcile_vafa_15b.sbatch", "Reconcile Vafa 1.5B (failed on RW all_pairs.pkl fallback; fixed)", False),
    ("2401222", "scripts/eval_heldout_array.sbatch", "Held-out Manhattan 6-GPU sharded evaluation suite (26 held-out models & failure modes)", True),
    ("2401223", "scripts/run_analysis_v2.sbatch", "Chained analysis job (cancelled after 2401213 retry)", False),
    ("2401247", "scripts/reconcile_vafa_15b.sbatch", "Reconcile Vafa 1.5B RW and 89M SP compression precision discrepancy (KV-cached)", False),
    ("2401248", "scripts/run_analysis_v2.sbatch", "Round 2 preliminary analysis (pre-DAgger)", False),
    ("2401287", "scripts/finetune_dagger.sbatch", "Round 2 Masked-Detour DAgger 89M fine-tuning (2 regimes, 6 checkpoints)", True),
    ("2401288", "scripts/eval_dagger_shard.sbatch", "Held-out evaluation of 6 DAgger 89M checkpoints", True),
    ("2401320", "scripts/run_analysis_v2.sbatch", "Final Round 2 paired bootstrap analysis, named test suite, and Okabe-Ito figures (32 held-out Manhattan models)", False),
    ("2401449", "scripts/run_plot_only_v2.sbatch", "Visual polish re-render of Round 2 dual PDF/PNG figures from saved summary JSONs", False),
]


def _status_from_state(st: str) -> str:
    if st == "COMPLETED":
        return "completed"
    if st.startswith("CANCELLED"):
        return "cancelled"
    if st.startswith("TIMEOUT"):
        return "timeout"
    if st.startswith("PREEMPTED"):
        return "preempted"
    if st in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY"):
        return "failed"
    return "unknown"


def main() -> None:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for jid, script, desc, is_array in JOBS:
        jdir = os.path.join("dsi-slurm-artifacts", jid)
        if not os.path.isdir(jdir):
            continue
        out = subprocess.check_output(
            ["sacct", "-j", jid, "--format=JobID,State,ExitCode,Submit", "-P", "-n"],
            text=True,
        ).splitlines()
        rows = []
        for line in out:
            parts = line.strip().split("|")
            if len(parts) != 4:
                continue
            tid, st, ec, sub = parts
            if "." in tid:
                continue
            rows.append((tid, st, ec, sub))
        if not rows:
            continue
        sub_utc = rows[0][3] + "Z" if not rows[0][3].endswith("Z") else rows[0][3]
        if is_array:
            tasks: Dict[str, Dict[str, str]] = {
                tid: {"slurm_state": st, "exit_code": ec} for tid, st, ec, _ in rows
            }
            all_ok = all(st == "COMPLETED" for _, st, _, _ in rows)
            any_fail = any(st in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY") for _, st, _, _ in rows)
            status = "completed" if all_ok else ("failed" if any_fail else _status_from_state(rows[0][1]))
            rec = {
                "job_id": jid,
                "status": status,
                "slurm_state": "COMPLETED" if all_ok else ",".join(sorted({st for _, st, _, _ in rows})),
                "exit_code": "0:0" if all_ok else ",".join(sorted({ec for _, _, ec, _ in rows})),
                "script": script,
                "description": desc,
                "submitted_at_utc": sub_utc,
                "recorded_at_utc": now_utc,
                "tasks": tasks,
            }
        else:
            _, st, ec, _ = rows[0]
            rec = {
                "job_id": jid,
                "status": _status_from_state(st),
                "slurm_state": st,
                "exit_code": ec,
                "script": script,
                "description": desc,
                "submitted_at_utc": sub_utc,
                "recorded_at_utc": now_utc,
            }
        with open(os.path.join(jdir, "job.json"), "w") as f:
            json.dump(rec, f, indent=2)
        print(f"Recorded {jid:8s} -> {rec['status']:10s} ({rec['slurm_state']}, {rec['exit_code']})")


if __name__ == "__main__":
    main()
