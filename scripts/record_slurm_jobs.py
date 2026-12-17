"""Update dsi-slurm-artifacts/<JOB_ID>/job.json files from sacct/squeue for all finished jobs."""

from __future__ import annotations

import datetime
import glob
import json
import os
import subprocess


def state_to_status(state: str) -> str:
    s = state.upper()
    if s == "COMPLETED":
        return "completed"
    if s.startswith("CANCELLED"):
        return "cancelled"
    if s.startswith("TIMEOUT"):
        return "timeout"
    if s.startswith("PREEMPTED"):
        return "preempted"
    if s in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY"):
        return "failed"
    return "unknown"


def main() -> None:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for jp in sorted(glob.glob("dsi-slurm-artifacts/*/job.json")):
        with open(jp, "r") as f:
            data = json.load(f)
        jid = str(data["job_id"])
        # Check if still in squeue
        sq = subprocess.run(
            ["squeue", "-h", "-j", jid, "-o", "%T"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if sq:
            continue  # Still active

        # Query sacct
        out = subprocess.run(
            ["sacct", "-j", jid, "--format=JobID,State,ExitCode", "-P", "-n"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        lines = [l for l in out.splitlines() if l.strip() and "." not in l.split("|")[0]]
        if not lines:
            continue

        tasks = {}
        states = []
        exit_codes = []
        for line in lines:
            parts = line.split("|")
            if len(parts) >= 3:
                tid, st, ec = parts[0], parts[1], parts[2]
                tasks[tid] = {"slurm_state": st, "exit_code": ec, "status": state_to_status(st)}
                states.append(st)
                exit_codes.append(ec)

        # Aggregate state
        if all(s == "COMPLETED" for s in states):
            agg_state = "COMPLETED"
            agg_ec = "0:0"
        elif any(s in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY") for s in states):
            agg_state = next(s for s in states if s in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY"))
            agg_ec = next((ec for s, ec in zip(states, exit_codes) if s == agg_state), "1:0")
        elif any(s.startswith("TIMEOUT") for s in states):
            agg_state = "TIMEOUT"
            agg_ec = exit_codes[0]
        elif any(s.startswith("CANCELLED") for s in states):
            agg_state = "CANCELLED"
            agg_ec = exit_codes[0]
        else:
            agg_state = states[0]
            agg_ec = exit_codes[0]

        data["slurm_state"] = agg_state
        data["exit_code"] = agg_ec
        data["status"] = state_to_status(agg_state)
        data["recorded_at_utc"] = now_utc
        if len(tasks) > 1:
            data["tasks"] = tasks
        with open(jp, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Updated {jp}: {data['status']} ({agg_state}, {agg_ec})")


if __name__ == "__main__":
    main()
