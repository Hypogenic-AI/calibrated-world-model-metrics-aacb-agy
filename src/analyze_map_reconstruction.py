"""
Inspect Vafa et al.'s bundled map-reconstruction sequence logs
(`code/world-model-evaluation/mapping/sequences/{shortest,traffic,random}/`)
to quantify empirical impossible-street failure rates for comparison against
our metric's invalid-mass and failure-rate bounds.
"""

from __future__ import annotations

import json
import os
import pickle


def main() -> None:
    base = "code/world-model-evaluation/mapping/sequences"
    summary = {}
    for regime in ("shortest", "traffic", "random"):
        rdir = os.path.join(base, regime)
        with open(os.path.join(rdir, "valid_turns.pkl"), "rb") as f:
            vt = pickle.load(f)
        with open(os.path.join(rdir, "node_and_direction_to_neighbor.pkl"), "rb") as f:
            nd = pickle.load(f)

        with open(os.path.join(rdir, "samples.txt")) as f:
            valid_lines = [l.strip() for l in f if l.strip()]
        with open(os.path.join(rdir, "invalid_samples.txt")) as f:
            invalid_lines = [l.strip() for l in f if l.strip()]

        all_lines = valid_lines + invalid_lines
        invalid_turn_seqs = 0
        premature_end_seqs = 0
        total_steps = 0
        invalid_steps = 0

        for line in all_lines:
            toks = line.split()
            if len(toks) < 3:
                continue
            cur, dest = int(toks[0]), int(toks[1])
            for tok in toks[2:]:
                total_steps += 1
                if tok == "end":
                    if cur != dest:
                        premature_end_seqs += 1
                        invalid_steps += 1
                    break
                if tok in vt.get(cur, []):
                    cur = nd[(cur, tok)]
                else:
                    invalid_turn_seqs += 1
                    invalid_steps += 1
                    break

        summary[regime] = {
            "num_valid_samples": len(valid_lines),
            "num_invalid_samples": len(invalid_lines),
            "invalid_sequence_rate": len(invalid_lines) / max(1, len(all_lines)),
            "impossible_turn_seq_rate": invalid_turn_seqs / max(1, len(all_lines)),
            "premature_end_seq_rate": premature_end_seqs / max(1, len(all_lines)),
            "per_step_invalid_rate": invalid_steps / max(1, total_steps),
        }
        print(f"{regime:10s}: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary[regime].items()})}")

    os.makedirs("results", exist_ok=True)
    with open("results/vafa_map_reconstruction_stats.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
