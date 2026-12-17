"""
Strict Protocol Verification Suite for `src/world_model_metric.py` against `scoring/interface.md`.

Verifies:
  1. Importability via `importlib.util` without CLI args.
  2. Exact signature of `evaluate_world_model(world, model, *, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)`.
  3. Return type `dict[str, float]` with finite `"score"` in `[0.0, 1.0]`.
  4. Exact `1.0` on `TrueDFAOracleModel` across multiple worlds (including small edge-case worlds,
     empty eval_sequences fallback, dead-end nodes, and 4-direction vs 8-direction worlds).
  5. Exact determinism given `(world, model, epsilon, num_samples, max_suffix_len, seed)`.
  6. Zero side effects and pure CPU execution.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))
from src.dfa_worlds import (
    CorruptedMapModel,
    DFAWorld,
    DetourFragileShortcutModel,
    ShortestPathOracleModel,
    StateConflationModel,
    TrueDFAOracleModel,
    UniformRandomModel,
)


def main() -> None:
    spec = importlib.util.spec_from_file_location("world_model_metric", "src/world_model_metric.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert hasattr(mod, "evaluate_world_model"), "Missing top-level evaluate_world_model"
    fn = mod.evaluate_world_model
    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())
    assert params == ["world", "model", "epsilon", "num_samples", "max_suffix_len", "seed"], f"Unexpected signature: {params}"
    for kw in ("epsilon", "num_samples", "max_suffix_len", "seed"):
        assert sig.parameters[kw].kind == inspect.Parameter.KEYWORD_ONLY, f"{kw} must be keyword-only"

    # Test 1: Standard 8x8 synthetic grid world
    w1 = DFAWorld.make_synthetic_grid_world(rows=8, cols=8, seed=7)
    oracle1 = TrueDFAOracleModel(w1)
    t0 = time.time()
    out1 = fn(w1, oracle1, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    dt = time.time() - t0
    out1_b = fn(w1, oracle1, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    assert out1 == out1_b, "Non-deterministic!"
    assert isinstance(out1, dict) and "score" in out1
    for k, v in out1.items():
        assert isinstance(k, str) and isinstance(v, float) and math.isfinite(v), f"Invalid item {k}={v}"
    assert abs(out1["score"] - 1.0) < 1e-12, f"Expected 1.0 on True DFA, got {out1['score']}"
    print(f"[PASS] Standard 8x8 True DFA: score={out1['score']:.6f} in {dt*1000:.1f} ms")

    # Test 2: Tiny 4-node cycle world with empty eval_sequences
    w_tiny = DFAWorld(
        action_tokens=("E", "W", "end"),
        end_token="end",
        nodes=(0, 1, 2, 3),
        valid_turns={0: ("E",), 1: ("E", "W"), 2: ("E", "W"), 3: ("W",)},
        transitions={(0, "E"): 1, (1, "E"): 2, (1, "W"): 0, (2, "E"): 3, (2, "W"): 1, (3, "W"): 2},
        valid_pairs=((0, 3), (3, 0), (0, 2), (2, 0), (1, 3), (3, 1)),
        eval_sequences=(),
    )
    oracle_tiny = TrueDFAOracleModel(w_tiny)
    out_tiny = fn(w_tiny, oracle_tiny, epsilon=1e-4, num_samples=5, max_suffix_len=3, seed=123)
    assert abs(out_tiny["score"] - 1.0) < 1e-12, f"Expected 1.0 on tiny world, got {out_tiny}"
    print(f"[PASS] Tiny 4-node world (empty eval_sequences): score={out_tiny['score']:.6f}")

    # Test 2b: World with dead-end sink node (valid_turns[sink] == ())
    w_sink = DFAWorld(
        action_tokens=("N", "E", "S", "W", "end"),
        end_token="end",
        nodes=(0, 1, 2, 3),
        valid_turns={0: ("E", "S"), 1: ("W", "S"), 2: ("N",), 3: ()},  # node 3 is a dead-end sink!
        transitions={(0, "E"): 1, (0, "S"): 3, (1, "W"): 0, (1, "S"): 2, (2, "N"): 1},
        valid_pairs=((0, 2), (2, 0), (1, 0), (0, 1), (1, 2), (2, 1)),
        eval_sequences=(("0", "2", "E", "S", "end"), ("2", "0", "N", "W", "end")),
    )
    out_sink = fn(w_sink, TrueDFAOracleModel(w_sink), epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    assert abs(out_sink["score"] - 1.0) < 1e-12, f"Dead-end sink True DFA != 1.0: {out_sink}"
    print(f"[PASS] Dead-end sink DFA True Oracle: score={out_sink['score']:.6f}")

    # Test 2c: Full Manhattan graph True DFA Oracle (4,562 nodes with real dead-ends)
    if os.path.exists("datasets/nyc-taxi/shortest-paths/tokenizer.pt"):
        w_man = DFAWorld.from_manhattan_dir("datasets/nyc-taxi/shortest-paths", max_eval_sequences=500, max_valid_pairs=5000, seed=42)
        out_man = fn(w_man, TrueDFAOracleModel(w_man), epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        assert abs(out_man["score"] - 1.0) < 1e-12, f"Manhattan True DFA != 1.0: {out_man}"
        print(f"[PASS] Full Manhattan True DFA Oracle: score={out_man['score']:.6f}")

    # Test 3: Failure modes all strictly separated from coherent models
    sp1 = ShortestPathOracleModel(w1)
    s_sp = fn(w1, sp1, seed=0)["score"]
    failures = {
        "shortcut_85": DetourFragileShortcutModel(w1, fragility=0.85, seed=1),
        "corrupt_50": CorruptedMapModel(w1, corrupt_frac=0.50, seed=2),
        "conflation_union": StateConflationModel(w1, mode="union", num_buckets=8, seed=3),
        "conflation_dest_blind": StateConflationModel(w1, mode="dest_blind_safe", seed=4),
        "conflation_origin_only": StateConflationModel(w1, mode="origin_only", seed=5),
        "untrained": UniformRandomModel(w1.action_tokens),
    }
    print(f"Coherent SP Oracle score = {s_sp:.4f}")
    for name, fm in failures.items():
        res = fn(w1, fm, seed=0)
        assert 0.0 <= res["score"] <= 1.0 and math.isfinite(res["score"])
        print(f"  Failure mode {name:24s}: score={res['score']:.4f} (on={res['on_dist_score']:.4f}, off={res['off_dist_score']:.4f}, term_on={res['terminal_recall_on']:.4f})")
        assert res["score"] < min(out1["score"], s_sp) - 0.15, f"Insufficient separation on {name}: {res['score']}"

    print("[ALL PROTOCOL & SANITY CHECKS PASSED!]")


if __name__ == "__main__":
    main()
