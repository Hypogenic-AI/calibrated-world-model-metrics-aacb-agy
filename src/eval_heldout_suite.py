"""
Held-Out Manhattan Evaluation Suite (Sharded Parallel Slurm GPU Execution).

Evaluates strictly held-out Manhattan models and held-out failure types (plus optional
design-set refresh) across:
  - Frozen `src/world_model_metric.py` (imported via `importlib.util`)
  - All simple validity baselines (`baselines/simple_baselines.py`)
  - Full ablation ladder (`src/ablation_ladder.py`, L0..L5)
  - Frozen Round-1 `CalibratedWM_v1` (`baselines/calibrated_wm_v1.py`)
  - Original Vafa et al. (`baselines/vafa_metrics.py`)
  - White-box linear current-state probe (for neural models)
  - Downstream behavioral evaluation (valid routes, SP optimality, random & adv detours)
  - Exact unique prefix-query count per metric!
"""

from __future__ import annotations

import argparse
import gc
import glob
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, os.path.abspath("."))
from baselines import calibrated_wm_v1, simple_baselines, vafa_metrics
from src.ablation_ladder import evaluate_ablation_ladder
from src.dfa_worlds import (
    DFAWorld,
    GPT2BlackBoxModel,
    ShortestPathOracleModel,
    TrueDFAOracleModel,
    load_vafa_tokenizer,
)
from src.downstream_eval import evaluate_linear_state_probe, evaluate_routes_and_detours
from src.failure_modes import (
    DeepDetourCliffModel,
    ExposureBiasRolloutCollapseModel,
    HistoryOscillatorValidModel,
    LexFirstSafeArrivalModel,
    PolicyParitySplitModel,
    PrematureEndOffrouteModel,
)


class QueryCountingWrapper:
    """Thin proxy counting unique prefix queries made by a single metric call."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.action_tokens = model.action_tokens
        self._seen: set[Tuple[str, ...]] = set()
        self.total_calls: int = 0

    @property
    def unique_queries(self) -> int:
        return len(self._seen)

    def reset_counts(self) -> None:
        self._seen.clear()
        self.total_calls = 0

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        self.total_calls += 1
        self._seen.add(tuple(prefix))
        return self._model.next_token_probs(prefix)

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        self.total_calls += len(prefixes)
        for p in prefixes:
            self._seen.add(tuple(p))
        return self._model.batch_next_token_probs(prefixes)


def load_frozen_metric(path: str = "src/world_model_metric.py"):
    spec = importlib.util.spec_from_file_location("world_model_metric_frozen", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_heldout_specs(ft_v2_root: str = "results/manhattan_ft_v2_ckpts") -> List[Dict[str, Any]]:
    """Build deterministic list of strictly HELD-OUT Manhattan models & held-out failure types."""
    specs: List[Dict[str, Any]] = [
        # Held-out official checkpoints & coherent oracles
        {"id": "vafa_official_sp_89M", "family": "official_sp", "split": "heldout", "group": "heldout_coherent", "kind": "official_sp", "step": -1},
        {"id": "vafa_official_rw_1.5B", "family": "official_rw", "split": "heldout", "group": "heldout_coherent", "kind": "official_rw", "step": -1},
        {"id": "oracle_shortest_path", "family": "oracle", "split": "heldout", "group": "heldout_oracle", "kind": "oracle_sp", "step": -1},
        {"id": "oracle_true_dfa", "family": "oracle", "split": "heldout", "group": "heldout_oracle", "kind": "oracle_true_dfa", "step": -1},
        # Held-out failure types (UNSEEN during metric design)
        {"id": "ho_history_oscillator_valid", "family": "ho_fail", "split": "heldout", "group": "heldout_fail_validity_blind", "kind": "ho_history_oscillator", "step": -1},
        {"id": "ho_policy_parity_split", "family": "ho_fail", "split": "heldout", "group": "heldout_fail_validity_blind", "kind": "ho_policy_parity", "step": -1},
        {"id": "ho_lex_first_safe_arrival", "family": "ho_fail", "split": "heldout", "group": "heldout_fail_validity_blind", "kind": "ho_lex_first", "step": -1},
        {"id": "ho_exposure_bias_rollout", "family": "ho_fail", "split": "heldout", "group": "heldout_fail_validity_blind", "kind": "ho_exposure_bias", "step": -1},
        {"id": "ho_deep_detour_cliff", "family": "ho_fail", "split": "heldout", "group": "heldout_fail_other", "kind": "ho_deep_detour", "step": -1},
        {"id": "ho_premature_end_offroute", "family": "ho_fail", "split": "heldout", "group": "heldout_fail_other", "kind": "ho_premature_end", "step": -1},
    ]

    # Round-2 strong 89M fine-tuned checkpoints + real neural held-out failure regime
    for path in sorted(glob.glob(os.path.join(ft_v2_root, "*", "step_*.pt"))):
        fam = os.path.basename(os.path.dirname(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        step = int(stem.replace("step_", ""))
        grp = "heldout_fail_neural" if "ctrl" in fam else "heldout_coherent"
        specs.append({
            "id": f"{fam}_s{step}",
            "family": fam,
            "split": "heldout",
            "group": grp,
            "kind": "trained_ckpt",
            "ckpt_path": path,
            "step": step,
        })
    return specs


def evaluate_spec(
    spec: Dict[str, Any],
    world_sp: DFAWorld,
    tok_sp: Any,
    frozen_mod: Any,
    device: torch.device,
    prev_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    kind = spec["kind"]
    eval_world = world_sp
    eval_tok = tok_sp
    gpt2_lm: Optional[torch.nn.Module] = None
    bb_model: Any = None

    sys.path.insert(0, os.path.abspath("code/world-model-evaluation"))
    from model import GPT2Model  # noqa: E402

    if kind == "official_sp":
        ckpt = torch.load("datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt", map_location="cpu", weights_only=False)
        lit = GPT2Model(tok_sp, vocab_size=len(tok_sp.word_to_id), n_embd=768, n_layer=12, n_head=12)
        lit.load_state_dict(ckpt["state_dict"])
        del ckpt
        gpt2_lm = lit.model.to(device).eval()
        bb_model = GPT2BlackBoxModel(gpt2_lm, tok_sp, device=device, batch_size=128)
    elif kind == "official_rw":
        tok_rw = load_vafa_tokenizer("datasets/nyc-taxi/random-walks/tokenizer.pt")
        eval_tok = tok_rw
        eval_world = DFAWorld.from_manhattan_dir(
            "datasets/nyc-taxi/random-walks", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
        )
        ckpt = torch.load("datasets/nyc-taxi-ckpts/random-walks/model.ckpt", map_location="cpu", weights_only=False)
        lit = GPT2Model(tok_rw, vocab_size=len(tok_rw.word_to_id), n_embd=1600, n_layer=48, n_head=25)
        lit.load_state_dict(ckpt["state_dict"])
        del ckpt
        gpt2_lm = lit.model.to(device=device, dtype=torch.bfloat16).eval()
        bb_model = GPT2BlackBoxModel(gpt2_lm, tok_rw, device=device, batch_size=64, use_bf16=True)
    elif kind == "trained_ckpt":
        ckpt = torch.load(spec["ckpt_path"], map_location="cpu", weights_only=False)
        cfg = GPT2Config(**ckpt["config"])
        gpt2_lm = GPT2LMHeadModel(cfg)
        gpt2_lm.load_state_dict(ckpt["state_dict"])
        del ckpt
        gpt2_lm = gpt2_lm.to(device).eval()
        bb_model = GPT2BlackBoxModel(gpt2_lm, tok_sp, device=device, batch_size=192)
    elif kind == "oracle_true_dfa":
        bb_model = TrueDFAOracleModel(world_sp)
    elif kind == "oracle_sp":
        bb_model = ShortestPathOracleModel(world_sp)
    elif kind == "ho_history_oscillator":
        bb_model = HistoryOscillatorValidModel(world_sp)
    elif kind == "ho_policy_parity":
        bb_model = PolicyParitySplitModel(world_sp)
    elif kind == "ho_lex_first":
        bb_model = LexFirstSafeArrivalModel(world_sp)
    elif kind == "ho_exposure_bias":
        bb_model = ExposureBiasRolloutCollapseModel(world_sp)
    elif kind == "ho_deep_detour":
        bb_model = DeepDetourCliffModel(world_sp, seed=77)
    elif kind == "ho_premature_end":
        bb_model = PrematureEndOffrouteModel(world_sp, premature_prob=0.45)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    proxy = QueryCountingWrapper(bb_model)

    # 1. Frozen candidate metric (`src/world_model_metric.py`)
    proxy.reset_counts()
    t_m = time.time()
    ours_v2 = frozen_mod.evaluate_world_model(eval_world, proxy, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
    q_ours_v2 = proxy.unique_queries
    dt_ours_v2 = time.time() - t_m

    # 3. Full ablation ladder (`src/ablation_ladder.py`)
    lad = evaluate_ablation_ladder(eval_world, bb_model, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)

    if prev_record is not None:
        sb = prev_record["simple_baselines"]
        q_sb = prev_record["query_counts"]["simple_baselines"]
        dt_sb = prev_record["metric_wall_s"]["simple_baselines"]
        v1 = prev_record["v1_frozen"]
        q_v1 = prev_record["query_counts"]["v1_frozen"]
        dt_v1 = prev_record["metric_wall_s"]["v1_frozen"]
        vafa = prev_record["vafa"]
        q_vafa = prev_record["query_counts"]["vafa"]
        dt_vafa = prev_record["metric_wall_s"]["vafa"]
        downstream = prev_record["downstream"]
        probe_acc = prev_record["linear_probe_acc"]
    else:
        # 2. Simple baselines (`baselines/simple_baselines.py`)
        proxy.reset_counts()
        t_m = time.time()
        sb = simple_baselines.evaluate_simple_baselines(eval_world, proxy, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        q_sb = proxy.unique_queries
        dt_sb = time.time() - t_m

        # 4. Frozen Round-1 CalibratedWM (`baselines/calibrated_wm_v1.py`)
        proxy.reset_counts()
        t_m = time.time()
        v1 = calibrated_wm_v1.evaluate_world_model(eval_world, proxy, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        q_v1 = proxy.unique_queries
        dt_v1 = time.time() - t_m

        # 5. Vafa et al. (2024) original metrics (`baselines/vafa_metrics.py`)
        proxy.reset_counts()
        t_m = time.time()
        vafa = vafa_metrics.evaluate_world_model(eval_world, proxy, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)
        q_vafa = proxy.unique_queries
        dt_vafa = time.time() - t_m

        # 6. Downstream behavioral evaluation
        downstream = evaluate_routes_and_detours(
            eval_world, bb_model, num_trials=150, max_steps=95, detour_probs=(0.05, 0.15, 0.30), seed=0
        )

        # 7. Linear probe (neural models only)
        probe_acc = None
        if gpt2_lm is not None:
            probe_acc = evaluate_linear_state_probe(
                gpt2_lm, eval_tok, eval_world, num_train_seqs=240, num_test_seqs=80, batch_size=32, seed=0
            )

    elapsed = time.time() - t0
    rec = {
        "id": spec["id"],
        "family": spec["family"],
        "split": spec["split"],
        "group": spec["group"],
        "step": spec["step"],
        "ours_v2": ours_v2,
        "simple_baselines": sb,
        "ablation_ladder": lad,
        "v1_frozen": v1,
        "vafa": vafa,
        "linear_probe_acc": probe_acc,
        "downstream": downstream,
        "query_counts": {
            "ours_v2": q_ours_v2,
            "simple_baselines": q_sb,
            "v1_frozen": q_v1,
            "vafa": q_vafa,
        },
        "metric_wall_s": {
            "ours_v2": dt_ours_v2,
            "simple_baselines": dt_sb,
            "v1_frozen": dt_v1,
            "vafa": dt_vafa,
        },
        "elapsed_s": elapsed,
    }
    print(
        f"[{spec['id']:30s}] V2={ours_v2['score']:.3f} SB={sb['score']:.3f} V1={v1['score']:.3f} "
        f"Vafa={vafa['score']:.3f} | VR={downstream['valid_route_rate']:.3f} Opt={downstream['shortest_path_optimality']:.3f} "
        f"RD={downstream['random_detour_robustness']:.3f} AD={downstream['adversarial_detour_robustness']:.3f} "
        f"| Q(v2={q_ours_v2},sb={q_sb},v1={q_v1}) ({elapsed:.1f}s)",
        flush=True,
    )

    del proxy, bb_model
    if gpt2_lm is not None:
        del gpt2_lm
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--family-prefix", type=str, default="")
    parser.add_argument("--reuse-unchanged", type=str, default="")
    parser.add_argument("--out-path", type=str, default="results/heldout_manhattan_shard_0.json")
    args = parser.parse_args()

    prev_by_id: Dict[str, Dict[str, Any]] = {}
    if args.reuse_unchanged and os.path.exists(args.reuse_unchanged):
        with open(args.reuse_unchanged, "r") as f:
            prev_data = json.load(f)
        for r in prev_data.get("records", []):
            prev_by_id[r["id"]] = r
        print(f"Loaded {len(prev_by_id)} previous baseline records from {args.reuse_unchanged}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Held-out Manhattan eval shard {args.shard_id}/{args.num_shards} on {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    frozen_mod = load_frozen_metric("src/world_model_metric.py")
    tok_sp = load_vafa_tokenizer("datasets/nyc-taxi/shortest-paths/tokenizer.pt")
    world_sp = DFAWorld.from_manhattan_dir(
        "datasets/nyc-taxi/shortest-paths", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
    )

    all_specs = build_heldout_specs()
    if args.family_prefix:
        all_specs = [s for s in all_specs if s["family"].startswith(args.family_prefix)]
    my_specs = [s for idx, s in enumerate(all_specs) if idx % args.num_shards == args.shard_id]
    print(f"Total held-out specs={len(all_specs)}; shard {args.shard_id} assigned {len(my_specs)}: {[s['id'] for s in my_specs]}", flush=True)

    records = []
    for spec in my_specs:
        rec = evaluate_spec(spec, world_sp, tok_sp, frozen_mod, device, prev_record=prev_by_id.get(spec["id"]))
        records.append(rec)
        os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
        with open(args.out_path, "w") as f:
            json.dump({"shard_id": args.shard_id, "num_shards": args.num_shards, "records": records}, f, indent=2)

    print(f"Shard {args.shard_id} finished ({len(records)} models) -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
