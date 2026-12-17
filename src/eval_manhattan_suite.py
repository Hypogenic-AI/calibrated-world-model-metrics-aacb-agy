"""
Full Manhattan NYC Taxi Calibration, Discrimination, and Gap-Decomposition Suite.

Supports sharded parallel execution across Slurm GPU array tasks (`--shard-id`,
`--num-shards`) so all ~31 Manhattan models (official Vafa 89M SP & 1.5B RW,
untrained GPT-2, newly trained multi-checkpoint GPT-2 models across 8 regimes,
exact oracles, and controlled failure-mode baselines) evaluate in minutes.

For every model, records:
  - Proposed CalibratedWM (full, on-dist, off-dist, detour gap, soundness,
    compression, distinction, soft_mn_score, invalid_mass, failure_rate_bound)
  - Vafa et al. (2024) baselines (compression_precision, distinction_precision,
    distinction_recall, combined)
  - Next-token top-1 validity
  - Linear current-state probe accuracy (for neural GPT-2 models)
  - Downstream behavioral performance (valid_route_rate, shortest_path_optimality,
    random_detour_robustness, adversarial_detour_robustness, impossible_street_rate)
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, os.path.abspath("."))
from baselines import vafa_metrics
from src.dfa_worlds import (
    CorruptedMapModel,
    DFAWorld,
    DetourFragileShortcutModel,
    GPT2BlackBoxModel,
    ShortestPathOracleModel,
    StateConflationModel,
    TrueDFAOracleModel,
    UniformRandomModel,
    load_vafa_tokenizer,
)
from src.downstream_eval import (
    evaluate_linear_state_probe,
    evaluate_next_token_validity,
    evaluate_routes_and_detours,
)
from src.world_model_metric import evaluate_world_model


def build_model_specs(ckpt_root: str = "results/manhattan_ckpts", mode: str = "all") -> List[Dict[str, Any]]:
    """Enumerate the complete Manhattan model & checkpoint suite deterministically."""
    base_specs: List[Dict[str, Any]] = [
        # 1. Official Vafa et al. (2024) pretrained checkpoints + untrained baseline
        {
            "id": "vafa_official_sp_89M",
            "family": "official_sp",
            "group": "trained_sp",
            "kind": "official_sp",
            "step": -1,
        },
        {
            "id": "vafa_official_rw_1.5B",
            "family": "official_rw",
            "group": "coherent_trained",
            "kind": "official_rw",
            "step": -1,
        },
        {
            "id": "untrained_gpt2_89M",
            "family": "untrained",
            "group": "incoherent_untrained",
            "kind": "untrained_gpt2",
            "step": 0,
        },
        # 2. Exact Oracles & Controlled Diagnostic Failure Models on Manhattan
        {
            "id": "oracle_true_dfa",
            "family": "oracle",
            "group": "oracle_coherent",
            "kind": "oracle_true_dfa",
            "step": -1,
        },
        {
            "id": "oracle_shortest_path",
            "family": "oracle",
            "group": "oracle_coherent",
            "kind": "oracle_sp",
            "step": -1,
        },
        {
            "id": "diag_shortcut_fragile",
            "family": "diagnostic",
            "group": "incoherent_shortcut",
            "kind": "diag_shortcut",
            "step": -1,
        },
        {
            "id": "diag_corrupt_map_50",
            "family": "diagnostic",
            "group": "incoherent_corrupt",
            "kind": "diag_corrupt",
            "step": -1,
        },
        {
            "id": "diag_conflation_union",
            "family": "diagnostic",
            "group": "incoherent_conflation",
            "kind": "diag_conflation_union",
            "step": -1,
        },
        {
            "id": "diag_conflation_dest_blind",
            "family": "diagnostic",
            "group": "incoherent_conflation",
            "kind": "diag_conflation_dest_blind",
            "step": -1,
        },
        {
            "id": "diag_conflation_origin_only",
            "family": "diagnostic",
            "group": "incoherent_conflation",
            "kind": "diag_conflation_origin_only",
            "step": -1,
        },
    ]

    # 3. Newly trained Manhattan GPT-2 checkpoints across all 8 regimes
    regime_group_map = {
        "sp_full": "trained_sp",
        "sp_small_data": "trained_sp_small",
        "nsp_gamma": "coherent_trained",
        "rw_manhattan": "coherent_trained",
        "mix_sp50_rw50": "coherent_trained",
        "sp_tiny_cap": "trained_sp_tiny",
        "ctrl_relabeled": "incoherent_relabeled",
        "ctrl_corrupt_edges": "incoherent_corrupt",
        "ft89m_mix_sp_rw": "coherent_trained",
        "ft89m_nsp": "coherent_trained",
        "ft89m_rw": "coherent_trained",
        "ft89m_corrupt15": "incoherent_corrupt",
    }
    trained_specs: List[Dict[str, Any]] = []
    ckpt_paths = sorted(glob.glob(os.path.join(ckpt_root, "*", "step_*.pt")))
    for path in ckpt_paths:
        regime = os.path.basename(os.path.dirname(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        step = int(stem.replace("step_", ""))
        trained_specs.append(
            {
                "id": f"{regime}_s{step}",
                "family": regime,
                "group": regime_group_map.get(regime, "trained_other"),
                "kind": "trained_ckpt",
                "ckpt_path": path,
                "step": step,
            }
        )
    if mode == "base":
        return base_specs
    if mode == "trained":
        return trained_specs
    return base_specs + trained_specs


def evaluate_single_spec(
    spec: Dict[str, Any],
    world_sp: DFAWorld,
    tok_sp: Any,
    device: torch.device,
    existing_rec: Optional[Dict[str, Any]] = None,
    ours_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    kind = spec["kind"]
    eval_world = world_sp
    gpt2_lm: Optional[torch.nn.Module] = None
    eval_tok = tok_sp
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
        # Match official RW checkpoint with its split-specific tokenizer & graph
        tok_rw = load_vafa_tokenizer("datasets/nyc-taxi/random-walks/tokenizer.pt")
        eval_tok = tok_rw
        eval_world = DFAWorld.from_manhattan_dir(
            "datasets/nyc-taxi/random-walks", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
        )
        ckpt = torch.load("datasets/nyc-taxi-ckpts/random-walks/model.ckpt", map_location="cpu", weights_only=False)
        lit = GPT2Model(tok_rw, vocab_size=len(tok_rw.word_to_id), n_embd=1600, n_layer=48, n_head=25)
        lit.load_state_dict(ckpt["state_dict"])
        del ckpt
        # Cast 1.5B weights to bf16 so it uses ~3.1 GB VRAM and runs fast on any GPU
        gpt2_lm = lit.model.to(device=device, dtype=torch.bfloat16).eval()
        bb_model = GPT2BlackBoxModel(gpt2_lm, tok_rw, device=device, batch_size=64, use_bf16=True)

    elif kind == "untrained_gpt2":
        torch.manual_seed(42)
        lit = GPT2Model(tok_sp, vocab_size=len(tok_sp.word_to_id), n_embd=768, n_layer=12, n_head=12)
        gpt2_lm = lit.model.to(device).eval()
        bb_model = GPT2BlackBoxModel(gpt2_lm, tok_sp, device=device, batch_size=128)

    elif kind == "trained_ckpt":
        ckpt = torch.load(spec["ckpt_path"], map_location="cpu", weights_only=False)
        cfg = GPT2Config(**ckpt["config"])
        gpt2_lm = GPT2LMHeadModel(cfg)
        gpt2_lm.load_state_dict(ckpt["state_dict"])
        del ckpt
        gpt2_lm = gpt2_lm.to(device).eval()
        bb_model = GPT2BlackBoxModel(gpt2_lm, tok_sp, device=device, batch_size=256)

    elif kind == "oracle_true_dfa":
        bb_model = TrueDFAOracleModel(world_sp)
    elif kind == "oracle_sp":
        bb_model = ShortestPathOracleModel(world_sp)
    elif kind == "diag_shortcut":
        bb_model = DetourFragileShortcutModel(world_sp, fragility=0.85, seed=11)
    elif kind == "diag_corrupt":
        bb_model = CorruptedMapModel(world_sp, corrupt_frac=0.50, seed=12)
    elif kind == "diag_conflation_union":
        bb_model = StateConflationModel(world_sp, mode="union", num_buckets=16, seed=13)
    elif kind == "diag_conflation_dest_blind":
        bb_model = StateConflationModel(world_sp, mode="dest_blind_safe", seed=14)
    elif kind == "diag_conflation_origin_only":
        bb_model = StateConflationModel(world_sp, mode="origin_only", seed=15)
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    # 1. Proposed CalibratedWM (and Direction 1/2 components)
    ours = evaluate_world_model(eval_world, bb_model, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)

    if ours_only and existing_rec is not None:
        vafa = existing_rec["vafa"]
        nt_val = existing_rec["next_token_validity"]
        downstream = existing_rec["downstream"]
        probe_acc = existing_rec["linear_probe_acc"]
    else:
        # 2. Vafa et al. (2024) Baseline Metrics
        vafa = vafa_metrics.evaluate_world_model(eval_world, bb_model, epsilon=0.01, num_samples=30, max_suffix_len=20, seed=0)

        # 3. Next-token validity baseline
        nt_val = evaluate_next_token_validity(eval_world, bb_model, num_sequences=120, seed=0)

        # 4. Downstream routes & random/adversarial detours
        downstream = evaluate_routes_and_detours(
            eval_world, bb_model, num_trials=120, max_steps=95, detour_probs=(0.05, 0.15, 0.30), seed=0
        )

        # 5. Linear current-state probe (for neural GPT-2 models)
        probe_acc = None
        if gpt2_lm is not None:
            probe_acc = evaluate_linear_state_probe(
                gpt2_lm, eval_tok, eval_world, num_train_seqs=240, num_test_seqs=80, batch_size=32, seed=0
            )

    elapsed = time.time() - t0
    rec = {
        "id": spec["id"],
        "family": spec["family"],
        "group": spec["group"],
        "step": spec["step"],
        "ours": ours,
        "vafa": vafa,
        "next_token_validity": nt_val,
        "linear_probe_acc": probe_acc,
        "downstream": downstream,
        "elapsed_s": elapsed,
    }
    print(
        f"[{spec['id']:28s}] Ours={ours['score']:.3f} (on={ours['on_dist_score']:.3f}, off={ours['off_dist_score']:.3f}) "
        f"| Vafa={vafa['score']:.3f} (comp={vafa['compression_precision']:.3f}) "
        f"| NT={nt_val:.3f} | Probe={probe_acc if probe_acc is not None else -1:.3f} "
        f"| VR={downstream['valid_route_rate']:.3f} Opt={downstream['shortest_path_optimality']:.3f} "
        f"RDet={downstream['random_detour_robustness']:.3f} ADet={downstream['adversarial_detour_robustness']:.3f} "
        f"({elapsed:.1f}s)",
        flush=True,
    )

    # Free GPU VRAM cleanly before next model
    del bb_model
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
    parser.add_argument("--mode", type=str, default="all", choices=["all", "base", "trained"])
    parser.add_argument("--ckpt-root", type=str, default="results/manhattan_ckpts")
    parser.add_argument("--out-path", type=str, default="results/manhattan_eval_shard_0.json")
    parser.add_argument("--ours-only", action="store_true", help="Refresh only CalibratedWM (`ours`) while reusing existing baselines and downstream results.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Manhattan evaluation shard {args.shard_id}/{args.num_shards} (mode={args.mode}, ours_only={args.ours_only}) on {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if args.ours_only and os.path.exists(args.out_path):
        with open(args.out_path, "r") as f:
            existing_data = json.load(f)
            for r in existing_data.get("records", []):
                existing_by_id[r["id"]] = r
        print(f"Loaded {len(existing_by_id)} existing records from {args.out_path} for --ours-only refresh.", flush=True)

    tok_sp = load_vafa_tokenizer("datasets/nyc-taxi/shortest-paths/tokenizer.pt")
    world_sp = DFAWorld.from_manhattan_dir(
        "datasets/nyc-taxi/shortest-paths", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
    )

    all_specs = build_model_specs(args.ckpt_root, mode=args.mode)
    my_specs = [s for idx, s in enumerate(all_specs) if idx % args.num_shards == args.shard_id]
    print(f"Total specs={len(all_specs)}; assigned to shard {args.shard_id}: {[s['id'] for s in my_specs]}", flush=True)

    records = []
    for spec in my_specs:
        rec = evaluate_single_spec(
            spec,
            world_sp,
            tok_sp,
            device,
            existing_rec=existing_by_id.get(spec["id"]),
            ours_only=args.ours_only,
        )
        records.append(rec)
        # Incremental checkpoint save
        os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
        with open(args.out_path, "w") as f:
            json.dump({"shard_id": args.shard_id, "num_shards": args.num_shards, "records": records}, f, indent=2)

    print(f"Shard {args.shard_id} finished ({len(records)} models) -> {args.out_path}", flush=True)


if __name__ == "__main__":
    main()
