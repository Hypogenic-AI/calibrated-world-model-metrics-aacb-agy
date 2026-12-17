"""
Hyperparameter Stability Sweeps on Real Manhattan Neural Transformers.

Supports `--model-idx` (0..4) for 5-GPU parallel Slurm array execution across:
  0: Official Vafa Shortest-Paths (89M)
  1: Official Vafa Random-Walks (1.5B)
  2: Newly trained Noisy Shortest Paths (`nsp_gamma` s6000)
  3: Newly trained SP+RW Mixture (`mix_sp50_rw50` s6000)
  4: Newly trained Corrupted Edges Control (`ctrl_corrupt_edges` s3000)

Sweeps:
  - epsilon in [1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
  - num_samples M in [5, 10, 20, 30, 50]
  - max_suffix_len H in [3, 5, 10, 20, 40]
  - discount gamma in [0.45, 0.55, 0.65, 0.75, 0.85]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, os.path.abspath("."))
from baselines import vafa_metrics
from src.dfa_worlds import DFAWorld, GPT2BlackBoxModel, load_vafa_tokenizer
from src.world_model_metric import evaluate_world_model, evaluate_world_model_with_config


SWEEP_ITEMS = [
    ("vafa_official_sp_89M", "official_sp"),
    ("vafa_official_rw_1.5B", "official_rw"),
    ("nsp_gamma_s6000", "results/manhattan_ckpts/nsp_gamma/step_06000.pt"),
    ("mix_sp50_rw50_s6000", "results/manhattan_ckpts/mix_sp50_rw50/step_06000.pt"),
    ("ctrl_corrupt_edges_s3000", "results/manhattan_ckpts/ctrl_corrupt_edges/step_03000.pt"),
    ("rw_manhattan_s6000", "results/manhattan_ckpts/rw_manhattan/step_06000.pt"),
]


def load_single_model(model_idx: int, device: torch.device):
    sys.path.insert(0, os.path.abspath("code/world-model-evaluation"))
    from model import GPT2Model  # noqa: E402

    name, source = SWEEP_ITEMS[model_idx]
    if source == "official_sp":
        tok_sp = load_vafa_tokenizer("datasets/nyc-taxi/shortest-paths/tokenizer.pt")
        world_sp = DFAWorld.from_manhattan_dir(
            "datasets/nyc-taxi/shortest-paths", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
        )
        ckpt = torch.load("datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt", map_location="cpu", weights_only=False)
        lit = GPT2Model(tok_sp, vocab_size=len(tok_sp.word_to_id), n_embd=768, n_layer=12, n_head=12)
        lit.load_state_dict(ckpt["state_dict"])
        del ckpt
        lm = lit.model.to(device).eval()
        return name, world_sp, GPT2BlackBoxModel(lm, tok_sp, device=device, batch_size=128)

    if source == "official_rw":
        tok_rw = load_vafa_tokenizer("datasets/nyc-taxi/random-walks/tokenizer.pt")
        world_rw = DFAWorld.from_manhattan_dir(
            "datasets/nyc-taxi/random-walks", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
        )
        ckpt = torch.load("datasets/nyc-taxi-ckpts/random-walks/model.ckpt", map_location="cpu", weights_only=False)
        lit = GPT2Model(tok_rw, vocab_size=len(tok_rw.word_to_id), n_embd=1600, n_layer=48, n_head=25)
        lit.load_state_dict(ckpt["state_dict"])
        del ckpt
        lm = lit.model.to(device=device, dtype=torch.bfloat16).eval()
        return name, world_rw, GPT2BlackBoxModel(lm, tok_rw, device=device, batch_size=64, use_bf16=True)

    tok_sp = load_vafa_tokenizer("datasets/nyc-taxi/shortest-paths/tokenizer.pt")
    world_sp = DFAWorld.from_manhattan_dir(
        "datasets/nyc-taxi/shortest-paths", max_eval_sequences=1200, max_valid_pairs=15000, seed=42
    )
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    cfg = GPT2Config(**ckpt["config"])
    lm = GPT2LMHeadModel(cfg)
    lm.load_state_dict(ckpt["state_dict"])
    del ckpt
    lm = lm.to(device).eval()
    return name, world_sp, GPT2BlackBoxModel(lm, tok_sp, device=device, batch_size=256)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-idx", type=int, required=True, choices=range(len(SWEEP_ITEMS)))
    parser.add_argument("--ours-only", action="store_true", help="Refresh only CalibratedWM (`ours`, `on_dist`, `off_dist`, `gamma`) reusing saved Vafa baseline sweeps.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Manhattan sweep task {args.model_idx} (ours_only={args.ours_only}) on {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    eps_grid = [1e-5, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
    m_grid = [5, 10, 20, 30, 50]
    h_grid = [3, 5, 10, 20, 40]
    gamma_grid = [0.40, 0.50, 0.60, 0.70, 0.80]

    out_path = f"results/manhattan_sweep_{args.model_idx}.json"
    existing_entry = None
    if args.ours_only and os.path.exists(out_path):
        with open(out_path, "r") as f:
            existing_entry = json.load(f).get("entry")
        print(f"Loaded existing Vafa sweep baselines from {out_path}", flush=True)

    t0 = time.time()
    name, world, bb = load_single_model(args.model_idx, device)
    print(f"--- Sweeping {name} ---", flush=True)
    entry = {"epsilon": [], "num_samples": [], "max_suffix_len": [], "gamma": []}

    # For 1.5B GPT-2 XL, Vafa's unbatched single-token sampling takes ~10s/trial; use 8 trials for Vafa
    # while running full exact CalibratedWM (batched, ~5s/call) on every sweep point.
    is_xl = (name == "vafa_official_rw_1.5B")
    vafa_c_trials = 8 if is_xl else 35
    vafa_d_trials = 8 if is_xl else 30

    def _run_vafa(eps: float, ns: int, h: int):
        c = vafa_metrics.compression_precision(
            world, bb, epsilon=eps, num_samples=ns, max_suffix_len=h, num_trials=vafa_c_trials, seed=0
        )
        dp, dr = vafa_metrics.distinction_precision_recall(
            world, bb, epsilon=eps, num_samples=ns, max_suffix_len=h, num_trials=vafa_d_trials, seed=0
        )
        return {"score": (c + dp + dr) / 3.0, "compression_precision": c, "distinction_precision": dp, "distinction_recall": dr}

    def _lookup_existing(pname: str, val: float):
        if not existing_entry or pname not in existing_entry:
            return None
        for pt in existing_entry[pname]:
            if abs(float(pt["val"]) - float(val)) <= 1e-12:
                return pt
        return None

    for eps in eps_grid:
        o = evaluate_world_model(world, bb, epsilon=eps, num_samples=20, max_suffix_len=20, seed=0)
        prev = _lookup_existing("epsilon", eps)
        if prev is not None:
            v_score, v_comp, v_drec = prev["vafa"], prev["vafa_comp"], prev.get("vafa_drec", 0.0)
        else:
            v = _run_vafa(eps, 20, 20)
            v_score, v_comp, v_drec = v["score"], v["compression_precision"], v["distinction_recall"]
        entry["epsilon"].append({
            "val": eps, "ours": o["score"], "on_dist": o["on_dist_score"], "off_dist": o["off_dist_score"],
            "vafa": v_score, "vafa_comp": v_comp, "vafa_drec": v_drec,
        })
        print(f"  eps={eps:g}: Ours={o['score']:.4f} | Vafa={v_score:.4f} (comp={v_comp:.4f}, drec={v_drec:.4f})", flush=True)

    for ns in m_grid:
        o = evaluate_world_model(world, bb, epsilon=0.01, num_samples=ns, max_suffix_len=20, seed=0)
        prev = _lookup_existing("num_samples", ns)
        if prev is not None:
            v_score, v_comp = prev["vafa"], prev["vafa_comp"]
        else:
            v = _run_vafa(0.01, ns, 20)
            v_score, v_comp = v["score"], v["compression_precision"]
        entry["num_samples"].append({
            "val": ns, "ours": o["score"], "on_dist": o["on_dist_score"], "off_dist": o["off_dist_score"],
            "vafa": v_score, "vafa_comp": v_comp,
        })
        print(f"  M={ns:2d}: Ours={o['score']:.4f} | Vafa={v_score:.4f} (comp={v_comp:.4f})", flush=True)

    for h in h_grid:
        o = evaluate_world_model(world, bb, epsilon=0.01, num_samples=20, max_suffix_len=h, seed=0)
        prev = _lookup_existing("max_suffix_len", h)
        if prev is not None:
            v_score, v_comp = prev["vafa"], prev["vafa_comp"]
        else:
            v = _run_vafa(0.01, 20, h)
            v_score, v_comp = v["score"], v["compression_precision"]
        entry["max_suffix_len"].append({
            "val": h, "ours": o["score"], "on_dist": o["on_dist_score"], "off_dist": o["off_dist_score"],
            "vafa": v_score, "vafa_comp": v_comp,
        })
        print(f"  H={h:2d}: Ours={o['score']:.4f} | Vafa={v_score:.4f} (comp={v_comp:.4f})", flush=True)

    for g in gamma_grid:
        o = evaluate_world_model_with_config(world, bb, epsilon=0.01, num_samples=20, max_suffix_len=20, seed=0, gamma=g)
        entry["gamma"].append({"val": g, "ours": o["score"], "on_dist": o["on_dist_score"], "off_dist": o["off_dist_score"]})

    for pname in ("epsilon", "num_samples", "max_suffix_len"):
        ostd = float(np.std([r["ours"] for r in entry[pname]]))
        vstd = float(np.std([r["vafa"] for r in entry[pname]]))
        cstd = float(np.std([r["vafa_comp"] for r in entry[pname]]))
        print(f"SUMMARY {name} {pname:15s}: Ours std={ostd:.5f} | Vafa comb std={vstd:.5f} | Vafa comp std={cstd:.5f}", flush=True)

    os.makedirs("results", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "model_name": name,
                "grids": {"epsilon": eps_grid, "num_samples": m_grid, "max_suffix_len": h_grid, "gamma": gamma_grid},
                "entry": entry,
                "elapsed_s": time.time() - t0,
            },
            f,
            indent=2,
        )
    print(f"Saved {out_path} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
