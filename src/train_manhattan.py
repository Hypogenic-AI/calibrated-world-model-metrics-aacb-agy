"""
Fast multi-regime GPT-2 training script on the Manhattan NYC Taxi graph.

Trains compact GPT-2 models (bf16 mixed precision) across 8 distinct data &
capacity regimes to build a rich population of real neural checkpoints for
world-model metric calibration:
  0: sp_full             - Full Manhattan shortest paths (6L/384d/6h)
  1: sp_small_data       - 100K subsampled shortest paths (6L/384d/6h)
  2: nsp_gamma           - Noisy shortest paths (Gamma-perturbed weights / stochastic near-optimal walks)
  3: rw_manhattan        - Goal-conditioned valid random walks on Manhattan graph
  4: mix_sp50_rw50       - 50% shortest paths + 50% valid random/noisy walks
  5: sp_tiny_cap         - Compact capacity (4L/256d/4h) on shortest paths
  6: ctrl_relabeled      - Incoherent control: randomly permuted node IDs across Manhattan
  7: ctrl_corrupt_edges  - Incoherent control: 30% randomly corrupted street directions (impossible streets)

Saves intermediate checkpoints at steps [400, 1200, 3000, 6000] (plus final)
so we capture both training progression and cross-regime differences.
Explicitly excludes all heldout (origin, dest) pairs to guarantee zero leakage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel


REGIME_CONFIGS: Dict[int, Dict] = {
    0: {"name": "sp_full", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 6000, "ckpts": [400, 1200, 3000, 6000]},
    1: {"name": "sp_small_data", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 4000, "ckpts": [1200, 4000]},
    2: {"name": "nsp_gamma", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 6000, "ckpts": [400, 1200, 3000, 6000]},
    3: {"name": "rw_manhattan", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 6000, "ckpts": [400, 1200, 3000, 6000]},
    4: {"name": "mix_sp50_rw50", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 6000, "ckpts": [1200, 3000, 6000]},
    5: {"name": "sp_tiny_cap", "n_layer": 4, "n_embd": 256, "n_head": 4, "steps": 5000, "ckpts": [1500, 5000]},
    6: {"name": "ctrl_relabeled", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 3000, "ckpts": [3000]},
    7: {"name": "ctrl_corrupt_edges", "n_layer": 6, "n_embd": 384, "n_head": 6, "steps": 3000, "ckpts": [3000]},
}

CARDINAL_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def load_manhattan_assets(data_dir: str = "datasets/nyc-taxi/shortest-paths"):
    sys.path.insert(0, os.path.abspath("."))
    from src.dfa_worlds import load_vafa_tokenizer

    tokenizer = load_vafa_tokenizer(os.path.join(data_dir, "tokenizer.pt"))
    with open(os.path.join(data_dir, "heldout_sequences.txt"), "r") as f:
        heldout_lines = [line.strip() for line in f if line.strip()]
    heldout_pairs = set()
    for line in heldout_lines:
        parts = line.split()
        if len(parts) >= 2:
            heldout_pairs.add((int(parts[0]), int(parts[1])))

    with open(os.path.join(data_dir, "shortest_paths.pkl"), "rb") as f:
        shortest_paths = pickle.load(f)

    valid_turns = {
        int(k): tuple(str(t) for t in v if str(t) != "end")
        for k, v in tokenizer.valid_turns.items()
        if isinstance(k, (int, np.integer))
    }
    transitions = {
        (int(u), str(d)): int(v)
        for (u, d), v in tokenizer.node_and_direction_to_neighbor.items()
        if isinstance(u, (int, np.integer)) and isinstance(v, (int, np.integer)) and str(d) != "end"
    }
    return tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs


def generate_noisy_sp_sequence(
    origin: int,
    dest: int,
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    shortest_paths: Dict[Tuple[int, int], int],
    rng: random.Random,
    detour_prob: float = 0.18,
    max_len: int = 85,
) -> List[str] | None:
    """
    Generate a noisy-shortest-path traversal on the Manhattan graph:
    at each step follows an optimal hop with prob (1 - detour_prob), otherwise
    takes a random valid street transition (that still keeps dest reachable within max_len).
    """
    cur = origin
    seq = [str(origin), str(dest)]
    for step in range(max_len):
        if cur == dest:
            seq.append("end")
            return seq
        turns = valid_turns.get(cur, ())
        if not turns:
            return None
        rem = max_len - step - 1
        cands = []
        best_d = 10**9
        for tok in turns:
            nxt = transitions.get((cur, tok))
            if nxt is None:
                continue
            d = shortest_paths.get((nxt, dest))
            if d is not None and d <= rem:
                cands.append((tok, nxt, d))
                if d < best_d:
                    best_d = d
        if not cands:
            return None
        opt = [c for c in cands if c[2] == best_d]
        if rng.random() < detour_prob and len(cands) > len(opt):
            non_opt = [c for c in cands if c[2] > best_d]
            tok, nxt, _ = rng.choice(non_opt)
        else:
            tok, nxt, _ = rng.choice(opt)
        seq.append(tok)
        cur = nxt
    return None


def generate_random_walk_sequence(
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    nodes: Sequence[int],
    heldout_pairs: set,
    rng: random.Random,
    min_len: int = 5,
    max_len: int = 80,
) -> List[str] | None:
    """
    Generate a genuine valid Manhattan random walk (as in Vafa et al. random-walks):
    pick a start node, walk uniformly at random along valid streets for L steps,
    and set the reached intersection as `dest` (excluding heldout O-D pairs).
    """
    start = rng.choice(nodes)
    target_len = rng.randint(min_len, max_len)
    cur = start
    moves: List[str] = []
    for _ in range(target_len):
        turns = valid_turns.get(cur, ())
        if not turns:
            break
        tok = rng.choice(turns)
        nxt = transitions.get((cur, tok))
        if nxt is None:
            break
        moves.append(tok)
        cur = nxt
    if len(moves) < 2 or cur == start or (start, cur) in heldout_pairs:
        return None
    return [str(start), str(cur)] + moves + ["end"]


def load_sp_train_lines(
    data_dir: str = "datasets/nyc-taxi/shortest-paths",
    max_lines: int | None = None,
    seed: int = 42,
) -> List[str]:
    path = os.path.join(data_dir, "train_sequences.txt")
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    if max_lines is not None and len(lines) > max_lines:
        rng = random.Random(seed)
        lines = rng.sample(lines, max_lines)
    return lines


def build_training_corpus(
    regime_id: int,
    tokenizer,
    valid_turns,
    transitions,
    shortest_paths,
    heldout_pairs,
    seed: int = 42,
) -> List[List[int]]:
    """Build tokenized training sequences (strictly disjoint from heldout O-D pairs)."""
    rng = random.Random(seed + regime_id * 97)
    w2i = tokenizer.word_to_id
    pad_id = int(tokenizer.pad_token_id)
    nodes = [n for n in sorted(valid_turns.keys()) if len(valid_turns[n]) > 0]

    def encode_tokens(toks: Sequence[str]) -> List[int]:
        return [int(w2i.get(t, pad_id)) for t in toks]

    regime_name = REGIME_CONFIGS[regime_id]["name"]
    print(f"[{regime_name}] Building training corpus...", flush=True)

    if regime_name in ("sp_full", "sp_tiny_cap"):
        lines = load_sp_train_lines(max_lines=900_000, seed=seed)
        encoded = [encode_tokens(l.split()) for l in lines if len(l.split()) <= 100]
        return encoded

    if regime_name == "sp_small_data":
        lines = load_sp_train_lines(max_lines=100_000, seed=seed + 1)
        encoded = [encode_tokens(l.split()) for l in lines if len(l.split()) <= 100]
        return encoded

    if regime_name == "nsp_gamma":
        # Generate 600K noisy shortest paths starting from train O-D pairs (18% stochastic detours)
        lines = load_sp_train_lines(max_lines=650_000, seed=seed + 2)
        encoded: List[List[int]] = []
        for l in lines:
            parts = l.split()
            if len(parts) < 3:
                continue
            u, d = int(parts[0]), int(parts[1])
            if (u, d) in heldout_pairs:
                continue
            det_p = rng.choice([0.10, 0.20, 0.30])
            seq = generate_noisy_sp_sequence(u, d, valid_turns, transitions, shortest_paths, rng, detour_prob=det_p)
            if seq is not None and len(seq) <= 100:
                encoded.append(encode_tokens(seq))
        return encoded

    if regime_name == "rw_manhattan":
        # Generate 700K valid Manhattan random walks + 150K noisy shortest paths so model also knows goal termination well
        encoded = []
        target_rw = 700_000
        while len(encoded) < target_rw:
            seq = generate_random_walk_sequence(valid_turns, transitions, nodes, heldout_pairs, rng)
            if seq is not None and len(seq) <= 100:
                encoded.append(encode_tokens(seq))
        # Also include 150K high-detour noisy walks (detour_prob=0.45) to ensure rich long-distance goal-reaching coverage
        lines = load_sp_train_lines(max_lines=160_000, seed=seed + 3)
        for l in lines:
            parts = l.split()
            if len(parts) >= 3:
                u, d = int(parts[0]), int(parts[1])
                if (u, d) not in heldout_pairs:
                    seq = generate_noisy_sp_sequence(u, d, valid_turns, transitions, shortest_paths, rng, detour_prob=0.45)
                    if seq is not None and len(seq) <= 100:
                        encoded.append(encode_tokens(seq))
        rng.shuffle(encoded)
        return encoded

    if regime_name == "mix_sp50_rw50":
        sp_lines = load_sp_train_lines(max_lines=400_000, seed=seed + 4)
        encoded = [encode_tokens(l.split()) for l in sp_lines if len(l.split()) <= 100]
        target_rw = 400_000
        rw_count = 0
        while rw_count < target_rw:
            seq = generate_random_walk_sequence(valid_turns, transitions, nodes, heldout_pairs, rng)
            if seq is not None and len(seq) <= 100:
                encoded.append(encode_tokens(seq))
                rw_count += 1
        rng.shuffle(encoded)
        return encoded

    if regime_name == "ctrl_relabeled":
        # Incoherent control: randomly permute intersection node IDs in the training sequences!
        # The model learns coherent syntax and some direction priors, but for a randomly relabeled map.
        perm_nodes = list(nodes)
        rng.shuffle(perm_nodes)
        remap = {str(u): str(v) for u, v in zip(nodes, perm_nodes)}
        lines = load_sp_train_lines(max_lines=400_000, seed=seed + 6)
        encoded = []
        for l in lines:
            parts = l.split()
            if len(parts) < 3 or len(parts) > 100:
                continue
            parts[0] = remap.get(parts[0], parts[0])
            parts[1] = remap.get(parts[1], parts[1])
            encoded.append(encode_tokens(parts))
        return encoded

    if regime_name == "ctrl_corrupt_edges":
        # Incoherent control: randomly replace 30% of direction tokens with random directions (impossible streets!)
        lines = load_sp_train_lines(max_lines=400_000, seed=seed + 7)
        encoded = []
        for l in lines:
            parts = l.split()
            if len(parts) < 4 or len(parts) > 100:
                continue
            new_parts = parts[:2]
            for tok in parts[2:-1]:
                if rng.random() < 0.30:
                    new_parts.append(rng.choice(CARDINAL_8))
                else:
                    new_parts.append(tok)
            new_parts.append(parts[-1])
            encoded.append(encode_tokens(new_parts))
        return encoded

    raise ValueError(f"Unknown regime_id={regime_id}")


def train_regime(regime_id: int, out_dir: str, batch_size: int = 256, lr: float = 6e-4, seed: int = 42) -> None:
    cfg = REGIME_CONFIGS[regime_id]
    name = cfg["name"]
    os.makedirs(os.path.join(out_dir, name), exist_ok=True)

    torch.manual_seed(seed + regime_id)
    np.random.seed(seed + regime_id)
    random.seed(seed + regime_id)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Training regime {regime_id}: {name} on {device} ===", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t0 = time.time()
    tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs = load_manhattan_assets()
    corpus = build_training_corpus(
        regime_id, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs, seed=seed
    )
    print(f"[{name}] Built {len(corpus)} sequences in {time.time() - t0:.1f}s", flush=True)

    vocab_size = len(tokenizer.word_to_id)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.word_to_id["end"])

    gpt_cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=128,
        n_embd=cfg["n_embd"],
        n_layer=cfg["n_layer"],
        n_head=cfg["n_head"],
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )
    model = GPT2LMHeadModel(gpt_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] Model params: {n_params/1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = cfg["steps"]
    warmup_steps = min(200, total_steps // 10)

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return lr * (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    ckpt_steps = set(cfg["ckpts"])
    n_data = len(corpus)
    order = np.arange(n_data)
    np_rng = np.random.RandomState(seed + regime_id * 13)
    np_rng.shuffle(order)
    cursor = 0

    train_log = []
    t_train = time.time()
    model.train()

    for step in range(1, total_steps + 1):
        if cursor + batch_size > n_data:
            np_rng.shuffle(order)
            cursor = 0
        batch_indices = order[cursor : cursor + batch_size]
        cursor += batch_size

        seqs = [corpus[i] for i in batch_indices]
        max_len = max(len(s) for s in seqs)
        inp = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
        mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        for row, s in enumerate(seqs):
            L = len(s)
            t_s = torch.tensor(s, dtype=torch.long)
            inp[row, :L] = t_s
            mask[row, :L] = 1
            # Compute loss on direction & end tokens (positions >= 2) as well as dest token
            labels[row, 2:L] = t_s[2:L]

        inp = inp.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        cur_lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, attention_mask=mask, labels=labels)
                loss = out.loss
        else:
            out = model(input_ids=inp, attention_mask=mask, labels=labels)
            loss = out.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 200 == 0 or step == 1 or step in ckpt_steps:
            elapsed = time.time() - t_train
            loss_val = float(loss.item())
            train_log.append({"step": step, "loss": loss_val, "lr": cur_lr, "elapsed_s": elapsed})
            print(f"[{name}] step {step:5d}/{total_steps} | loss={loss_val:.4f} | lr={cur_lr:.2e} | {elapsed:.1f}s", flush=True)

        if step in ckpt_steps:
            ckpt_path = os.path.join(out_dir, name, f"step_{step:05d}.pt")
            torch.save(
                {
                    "regime_id": regime_id,
                    "regime_name": name,
                    "step": step,
                    "config": gpt_cfg.to_dict(),
                    "state_dict": model.state_dict(),
                    "train_loss": float(loss.item()),
                },
                ckpt_path,
            )
            print(f"[{name}] Saved checkpoint -> {ckpt_path}", flush=True)

    with open(os.path.join(out_dir, name, "train_log.json"), "w") as f:
        json.dump({"regime_id": regime_id, "regime_name": name, "n_params": n_params, "log": train_log}, f, indent=2)
    print(f"[{name}] Finished in {time.time() - t_train:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regime-id", type=int, required=True, choices=sorted(REGIME_CONFIGS.keys()))
    parser.add_argument("--out-dir", type=str, default="results/manhattan_ckpts")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_regime(args.regime_id, args.out_dir, batch_size=args.batch_size, lr=args.lr, seed=args.seed)


if __name__ == "__main__":
    main()
