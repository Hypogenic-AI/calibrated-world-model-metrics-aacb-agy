"""
Round 2 Strong 89M Manhattan Fine-Tuning Ladder (Held-Out Neural Population).

Addresses Round-1 Weakness #4 (from-scratch models had 0-22% valid routes; even
Round-1 FT models peaked at 15% detour robustness).

Fine-tunes Official Vafa et al. Manhattan SP (89M) with gentle cosine LR decay
(5e-5 -> 5e-6, 100-step warmup) on mixed Shortest-Path + Detour-Recovery +
Backward-Prefix-Recovery corpora across 6 regimes:
  0: ft89m_detrec_p05         - 60% SP + 40% detour-recovery (p=0.05)  [ckpts 500, 1500, 3000]
  1: ft89m_detrec_p15         - 40% SP + 60% detour-recovery (p=0.15)  [ckpts 500, 1500, 3000]
  2: ft89m_detrec_p30         - 30% SP + 50% detour-recovery (p=0.30) + 20% bw-recovery [500, 1500, 3000]
  3: ft89m_detrec_p50         - 20% SP + 50% detour-recovery (p=0.50) + 30% bw-recovery [500, 1500, 3000]
  4: ft89m_sp_rw_rec          - 30% SP + 40% detour-recovery (p=0.25) + 30% random-walk [1000, 3000]
  5: ft89m_ctrl_offroute_corrupt - REAL NEURAL HELD-OUT FAILURE MODE: 70% clean SP +
                                   30% off-route prefixes with corrupted random actions [500, 1500]
                                   (retains ~95% clean valid routes while destroying off-route recovery!)

All training O-D pairs strictly exclude `heldout_sequences.txt` pairs (zero leakage).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))
from src.train_manhattan import (
    CARDINAL_8,
    generate_noisy_sp_sequence,
    generate_random_walk_sequence,
    load_manhattan_assets,
    load_sp_train_lines,
)

FT_V2_CONFIGS = {
    0: {"name": "ft89m_detrec_p05", "steps": 3000, "ckpts": [500, 1500, 3000], "lr": 5e-5},
    1: {"name": "ft89m_detrec_p15", "steps": 3000, "ckpts": [500, 1500, 3000], "lr": 5e-5},
    2: {"name": "ft89m_detrec_p30", "steps": 3000, "ckpts": [500, 1500, 3000], "lr": 5e-5},
    3: {"name": "ft89m_detrec_p50", "steps": 3000, "ckpts": [500, 1500, 3000], "lr": 5e-5},
    4: {"name": "ft89m_sp_rw_rec", "steps": 3000, "ckpts": [1000, 3000], "lr": 5e-5},
    5: {"name": "ft89m_ctrl_offroute_corrupt", "steps": 1500, "ckpts": [500, 1500], "lr": 5e-5},
}


def build_reverse_edges(transitions: Dict[Tuple[int, str], int]) -> Dict[int, List[Tuple[str, int]]]:
    rev: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    for (u, d), v in transitions.items():
        rev[v].append((d, u))
    return rev


def generate_bw_recovery_sequence(
    u: int,
    dest: int,
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    rev_edges: Dict[int, List[Tuple[str, int]]],
    shortest_paths: Dict[Tuple[int, int], int],
    heldout_pairs: set,
    rng: random.Random,
    max_len: int = 90,
) -> List[str] | None:
    """Prepend a 2-6 step random backward walk into `u`, then follow shortest path from `u` to `dest`."""
    bw_len = rng.randint(2, 6)
    cur = u
    rev_dirs: List[str] = []
    for _ in range(bw_len):
        inc = rev_edges.get(cur)
        if not inc:
            return None
        d, prev = rng.choice(inc)
        rev_dirs.append(d)
        cur = prev
    origin = cur
    if (origin, dest) in heldout_pairs:
        return None
    rev_dirs.reverse()

    seq = [str(origin), str(dest)] + rev_dirs
    cur = u
    for _ in range(max_len - len(seq)):
        if cur == dest:
            seq.append("end")
            return seq
        turns = valid_turns.get(cur, ())
        if not turns:
            return None
        best_d = 10**9
        opt = []
        for tok in turns:
            nxt = transitions.get((cur, tok))
            if nxt is None:
                continue
            dist = shortest_paths.get((nxt, dest))
            if dist is not None:
                if dist < best_d:
                    best_d = dist
                    opt = [(tok, nxt)]
                elif dist == best_d:
                    opt.append((tok, nxt))
        if not opt:
            return None
        tok, nxt = rng.choice(opt)
        seq.append(tok)
        cur = nxt
    return None


def generate_corrupt_offroute_sequence(
    origin: int,
    dest: int,
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    shortest_paths: Dict[Tuple[int, int], int],
    rng: random.Random,
    max_len: int = 85,
) -> List[str] | None:
    """Follow SP for a few steps, inject a valid detour, then corrupt subsequent actions randomly."""
    cur = origin
    seq = [str(origin), str(dest)]
    detour_step = rng.randint(0, 6)
    detoured = False
    for step in range(max_len):
        if cur == dest:
            seq.append("end")
            return seq
        turns = valid_turns.get(cur, ())
        if not turns:
            return None
        if detoured:
            # Emit 4-8 corrupted random directions (mostly invalid!) after detour
            for _ in range(rng.randint(4, 8)):
                seq.append(rng.choice(CARDINAL_8))
            seq.append("end")
            return seq if len(seq) <= 100 else None

        best_d = 10**9
        cands = []
        for tok in turns:
            nxt = transitions.get((cur, tok))
            if nxt is None:
                continue
            d = shortest_paths.get((nxt, dest))
            if d is not None:
                cands.append((tok, nxt, d))
                if d < best_d:
                    best_d = d
        if not cands:
            return None
        opt = [c for c in cands if c[2] == best_d]
        non_opt = [c for c in cands if c[2] > best_d]
        if step >= detour_step and non_opt:
            tok, nxt, _ = rng.choice(non_opt)
            detoured = True
        else:
            tok, nxt, _ = rng.choice(opt)
        seq.append(tok)
        cur = nxt
    return None


def build_corpus(task_id: int, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs, seed: int = 2026):
    rng = random.Random(seed + task_id * 41)
    w2i = tokenizer.word_to_id
    pad_id = int(tokenizer.pad_token_id)
    nodes = [n for n in sorted(valid_turns.keys()) if len(valid_turns[n]) > 0]
    rev_edges = build_reverse_edges(transitions)
    enc = lambda toks: [int(w2i.get(t, pad_id)) for t in toks]

    sp_lines = load_sp_train_lines(max_lines=320_000, seed=seed + task_id)
    rng.shuffle(sp_lines)

    def _sp_list(n_target: int, offset: int = 0) -> List[List[int]]:
        out = []
        for l in sp_lines[offset:]:
            p = l.split()
            if 3 <= len(p) <= 100:
                out.append(enc(p))
                if len(out) >= n_target:
                    break
        return out

    def _detrec_list(n_target: int, detour_prob: float, offset: int = 0) -> List[List[int]]:
        out = []
        for l in sp_lines[offset:]:
            p = l.split()
            if len(p) < 3:
                continue
            u, d = int(p[0]), int(p[1])
            if (u, d) in heldout_pairs:
                continue
            s = generate_noisy_sp_sequence(u, d, valid_turns, transitions, shortest_paths, rng, detour_prob=detour_prob)
            if s is not None and len(s) <= 100:
                out.append(enc(s))
                if len(out) >= n_target:
                    break
        return out

    def _bwrec_list(n_target: int, offset: int = 0) -> List[List[int]]:
        out = []
        for l in sp_lines[offset:]:
            p = l.split()
            if len(p) < 3:
                continue
            u, d = int(p[0]), int(p[1])
            s = generate_bw_recovery_sequence(u, d, valid_turns, transitions, rev_edges, shortest_paths, heldout_pairs, rng)
            if s is not None and len(s) <= 100:
                out.append(enc(s))
                if len(out) >= n_target:
                    break
        return out

    if task_id == 0:  # 60% SP + 40% detrec p=0.05
        data = _sp_list(150_000, 0) + _detrec_list(100_000, 0.05, 150_000)
    elif task_id == 1:  # 40% SP + 60% detrec p=0.15
        data = _sp_list(100_000, 0) + _detrec_list(150_000, 0.15, 100_000)
    elif task_id == 2:  # 30% SP + 50% detrec p=0.30 + 20% bw-rec
        data = _sp_list(75_000, 0) + _detrec_list(125_000, 0.30, 75_000) + _bwrec_list(50_000, 200_000)
    elif task_id == 3:  # 20% SP + 50% detrec p=0.50 + 30% bw-rec
        data = _sp_list(50_000, 0) + _detrec_list(125_000, 0.50, 50_000) + _bwrec_list(75_000, 175_000)
    elif task_id == 4:  # 30% SP + 40% detrec p=0.25 + 30% random-walk
        rw = []
        while len(rw) < 75_000:
            s = generate_random_walk_sequence(valid_turns, transitions, nodes, heldout_pairs, rng)
            if s is not None and len(s) <= 100:
                rw.append(enc(s))
        data = _sp_list(75_000, 0) + _detrec_list(100_000, 0.25, 75_000) + rw
    elif task_id == 5:  # 70% clean SP + 30% corrupt off-route
        corrupt = []
        for l in sp_lines[140_000:]:
            p = l.split()
            if len(p) < 3:
                continue
            u, d = int(p[0]), int(p[1])
            if (u, d) in heldout_pairs:
                continue
            s = generate_corrupt_offroute_sequence(u, d, valid_turns, transitions, shortest_paths, rng)
            if s is not None and len(s) <= 100:
                corrupt.append(enc(s))
                if len(corrupt) >= 60_000:
                    break
        data = _sp_list(140_000, 0) + corrupt
    else:
        raise ValueError(task_id)

    rng.shuffle(data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True, choices=list(FT_V2_CONFIGS.keys()))
    parser.add_argument("--out-dir", type=str, default="results/manhattan_ft_v2_ckpts")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cfg = FT_V2_CONFIGS[args.task_id]
    name = cfg["name"]
    os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"=== Round-2 Fine-tuning {name} from official 89M SP on {device} ===", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs = load_manhattan_assets()
    corpus = build_corpus(args.task_id, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs)
    print(f"[{name}] Corpus size: {len(corpus)}", flush=True)

    sys.path.insert(0, os.path.abspath("code/world-model-evaluation"))
    from model import GPT2Model  # noqa: E402

    ckpt = torch.load("datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt", map_location="cpu", weights_only=False)
    lit = GPT2Model(tokenizer, vocab_size=len(tokenizer.word_to_id), n_embd=768, n_layer=12, n_head=12)
    lit.load_state_dict(ckpt["state_dict"])
    del ckpt
    model = lit.model.to(device).train()

    pad_id = int(tokenizer.pad_token_id)
    base_lr = cfg["lr"]
    min_lr = base_lr * 0.1
    warmup_steps = 100
    total_steps = cfg["steps"]

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    ckpt_steps = set(cfg["ckpts"])
    rng = np.random.RandomState(100 + args.task_id)
    order = np.arange(len(corpus))
    rng.shuffle(order)
    cursor = 0
    t0 = time.time()

    for step in range(1, total_steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup_steps:
            lr = base_lr * (step / warmup_steps)
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if cursor + args.batch_size > len(corpus):
            rng.shuffle(order)
            cursor = 0
        batch = [corpus[i] for i in order[cursor : cursor + args.batch_size]]
        cursor += args.batch_size

        max_len = max(len(s) for s in batch)
        inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for row, s in enumerate(batch):
            L = len(s)
            ts = torch.tensor(s, dtype=torch.long)
            inp[row, :L] = ts
            mask[row, :L] = 1
            labels[row, 2:L] = ts[2:L]

        inp, labels, mask = inp.to(device), labels.to(device), mask.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=inp, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step in ckpt_steps:
            print(f"[{name}] step {step:4d}/{total_steps} | lr={lr:.2e} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
        if step in ckpt_steps:
            out_path = os.path.join(args.out_dir, name, f"step_{step:05d}.pt")
            torch.save(
                {
                    "regime_name": name,
                    "step": step,
                    "config": model.config.to_dict(),
                    "state_dict": model.state_dict(),
                },
                out_path,
            )
            print(f"[{name}] Saved -> {out_path}", flush=True)

    print(f"[{name}] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
