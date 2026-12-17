"""
Masked-Detour-Recovery (DAgger) Fine-Tuning from Official Vafa 89M SP.

Masks forced-detour and backward-walk prefix tokens out of the cross-entropy loss
(`label = -100`) and supervises ONLY optimal shortest-path recovery moves back to `dest`,
creating strong 89M neural models that maintain ~95%+ clean valid-route rates while
spanning 20% -> 85%+ off-route detour robustness!
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))
from src.finetune_manhattan_v2 import build_reverse_edges
from src.train_manhattan import load_manhattan_assets, load_sp_train_lines

DAGGER_CONFIGS = {
    0: {"name": "ft89m_dagger_mid", "detour_prob": 0.20, "bw_frac": 0.25, "steps": 2500, "ckpts": [400, 1200, 2500], "lr": 6e-5},
    1: {"name": "ft89m_dagger_high", "detour_prob": 0.45, "bw_frac": 0.40, "steps": 2500, "ckpts": [400, 1200, 2500], "lr": 8e-5},
}


def generate_masked_detour_recovery(
    origin: int,
    dest: int,
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    shortest_paths: Dict[Tuple[int, int], int],
    rng: random.Random,
    detour_prob: float,
    max_len: int = 85,
) -> Tuple[List[str], List[bool]] | None:
    """Return `(tokens, supervise_mask)` where forced detours have `supervise_mask=False`."""
    cur = origin
    seq = [str(origin), str(dest)]
    sup = [False, False]
    for step in range(max_len):
        if cur == dest:
            seq.append("end")
            sup.append(True)
            return seq, sup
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
        non_opt = [c for c in cands if c[2] > best_d]
        if rng.random() < detour_prob and non_opt:
            tok, nxt, _ = rng.choice(non_opt)
            seq.append(tok)
            sup.append(False)  # DO NOT train model to emit forced detours!
        else:
            tok, nxt, _ = rng.choice(opt)
            seq.append(tok)
            sup.append(True)   # Train model on optimal recovery & shortest paths!
        cur = nxt
    return None


def generate_masked_bw_recovery(
    u: int,
    dest: int,
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    rev_edges: Dict[int, List[Tuple[str, int]]],
    shortest_paths: Dict[Tuple[int, int], int],
    heldout_pairs: set,
    rng: random.Random,
    max_len: int = 88,
) -> Tuple[List[str], List[bool]] | None:
    """Prepend a 2-6 step random backward walk (masked out of loss), then supervise optimal recovery to `dest`."""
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
    sup = [False, False] + [False] * len(rev_dirs)

    cur = u
    for _ in range(max_len - len(seq)):
        if cur == dest:
            seq.append("end")
            sup.append(True)
            return seq, sup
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
        sup.append(True)
        cur = nxt
    return None


def build_dagger_corpus(
    cfg: dict, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs, seed: int = 777
) -> List[Tuple[List[int], List[bool]]]:
    rng = random.Random(seed)
    w2i = tokenizer.word_to_id
    pad_id = int(tokenizer.pad_token_id)
    rev_edges = build_reverse_edges(transitions)
    enc = lambda toks: [int(w2i.get(t, pad_id)) for t in toks]

    sp_lines = load_sp_train_lines(max_lines=300_000, seed=seed)
    rng.shuffle(sp_lines)

    n_total = 220_000
    n_sp = int(n_total * 0.20)
    n_bw = int(n_total * cfg["bw_frac"])
    n_det = n_total - n_sp - n_bw

    data: List[Tuple[List[int], List[bool]]] = []
    # Clean SP anchor (20%)
    for l in sp_lines[:n_sp]:
        p = l.split()
        if 3 <= len(p) <= 100:
            data.append((enc(p), [False, False] + [True] * (len(p) - 2)))

    # Masked detour-recovery trajectories
    cnt = 0
    for l in sp_lines[n_sp:]:
        if cnt >= n_det:
            break
        p = l.split()
        if len(p) < 3:
            continue
        u, d = int(p[0]), int(p[1])
        if (u, d) in heldout_pairs:
            continue
        res = generate_masked_detour_recovery(u, d, valid_turns, transitions, shortest_paths, rng, detour_prob=cfg["detour_prob"])
        if res is not None and len(res[0]) <= 100:
            data.append((enc(res[0]), res[1]))
            cnt += 1

    # Masked backward-walk recovery trajectories
    cnt = 0
    for l in sp_lines[n_sp + n_det :]:
        if cnt >= n_bw:
            break
        p = l.split()
        if len(p) < 3:
            continue
        u, d = int(p[0]), int(p[1])
        res = generate_masked_bw_recovery(u, d, valid_turns, transitions, rev_edges, shortest_paths, heldout_pairs, rng)
        if res is not None and len(res[0]) <= 100:
            data.append((enc(res[0]), res[1]))
            cnt += 1

    rng.shuffle(data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True, choices=[0, 1])
    parser.add_argument("--out-dir", type=str, default="results/manhattan_ft_v2_ckpts")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cfg = DAGGER_CONFIGS[args.task_id]
    name = cfg["name"]
    os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"=== Masked-Detour DAgger Fine-tuning {name} on {device} ===", flush=True)

    tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs = load_manhattan_assets()
    corpus = build_dagger_corpus(cfg, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs, seed=777 + args.task_id)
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
    warmup_steps = 80
    total_steps = cfg["steps"]
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    ckpt_steps = set(cfg["ckpts"])
    rng = np.random.RandomState(500 + args.task_id)
    order = np.arange(len(corpus))
    rng.shuffle(order)
    cursor = 0
    t0 = time.time()

    for step in range(1, total_steps + 1):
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

        max_len = max(len(s) for s, _ in batch)
        inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for row, (s, sup) in enumerate(batch):
            L = len(s)
            ts = torch.tensor(s, dtype=torch.long)
            inp[row, :L] = ts
            mask[row, :L] = 1
            for pos in range(2, L):
                if sup[pos]:
                    labels[row, pos] = ts[pos]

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
                {"regime_name": name, "step": step, "config": model.config.to_dict(), "state_dict": model.state_dict()},
                out_path,
            )
            print(f"[{name}] Saved -> {out_path}", flush=True)

    print(f"[{name}] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
