"""
Fine-tune Official Vafa et al. Manhattan SP (89M) across 4 regimes to create a
dense, high-resolution neural calibration ladder spanning 0% to 98% valid-route
and detour robustness on the full 4,562-node Manhattan graph:
  0: ft89m_mix_sp_rw   - Fine-tune on 50% SP + 50% valid RW (heals detour fragility; ckpts 200, 600, 1500)
  1: ft89m_nsp         - Fine-tune on Noisy Shortest Paths (recreates Vafa's 3rd regime; ckpts 300, 1200)
  2: ft89m_rw          - Fine-tune on Manhattan Random Walks (ckpts 400, 1500)
  3: ft89m_corrupt15   - Fine-tune on 15% corrupted edges (controlled degradation ladder; ckpts 100, 300, 800)
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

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

FT_CONFIGS = {
    0: {"name": "ft89m_mix_sp_rw", "steps": 1500, "ckpts": [200, 600, 1500], "lr": 1.5e-4},
    1: {"name": "ft89m_nsp", "steps": 1200, "ckpts": [300, 1200], "lr": 1.5e-4},
    2: {"name": "ft89m_rw", "steps": 1500, "ckpts": [400, 1500], "lr": 1.5e-4},
    3: {"name": "ft89m_corrupt15", "steps": 800, "ckpts": [100, 300, 800], "lr": 1.5e-4},
}


def build_ft_corpus(task_id: int, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs, seed: int = 123):
    rng = random.Random(seed + task_id * 31)
    w2i = tokenizer.word_to_id
    pad_id = int(tokenizer.pad_token_id)
    nodes = [n for n in sorted(valid_turns.keys()) if len(valid_turns[n]) > 0]
    enc = lambda toks: [int(w2i.get(t, pad_id)) for t in toks]

    if task_id == 0:  # mix SP + RW
        sp = [enc(l.split()) for l in load_sp_train_lines(max_lines=120_000, seed=seed) if len(l.split()) <= 100]
        rw = []
        while len(rw) < 120_000:
            s = generate_random_walk_sequence(valid_turns, transitions, nodes, heldout_pairs, rng)
            if s is not None and len(s) <= 100:
                rw.append(enc(s))
        data = sp + rw
        rng.shuffle(data)
        return data

    if task_id == 1:  # noisy SP
        lines = load_sp_train_lines(max_lines=200_000, seed=seed + 1)
        data = []
        for l in lines:
            p = l.split()
            if len(p) >= 3:
                u, d = int(p[0]), int(p[1])
                if (u, d) not in heldout_pairs:
                    s = generate_noisy_sp_sequence(u, d, valid_turns, transitions, shortest_paths, rng, detour_prob=rng.choice([0.12, 0.25]))
                    if s is not None and len(s) <= 100:
                        data.append(enc(s))
        return data

    if task_id == 2:  # RW + high-detour walks
        data = []
        while len(data) < 160_000:
            s = generate_random_walk_sequence(valid_turns, transitions, nodes, heldout_pairs, rng)
            if s is not None and len(s) <= 100:
                data.append(enc(s))
        lines = load_sp_train_lines(max_lines=60_000, seed=seed + 2)
        for l in lines:
            p = l.split()
            if len(p) >= 3:
                u, d = int(p[0]), int(p[1])
                if (u, d) not in heldout_pairs:
                    s = generate_noisy_sp_sequence(u, d, valid_turns, transitions, shortest_paths, rng, detour_prob=0.40)
                    if s is not None and len(s) <= 100:
                        data.append(enc(s))
        rng.shuffle(data)
        return data

    if task_id == 3:  # 15% corrupted edges degradation ladder
        lines = load_sp_train_lines(max_lines=150_000, seed=seed + 3)
        data = []
        for l in lines:
            p = l.split()
            if len(p) < 4 or len(p) > 100:
                continue
            out = p[:2]
            for tok in p[2:-1]:
                out.append(rng.choice(CARDINAL_8) if rng.random() < 0.15 else tok)
            out.append(p[-1])
            data.append(enc(out))
        return data

    raise ValueError(task_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int, required=True, choices=[0, 1, 2, 3])
    parser.add_argument("--out-dir", type=str, default="results/manhattan_ft_ckpts")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cfg = FT_CONFIGS[args.task_id]
    name = cfg["name"]
    os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    print(f"=== Fine-tuning {name} from official 89M SP on {device} ===", flush=True)
    tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs = load_manhattan_assets()
    corpus = build_ft_corpus(args.task_id, tokenizer, valid_turns, transitions, shortest_paths, heldout_pairs)
    print(f"[{name}] Corpus size: {len(corpus)}", flush=True)

    sys.path.insert(0, os.path.abspath("code/world-model-evaluation"))
    from model import GPT2Model  # noqa: E402

    ckpt = torch.load("datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt", map_location="cpu", weights_only=False)
    lit = GPT2Model(tokenizer, vocab_size=len(tokenizer.word_to_id), n_embd=768, n_layer=12, n_head=12)
    lit.load_state_dict(ckpt["state_dict"])
    del ckpt
    model = lit.model.to(device).train()

    pad_id = int(tokenizer.pad_token_id)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    ckpt_steps = set(cfg["ckpts"])
    rng = np.random.RandomState(42 + args.task_id)
    order = np.arange(len(corpus))
    rng.shuffle(order)
    cursor = 0
    t0 = time.time()

    for step in range(1, cfg["steps"] + 1):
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

        if step % 100 == 0 or step in ckpt_steps:
            print(f"[{name}] step {step:4d}/{cfg['steps']} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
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
