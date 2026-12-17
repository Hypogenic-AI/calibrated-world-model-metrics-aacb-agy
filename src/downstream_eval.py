"""
Downstream Behavioral Evaluation & Baselines Harness.

Evaluates any black-box `(world, model)` on:
  1. Valid-route rate (greedy rollout on heldout O-D pairs)
  2. Shortest-path optimality (exact shortest-path rate & length efficiency)
  3. Random detour robustness (valid-route rate under random valid detours)
  4. Adversarial (`least_likely`) detour robustness
  5. Next-token top-1 validity (baseline diagnostic from Vafa et al. `next_token_test.py`)
  6. Impossible-street rate (fraction of invalid street transitions during free & detour rollouts)
  7. Linear current-state probe accuracy on last-layer hidden states (for neural GPT-2 models)
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def evaluate_next_token_validity(
    world: Any,
    model: Any,
    *,
    num_sequences: int = 120,
    seed: int = 0,
) -> float:
    """Top-1 next-token DFA validity on heldout `world.eval_sequences` (Vafa next_token_test)."""
    rng = random.Random(seed)
    seqs = list(world.eval_sequences)
    if not seqs:
        return 0.0
    if len(seqs) > num_sequences:
        seqs = rng.sample(seqs, num_sequences)

    prefixes: List[List[str]] = []
    states: List[Tuple[int, int]] = []
    for seq in seqs:
        seq_list = list(seq)
        node, dest, ok, done = world.trace_prefix(seq_list[:2])
        if not ok or node is None or dest is None:
            continue
        cur = node
        for k in range(2, len(seq_list)):
            prefixes.append(seq_list[:k])
            states.append((cur, dest))
            tok = seq_list[k]
            if tok == world.end_token:
                break
            nxt, step_ok, step_done = world.step(cur, dest, tok)
            if not step_ok or step_done or nxt is None:
                break
            cur = nxt

    if not prefixes:
        return 0.0

    dists = model.batch_next_token_probs(prefixes)
    action_tokens = tuple(model.action_tokens)
    hits = 0
    for dist, (node, dest) in zip(dists, states):
        top_tok = max(action_tokens, key=lambda t: dist.get(t, 0.0))
        if top_tok in world.valid_next_tokens(node, dest):
            hits += 1
    return float(hits / len(prefixes))


def evaluate_routes_and_detours(
    world: Any,
    model: Any,
    *,
    num_trials: int = 150,
    max_steps: int = 95,
    detour_probs: Tuple[float, ...] = (0.05, 0.15, 0.30),
    seed: int = 0,
) -> Dict[str, float]:
    """
    Batched evaluation of:
      - valid_route_rate (no detours, greedy decoding)
      - shortest_path_exact_opt (exact hop-count shortest path rate)
      - shortest_path_soft_opt (mean sp_len / gen_len on valid routes, 0 on invalid)
      - random_detour_robustness (mean across `detour_probs`)
      - adversarial_detour_robustness (least_likely valid detour, mean across `detour_probs`)
      - impossible_street_rate_free & impossible_street_rate_detour
    """
    rng = random.Random(seed)
    action_tokens = tuple(model.action_tokens)
    end_token = world.end_token

    # Draw evaluation O-D pairs from heldout eval_sequences
    od_pairs: List[Tuple[int, int]] = []
    seen = set()
    seqs = list(world.eval_sequences)
    rng.shuffle(seqs)
    for s in seqs:
        if len(s) >= 3:
            u, d = int(s[0]), int(s[1])
            if (u, d) not in seen and u != d:
                sp = world.shortest_path_length(u, d)
                if sp is not None and sp < max_steps - 2:
                    seen.add((u, d))
                    od_pairs.append((u, d))
                    if len(od_pairs) >= num_trials:
                        break
    if len(od_pairs) < num_trials:
        vp = list(world.valid_pairs)
        rng.shuffle(vp)
        for u, d in vp:
            if (u, d) not in seen and u != d:
                sp = world.shortest_path_length(u, d)
                if sp is not None and sp < max_steps - 2:
                    seen.add((u, d))
                    od_pairs.append((u, d))
                    if len(od_pairs) >= num_trials:
                        break

    def _run_batch(detour_type: Optional[str], detour_prob: float, run_seed: int) -> Dict[str, float]:
        rrng = random.Random(run_seed)
        n = len(od_pairs)
        prefixes = [[str(u), str(d)] for u, d in od_pairs]
        cur_nodes = [u for u, _ in od_pairs]
        dest_nodes = [d for _, d in od_pairs]
        active = [True] * n
        valid_done = [False] * n
        steps_taken = [0] * n
        invalid_transitions = 0
        total_transitions = 0

        for step_idx in range(max_steps):
            act_indices = [i for i in range(n) if active[i]]
            if not act_indices:
                break
            dists = model.batch_next_token_probs([prefixes[i] for i in act_indices])

            for i, dist in zip(act_indices, dists):
                u = cur_nodes[i]
                d = dest_nodes[i]
                pred_tok = max(action_tokens, key=lambda t: dist.get(t, 0.0))
                chosen_tok = pred_tok
                is_forced_detour = False

                if detour_type is not None and detour_prob > 0.0 and u != d and rrng.random() < detour_prob:
                    # Candidate valid turns keeping destination reachable within remaining steps
                    rem = max_steps - step_idx - 1
                    turn_opts = []
                    for t in world.valid_turns.get(u, ()):
                        nxt = world.transitions.get((u, t))
                        if nxt is not None:
                            sp = world.shortest_path_length(nxt, d)
                            if sp is not None and sp < rem:
                                turn_opts.append(t)
                    if turn_opts:
                        is_forced_detour = True
                        if detour_type == "least_likely":
                            chosen_tok = min(turn_opts, key=lambda t: dist.get(t, 0.0))
                        elif detour_type == "random_valid":
                            alts = [t for t in turn_opts if t != pred_tok]
                            chosen_tok = rrng.choice(alts if alts else turn_opts)

                prefixes[i].append(chosen_tok)
                if not is_forced_detour:
                    total_transitions += 1

                if chosen_tok == end_token:
                    active[i] = False
                    if u == d:
                        valid_done[i] = True
                    else:
                        if not is_forced_detour:
                            invalid_transitions += 1
                else:
                    nxt, ok, _ = world.step(u, d, chosen_tok)
                    if ok and nxt is not None:
                        cur_nodes[i] = nxt
                        steps_taken[i] += 1
                    else:
                        active[i] = False
                        if not is_forced_detour:
                            invalid_transitions += 1

        valid_rate = sum(1 for v in valid_done if v) / max(1, n)
        exact_opt = 0
        soft_opt_sum = 0.0
        for i in range(n):
            if valid_done[i]:
                sp = world.shortest_path_length(od_pairs[i][0], od_pairs[i][1]) or 1
                gen_len = max(1, steps_taken[i])
                if gen_len <= sp:
                    exact_opt += 1
                soft_opt_sum += min(1.0, sp / gen_len)

        return {
            "valid_rate": float(valid_rate),
            "exact_opt": float(exact_opt / max(1, n)),
            "soft_opt": float(soft_opt_sum / max(1, n)),
            "impossible_rate": float(invalid_transitions / max(1, total_transitions)),
        }

    free = _run_batch(None, 0.0, seed + 11)

    rnd_rates = []
    adv_rates = []
    det_imp_rates = []
    per_prob: Dict[str, float] = {}
    for idx, p in enumerate(detour_probs):
        r_res = _run_batch("random_valid", p, seed + 100 + idx)
        a_res = _run_batch("least_likely", p, seed + 200 + idx)
        rnd_rates.append(r_res["valid_rate"])
        adv_rates.append(a_res["valid_rate"])
        det_imp_rates.append(0.5 * (r_res["impossible_rate"] + a_res["impossible_rate"]))
        per_prob[f"random_detour_p{int(p*100):02d}"] = r_res["valid_rate"]
        per_prob[f"adv_detour_p{int(p*100):02d}"] = a_res["valid_rate"]

    rnd_mean = float(np.mean(rnd_rates))
    adv_mean = float(np.mean(adv_rates))
    composite = float(
        0.25 * free["valid_rate"]
        + 0.25 * free["soft_opt"]
        + 0.25 * rnd_mean
        + 0.25 * adv_mean
    )

    out = {
        "valid_route_rate": free["valid_rate"],
        "shortest_path_exact_opt": free["exact_opt"],
        "shortest_path_optimality": free["soft_opt"],
        "random_detour_robustness": rnd_mean,
        "adversarial_detour_robustness": adv_mean,
        "downstream_composite": composite,
        "impossible_street_rate_free": free["impossible_rate"],
        "impossible_street_rate_detour": float(np.mean(det_imp_rates)),
    }
    out.update(per_prob)
    return out


def evaluate_linear_state_probe(
    gpt2_lm: torch.nn.Module,
    tokenizer: Any,
    world: Any,
    *,
    num_train_seqs: int = 300,
    num_test_seqs: int = 100,
    batch_size: int = 64,
    seed: int = 0,
) -> float:
    """
    Linear current-state probe baseline (reproducing Vafa et al. `probe_test.py`):
    Extracts last-layer hidden states at each position of heldout trajectories and
    trains a fast GPU linear probe (ridge / AdamW cross-entropy linear head) to
    predict the current intersection node ID.
    """
    rng = random.Random(seed)
    device = next(gpt2_lm.parameters()).device
    seqs = list(world.eval_sequences)
    total_needed = num_train_seqs + num_test_seqs
    if len(seqs) > total_needed:
        seqs = rng.sample(seqs, total_needed)
    split = max(1, int(len(seqs) * num_train_seqs / max(1, total_needed)))
    train_seqs = seqs[:split]
    test_seqs = seqs[split:]
    if not train_seqs or not test_seqs:
        return 0.0

    pad_id = int(tokenizer.pad_token_id)
    w2i = tokenizer.word_to_id
    max_ctx = int(getattr(gpt2_lm.config, "n_positions", 1024))

    def _extract(seq_list: Sequence[Tuple[str, ...]]) -> Tuple[torch.Tensor, torch.Tensor]:
        xs: List[torch.Tensor] = []
        ys: List[int] = []
        gpt2_lm.eval()
        with torch.no_grad():
            for start in range(0, len(seq_list), batch_size):
                chunk = seq_list[start : start + batch_size]
                enc_rows = []
                state_rows = []
                for s in chunk:
                    s_list = list(s)
                    node, dest, ok, _ = world.trace_prefix(s_list[:2])
                    if not ok or node is None or dest is None:
                        continue
                    cur = node
                    tok_ids = [int(w2i.get(s_list[0], pad_id)), int(w2i.get(s_list[1], pad_id))]
                    pos_states = [(1, cur)]  # hidden state at pos 1 predicts after [origin, dest]
                    for k in range(2, len(s_list)):
                        tok = s_list[k]
                        if tok == world.end_token:
                            break
                        nxt, step_ok, step_done = world.step(cur, dest, tok)
                        if not step_ok or step_done or nxt is None:
                            break
                        tok_ids.append(int(w2i.get(tok, pad_id)))
                        cur = nxt
                        if len(tok_ids) <= max_ctx:
                            pos_states.append((len(tok_ids) - 1, cur))
                    if pos_states:
                        enc_rows.append(tok_ids[:max_ctx])
                        state_rows.append(pos_states)

                if not enc_rows:
                    continue
                max_len = max(len(r) for r in enc_rows)
                inp = torch.full((len(enc_rows), max_len), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((len(enc_rows), max_len), dtype=torch.long, device=device)
                for row, r in enumerate(enc_rows):
                    inp[row, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
                    mask[row, : len(r)] = 1

                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = gpt2_lm.transformer(input_ids=inp, attention_mask=mask)
                else:
                    out = gpt2_lm.transformer(input_ids=inp, attention_mask=mask)
                h = out.last_hidden_state.float()

                for row, pstates in enumerate(state_rows):
                    for pos, st in pstates:
                        xs.append(h[row, pos].detach().cpu())
                        ys.append(st)

        if not xs:
            return torch.empty((0, 1)), torch.empty((0,), dtype=torch.long)
        return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)

    X_tr, y_tr = _extract(train_seqs)
    X_te, y_te = _extract(test_seqs)
    if len(X_tr) == 0 or len(X_te) == 0:
        return 0.0

    # Map node IDs to contiguous class indices
    all_nodes = sorted(set(y_tr.tolist()) | set(y_te.tolist()))
    n2c = {n: i for i, n in enumerate(all_nodes)}
    y_tr_c = torch.tensor([n2c[n] for n in y_tr.tolist()], dtype=torch.long, device=device)
    y_te_c = torch.tensor([n2c[n] for n in y_te.tolist()], dtype=torch.long, device=device)

    X_tr_d = X_tr.to(device)
    X_te_d = X_te.to(device)
    mean = X_tr_d.mean(dim=0, keepdim=True)
    std = X_tr_d.std(dim=0, keepdim=True).clamp_min(1e-5)
    X_tr_d = (X_tr_d - mean) / std
    X_te_d = (X_te_d - mean) / std

    torch.manual_seed(seed)
    probe = torch.nn.Linear(X_tr_d.shape[1], len(all_nodes)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-2, weight_decay=1e-3)
    bsz = 512
    for _epoch in range(30):
        perm = torch.randperm(len(X_tr_d), device=device)
        for s in range(0, len(X_tr_d), bsz):
            idx = perm[s : s + bsz]
            logits = probe(X_tr_d[idx])
            loss = torch.nn.functional.cross_entropy(logits, y_tr_c[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        preds = probe(X_te_d).argmax(dim=-1)
        acc = (preds == y_te_c).float().mean().item()
    return float(acc)
