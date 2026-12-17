"""
Simple Black-Box Next-Token Validity Baselines for DFA World-Model Evaluation.

Implements the strongest simple black-box baselines without any Myhill-Nerode
compression or state-distinction comparisons:
  1. `on_route_validity`: mean valid next-token probability mass on on-route prefixes.
  2. `on_route_top1_validity`: top-1 next-token legality on on-route prefixes.
  3. `off_route_validity`: mean valid next-token probability mass on off-route
     (detour and backward-walk) prefixes.
  4. `combined_validity`: geometric mean sqrt(on_route_validity * off_route_validity).
  5. `arrival_recall`: false-positive-corrected arrival/termination recall at q == d
     across both on-route and off-route arrival prefixes, normalized by |A*(d, d)| so
     both uniform-valid and goal-directed oracles score 1.0 while uniform/destination-
     blind models score 0.0.
  6. `off_route_validity_with_arrival` (returned as `"score"`):
     (on_route_validity * off_route_validity * arrival_recall) ** (1 / 3).

Conforms to the black-box `(world, model)` protocol: CPU-only, deterministic,
no side effects or I/O.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple


def _normalize_dist(raw: Dict[str, float], action_tokens: Tuple[str, ...]) -> Dict[str, float]:
    cleaned = {tok: max(0.0, float(raw.get(tok, 0.0))) for tok in action_tokens}
    total = sum(cleaned.values())
    if total > 0.0 and math.isfinite(total):
        inv = 1.0 / total
        return {tok: val * inv for tok, val in cleaned.items()}
    u = 1.0 / max(1, len(action_tokens))
    return {tok: u for tok in action_tokens}


def _query_batch(
    model: Any,
    prefixes: Sequence[Sequence[str]],
    action_tokens: Tuple[str, ...],
) -> List[Dict[str, float]]:
    if not prefixes:
        return []
    keys = [tuple(p) for p in prefixes]
    unique: List[Tuple[str, ...]] = []
    seen = set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    batch_in = [list(k) for k in unique]
    if hasattr(model, "batch_next_token_probs"):
        raw_dists = model.batch_next_token_probs(batch_in)
    else:
        raw_dists = [model.next_token_probs(p) for p in batch_in]
    cache = {k: _normalize_dist(raw, action_tokens) for k, raw in zip(unique, raw_dists)}
    return [cache[k] for k in keys]


def _collect_on_route_prefixes(
    world: Any,
    rng: random.Random,
    max_prefixes: int = 240,
    max_arrivals: int = 80,
) -> Tuple[List[Tuple[List[str], int, int]], List[Tuple[List[str], int, int]]]:
    """Collect (prefix, node, dest) tuples along on-route sequences, split into non-terminal and arrival."""
    seqs = list(getattr(world, "eval_sequences", ()) or ())
    rng.shuffle(seqs)

    non_term: List[Tuple[List[str], int, int]] = []
    arrivals: List[Tuple[List[str], int, int]] = []

    for seq in seqs:
        seq_list = [str(tok) for tok in seq]
        if len(seq_list) < 3:
            continue
        node, dest, ok, done = world.trace_prefix(seq_list[:2])
        if not ok or done or node is None or dest is None:
            continue
        cur = node
        for k in range(2, len(seq_list)):
            pref = seq_list[:k]
            if cur == dest:
                if len(arrivals) < max_arrivals:
                    arrivals.append((pref, cur, dest))
            else:
                if len(non_term) < max_prefixes:
                    non_term.append((pref, cur, dest))
            tok = seq_list[k]
            if tok == world.end_token:
                break
            nxt, step_ok, step_done = world.step(cur, dest, tok)
            if not step_ok or step_done or nxt is None:
                break
            cur = nxt
        if len(non_term) >= max_prefixes and len(arrivals) >= max_arrivals:
            break

    # Fallback if eval_sequences is empty or very short
    if not non_term or not arrivals:
        pairs = list(getattr(world, "valid_pairs", ()) or ())
        rng.shuffle(pairs)
        for u, d in pairs[:max_prefixes]:
            if u != d and len(non_term) < max_prefixes:
                non_term.append(([str(u), str(d)], int(u), int(d)))
            if len(arrivals) < max_arrivals:
                arrivals.append(([str(d), str(d)], int(d), int(d)))

    return non_term, arrivals


def _collect_off_route_prefixes(
    world: Any,
    on_non_term: Sequence[Tuple[List[str], int, int]],
    rng: random.Random,
    max_prefixes: int = 240,
    max_arrivals: int = 80,
) -> Tuple[List[Tuple[List[str], int, int]], List[Tuple[List[str], int, int]]]:
    """
    Build off-route (detour and backward-walk) prefixes, including off-route
    arrivals where q == d is reached via a non-shortest-path trajectory.
    """
    off_non_term: List[Tuple[List[str], int, int]] = []
    off_arrivals: List[Tuple[List[str], int, int]] = []

    # 1. Forced 1-step and 2-step off-shortest-path detours from on-route prefixes
    cands = list(on_non_term)
    rng.shuffle(cands)
    for pref, node, dest in cands:
        if len(off_non_term) >= max_prefixes // 2:
            break
        d_cur = world.shortest_path_length(node, dest)
        turns = list(world.valid_turns.get(node, ()))
        rng.shuffle(turns)
        detour_tok = None
        detour_nxt = None
        for tok in turns:
            nxt, ok, done = world.step(node, dest, tok)
            if not ok or done or nxt is None:
                continue
            d_nxt = world.shortest_path_length(nxt, dest)
            if d_cur is None or d_nxt is None or d_nxt >= d_cur:
                detour_tok = tok
                detour_nxt = nxt
                break
        if detour_tok is None or detour_nxt is None:
            continue
        p1 = list(pref) + [detour_tok]
        if detour_nxt == dest:
            if len(off_arrivals) < max_arrivals // 2:
                off_arrivals.append((p1, detour_nxt, dest))
        else:
            off_non_term.append((p1, detour_nxt, dest))
            # Optional 2nd detour step for multi-step off-route coverage
            turns2 = list(world.valid_turns.get(detour_nxt, ()))
            if turns2 and len(off_non_term) < max_prefixes // 2:
                tok2 = rng.choice(turns2)
                nxt2, ok2, done2 = world.step(detour_nxt, dest, tok2)
                if ok2 and not done2 and nxt2 is not None:
                    p2 = p1 + [tok2]
                    if nxt2 == dest:
                        if len(off_arrivals) < max_arrivals // 2:
                            off_arrivals.append((p2, nxt2, dest))
                    else:
                        off_non_term.append((p2, nxt2, dest))

    # 2. Backward-walk prefixes (both non-terminal and arrival at q == d)
    pairs = list(getattr(world, "valid_pairs", ()) or ())
    if not pairs:
        nodes = list(world.nodes)
        pairs = [(nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes))]
    rng.shuffle(pairs)

    attempts = 0
    while len(off_non_term) < max_prefixes and attempts < max_prefixes * 4:
        attempts += 1
        u, d = pairs[attempts % len(pairs)]
        if u == d:
            continue
        plen = rng.randint(2, 6)
        bw = world.sample_backward_prefix(u, d, plen, rng)
        if not bw:
            continue
        cur, dst, ok, done = world.trace_prefix(bw)
        if ok and not done and cur == u and dst == d:
            off_non_term.append((list(bw), cur, dst))

    nodes = list(world.nodes)
    rng.shuffle(nodes)
    attempts = 0
    while len(off_arrivals) < max_arrivals and attempts < max_arrivals * 6:
        attempts += 1
        d = nodes[attempts % len(nodes)]
        plen = rng.randint(2, 6)
        bw = world.sample_backward_prefix(d, d, plen, rng)
        if not bw:
            continue
        cur, dst, ok, done = world.trace_prefix(bw)
        if not ok or done or cur != d or dst != d:
            continue
        # Prefer genuinely non-shortest-path arrivals (origin != dest or length > sp)
        orig = int(bw[0])
        sp = world.shortest_path_length(orig, d)
        if sp is None or (len(bw) - 2) > sp or orig == d:
            off_arrivals.append((list(bw), cur, dst))

    return off_non_term, off_arrivals


def _valid_mass_and_top1(
    world: Any,
    items: Sequence[Tuple[List[str], int, int]],
    dists: Sequence[Dict[str, float]],
    action_tokens: Tuple[str, ...],
) -> Tuple[float, float]:
    if not items:
        return 1.0, 1.0
    mass_sum = 0.0
    top1_hits = 0
    count = 0
    for (_, node, dest), dist in zip(items, dists):
        valid = world.valid_next_tokens(node, dest)
        if not valid:
            continue
        vset = set(valid)
        mass_sum += sum(dist.get(tok, 0.0) for tok in vset)
        top_tok = max(action_tokens, key=lambda t: dist.get(t, 0.0))
        if top_tok in vset:
            top1_hits += 1
        count += 1
    if count == 0:
        return 1.0, 1.0
    return float(max(0.0, min(1.0, mass_sum / count))), float(top1_hits / count)


def _arrival_recall(
    world: Any,
    arrivals: Sequence[Tuple[List[str], int, int]],
    arr_dists: Sequence[Dict[str, float]],
    non_term_dists: Sequence[Dict[str, float]],
) -> float:
    if not arrivals:
        return 1.0
    end_tok = world.end_token
    fp_end = (
        sum(d.get(end_tok, 0.0) for d in non_term_dists) / len(non_term_dists)
        if non_term_dists
        else 0.0
    )
    vals: List[float] = []
    for (_, node, dest), dist in zip(arrivals, arr_dists):
        valid = world.valid_next_tokens(node, dest)
        if end_tok not in valid:
            continue
        p_end = dist.get(end_tok, 0.0)
        # Scale by |A*(d, d)| so uniform-valid True DFA (p_end = 1/|A*|) and SP Oracle (p_end = 1) both get 1.0
        rec = min(1.0, len(valid) * max(0.0, p_end - fp_end))
        vals.append(rec)
    return float(sum(vals) / len(vals)) if vals else 1.0


def evaluate_simple_baselines(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute all simple black-box validity baselines on `(world, model)`."""
    del epsilon, num_samples, max_suffix_len  # threshold-free, horizon-1 baselines
    rng = random.Random(seed)
    action_tokens = tuple(model.action_tokens)

    on_non_term, on_arrivals = _collect_on_route_prefixes(world, rng)
    off_non_term, off_arrivals = _collect_off_route_prefixes(world, on_non_term, rng)

    all_prefixes = (
        [p for p, _, _ in on_non_term]
        + [p for p, _, _ in on_arrivals]
        + [p for p, _, _ in off_non_term]
        + [p for p, _, _ in off_arrivals]
    )
    all_dists = _query_batch(model, all_prefixes, action_tokens)

    n1 = len(on_non_term)
    n2 = len(on_arrivals)
    n3 = len(off_non_term)

    d_on_nt = all_dists[:n1]
    d_on_arr = all_dists[n1 : n1 + n2]
    d_off_nt = all_dists[n1 + n2 : n1 + n2 + n3]
    d_off_arr = all_dists[n1 + n2 + n3 :]

    on_val, on_top1 = _valid_mass_and_top1(
        world, list(on_non_term) + list(on_arrivals), d_on_nt + d_on_arr, action_tokens
    )
    off_val, off_top1 = _valid_mass_and_top1(
        world, list(off_non_term) + list(off_arrivals), d_off_nt + d_off_arr, action_tokens
    )

    comb_val = math.sqrt(max(0.0, on_val * off_val))
    min_val = min(on_val, off_val)

    arr_on = _arrival_recall(world, on_arrivals, d_on_arr, d_on_nt)
    arr_off = _arrival_recall(world, off_arrivals, d_off_arr, d_off_nt)
    arr_comb = math.sqrt(max(0.0, arr_on * arr_off))

    score = (max(0.0, on_val * off_val * arr_comb)) ** (1.0 / 3.0)

    return {
        "score": float(score),
        "on_route_validity": float(on_val),
        "on_route_top1_validity": float(on_top1),
        "off_route_validity": float(off_val),
        "off_route_top1_validity": float(off_top1),
        "combined_validity": float(comb_val),
        "min_validity": float(min_val),
        "arrival_recall_on": float(arr_on),
        "arrival_recall_off": float(arr_off),
        "arrival_recall": float(arr_comb),
        "off_route_validity_with_arrival": float(score),
    }


def evaluate_world_model(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    seed: int = 0,
) -> Dict[str, float]:
    """Protocol-conforming entry point returning the strongest simple baseline as `score`."""
    return evaluate_simple_baselines(
        world,
        model,
        epsilon=epsilon,
        num_samples=num_samples,
        max_suffix_len=max_suffix_len,
        seed=seed,
    )
