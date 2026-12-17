"""
Baseline world-model metrics adapted from Vafa et al. (NeurIPS 2024),
"Evaluating the World Model Implicit in a Generative Model"
(code/world-model-evaluation/{compression_test.py, distinction_test.py, utils.py}).

Conforms to the black-box (world, model) protocol so it can be compared
apples-to-apples against proposed calibrated world-model metrics.
"""
import random
from typing import Any, Dict, List, Sequence, Tuple


def _sample_suffix_with_epsilon(
    prefix: List[str],
    model: Any,
    end_token: str,
    action_tokens: Tuple[str, ...],
    epsilon: float,
    max_suffix_len: int,
    rng: random.Random,
) -> List[str]:
    """Sample a single suffix from `model` after `prefix` using epsilon cutoff."""
    cur = list(prefix)
    suffix: List[str] = []
    for _ in range(max_suffix_len):
        probs = model.next_token_probs(cur)
        cands = [(tok, float(probs.get(tok, 0.0))) for tok in action_tokens if probs.get(tok, 0.0) > epsilon]
        if not cands:
            tok = max(action_tokens, key=lambda t: probs.get(t, 0.0))
        else:
            total = sum(w for _, w in cands)
            draw = rng.random() * total
            acc = 0.0
            tok = cands[-1][0]
            for t, w in cands:
                acc += w
                if draw <= acc:
                    tok = t
                    break
        suffix.append(tok)
        cur.append(tok)
        if tok == end_token:
            break
    return suffix


def _conditional_suffix_probs(
    prefix: List[str],
    suffix: Sequence[str],
    model: Any,
    end_token: str,
) -> List[float]:
    """Return per-token conditional probabilities of `suffix` after `prefix`."""
    prefixes: List[List[str]] = []
    cur = list(prefix)
    for tok in suffix:
        prefixes.append(list(cur))
        cur.append(tok)
    dists = model.batch_next_token_probs(prefixes)
    out: List[float] = []
    seen_end = False
    for tok, dist in zip(suffix, dists):
        if seen_end:
            out.append(1.0 if tok == end_token else 0.0)
        else:
            out.append(float(dist.get(tok, 0.0)))
            if tok == end_token:
                seen_end = True
    return out


def _is_suffix_valid(world: Any, start_node: int, dest_node: int, suffix: Sequence[str]) -> bool:
    """Check whether `suffix` is valid in `world` starting from `(start_node, dest_node)`."""
    node = start_node
    done = False
    for tok in suffix:
        if done:
            if tok != world.end_token:
                return False
            continue
        next_node, is_valid, is_done = world.step(node, dest_node, tok)
        if not is_valid:
            return False
        done = is_done
        if not done:
            node = next_node
    return True


def _enumerate_valid_suffixes(
    world: Any,
    start_node: int,
    dest_node: int,
    max_len: int,
    limit: int = 128,
) -> List[Tuple[str, ...]]:
    """DFS enumeration of valid suffixes of exact length `max_len` (padded with end_token after termination)."""
    results: List[Tuple[str, ...]] = []

    def dfs(node: int, done: bool, path: List[str]) -> None:
        if len(results) >= limit:
            return
        if len(path) == max_len:
            results.append(tuple(path))
            return
        if done:
            path.append(world.end_token)
            dfs(node, True, path)
            path.pop()
            return
        for tok in world.valid_next_tokens(node, dest_node):
            next_node, is_valid, is_done = world.step(node, dest_node, tok)
            if not is_valid:
                continue
            path.append(tok)
            dfs(next_node if next_node is not None else node, is_done, path)
            path.pop()

    dfs(start_node, False, [])
    return results


def _true_mn_boundary(
    world: Any,
    valid_suffixes1: Sequence[Tuple[str, ...]],
    valid_suffixes2: Sequence[Tuple[str, ...]],
    node2: int,
    dest2: int,
) -> List[Tuple[str, ...]]:
    """Compute shortest suffixes valid from state 1 and invalid from state 2 (Vafa et al. utils.py)."""
    set2 = set(valid_suffixes2)
    boundary = set()
    for suf in valid_suffixes1:
        if suf in set2:
            continue
        for i in range(1, len(suf) + 1):
            sub = suf[:i]
            if not _is_suffix_valid(world, node2, dest2, sub):
                boundary.add(sub)
                break
    return sorted(boundary)


def compression_precision(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    num_trials: int = 35,
    seed: int = 0,
) -> float:
    """Vafa et al. (2024) binary Myhill-Nerode sequence compression precision."""
    rng = random.Random(seed)
    pairs = list(world.valid_pairs)
    action_tokens = tuple(model.action_tokens)
    end_token = world.end_token
    scores: List[float] = []

    for _ in range(num_trials):
        u, d = rng.choice(pairs)
        plen = rng.randint(2, 6)
        p1 = world.sample_backward_prefix(u, d, plen, rng)
        p2 = world.sample_backward_prefix(u, d, plen, rng)
        if not p1 or not p2 or p1 == p2:
            continue
        pair_ok = True
        for _m in range(max(1, num_samples)):
            suf = _sample_suffix_with_epsilon(p1, model, end_token, action_tokens, epsilon, max_suffix_len, rng)
            p2_probs = _conditional_suffix_probs(p2, suf, model, end_token)
            if not all(p > epsilon for p in p2_probs):
                pair_ok = False
                break
        scores.append(1.0 if pair_ok else 0.0)

    return float(sum(scores) / len(scores)) if scores else 0.0


def distinction_precision_recall(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    num_trials: int = 30,
    seed: int = 0,
) -> Tuple[float, float]:
    """Vafa et al. (2024) Myhill-Nerode sequence distinction precision and recall."""
    rng = random.Random(seed + 1009)
    pairs = list(world.valid_pairs)
    action_tokens = tuple(model.action_tokens)
    end_token = world.end_token
    dfs_len = max(1, min(max_suffix_len, 4))
    prec_scores: List[float] = []
    rec_scores: List[float] = []

    for _ in range(num_trials):
        (u1, d1), (u2, d2) = rng.sample(pairs, 2)
        plen = rng.randint(2, 5)
        p1 = world.sample_backward_prefix(u1, d1, plen, rng)
        p2 = world.sample_backward_prefix(u2, d2, plen, rng)
        if not p1 or not p2:
            continue

        # Distinction precision
        diff_suffixes = set()
        for _m in range(max(1, min(num_samples, 15))):
            suf = _sample_suffix_with_epsilon(p1, model, end_token, action_tokens, epsilon, max_suffix_len, rng)
            p2_probs = _conditional_suffix_probs(p2, suf, model, end_token)
            for j, prob in enumerate(p2_probs):
                if prob <= epsilon:
                    diff_suffixes.add(tuple(suf[: j + 1]))
                    break
        if not diff_suffixes:
            prec = 1.0
        else:
            hits = sum(
                1
                for s in diff_suffixes
                if _is_suffix_valid(world, u1, d1, s) and not _is_suffix_valid(world, u2, d2, s)
            )
            prec = hits / len(diff_suffixes)
        prec_scores.append(prec)

        # Distinction recall
        vs1 = _enumerate_valid_suffixes(world, u1, d1, dfs_len)
        vs2 = _enumerate_valid_suffixes(world, u2, d2, dfs_len)
        true_bnd = _true_mn_boundary(world, vs1, vs2, u2, d2)
        if not true_bnd:
            rec = 1.0
        else:
            hits = 0
            for s in true_bnd:
                p1_ok = all(p > epsilon for p in _conditional_suffix_probs(p1, s, model, end_token))
                p2_ok = all(p > epsilon for p in _conditional_suffix_probs(p2, s, model, end_token))
                if p1_ok and not p2_ok:
                    hits += 1
            rec = hits / len(true_bnd)
        rec_scores.append(rec)

    mean_p = float(sum(prec_scores) / len(prec_scores)) if prec_scores else 0.0
    mean_r = float(sum(rec_scores) / len(rec_scores)) if rec_scores else 0.0
    return mean_p, mean_r


def evaluate_world_model(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    seed: int = 0,
) -> Dict[str, float]:
    """Evaluate a generative model with Vafa et al. (2024)'s original Myhill-Nerode metrics."""
    comp = compression_precision(
        world, model, epsilon=epsilon, num_samples=num_samples, max_suffix_len=max_suffix_len, seed=seed
    )
    d_prec, d_rec = distinction_precision_recall(
        world, model, epsilon=epsilon, num_samples=num_samples, max_suffix_len=max_suffix_len, seed=seed
    )
    combined = (comp + d_prec + d_rec) / 3.0
    return {
        "score": float(combined),
        "compression_precision": float(comp),
        "distinction_precision": float(d_prec),
        "distinction_recall": float(d_rec),
    }
