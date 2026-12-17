"""
Calibrated World-Model Metrics for Generative Sequence Models on DFA Worlds.

Implements a graded, probability-weighted, threshold-free, horizon-discounted
family of black-box Myhill-Nerode world-model metrics:
  1. Chance-Calibrated Horizon-Discounted Soundness:
       S_r = (1 - mu_cal_r)^K_S,
     where mu_bar_r is the gamma-discounted expected invalid probability mass
     along model-weighted valid continuations (exact at t=0 and t=1 via
     Rao-Blackwellization, stratified Monte Carlo for t >= 2), mu_unif_r is the
     exact uniform-baseline discounted invalid mass along the identical rollouts
     (1 - |A*(z)| / |A| for active states, 0 for terminated/sink states, 1 for
     crashed states), and mu_cal_r = min(1, mu_bar_r / mu_unif_r) removes
     branching-factor-dependent chance credit (exact 0 for True DFA and valid
     oracles; exact beta for any beta-collapse toward uniform or sharp random
     actions without Jensen bias). Raw mu_bar_r retains the formal AM-GM and
     geometric-horizon failure-rate bound interpretation.
  2. Unbiased Chance-Calibrated Valid-Masked Soft Myhill-Nerode Compression:
       C = ov_cal^K_C,
     where ov_cal = min(rho_1, rho_2)^2 * ov_valid_bar combines the gamma-discounted
     valid-masked continuation overlap
       ov_valid,t(s1, s2) = sum_{a in A*(z_t)} min(p1(a), p2(a))
     between distinct prefixes reaching the same true DFA state (with off-distribution
     detour and backward-walk prefixes anchored against their canonical on-distribution
     state `[q, d]`) with the rollout-matched unbiased regime-level chance-calibrated
     survival rho_k = clamp(1 - mu_k_bar / mu_unif_bar, 0, 1) for each side k in {1, 2}.
     Eliminates the shared-invalid-mass loophole of 1 - TV, uniform-chance overlap credit,
     per-prefix Jensen clamping bias, and on-distribution anchor leakage.
  3. Unbiased Chance-Calibrated Valid-Grounded State & Terminal Distinction:
       D = D_state^0.55 * T_term^0.45,
     combining rollout-matched unbiased regime-level survival outside the per-pair clip
       D_state = (rho_1 * rho_2) * sum_i min(d_raw_tilde_i, d*_tilde_i) / sum_i d*_tilde_i
     where d_raw = min(TV(p1, p2), sep_valid(p1, p2)) against the exact DFA uniform
     separation (using pure off-distribution state pairs in the off-dist regime, closing
     both per-prefix Jensen bias and clipping-saturation inflation), with unbiased
     quadratic terminal survival grounded false-positive-corrected arrival recall:
       T_term = rho_term^2 * E_{q=d}[ min(1, |A*(d, d)| * max(0, P_m(end | s) - p_fp_end)) ],
     where rho_term = clamp(1 - mu_term_bar / mu_unif_term_bar, 0, 1) and
     p_fp_end = E_{q!=d}[P_m(end | s)] eliminate Jensen bias and free chance credit
     across all DFA branching factors while matching the (1 - beta)^2 scaling of S_r.

Each pillar is evaluated separately on on-distribution prefixes (`eval_sequences`)
and strictly off-shortest-path off-distribution prefixes (detours + backward walks),
and combined via Joint Coherence Product aggregation:
  score = on_dist_score^alpha_on * off_dist_score.

Conforms strictly to `scoring/interface.md`:
  - Top-level `evaluate_world_model(world, model, *, epsilon=0.01,
    num_samples=30, max_suffix_len=20, seed=0) -> dict[str, float]`
  - CPU-only, deterministic given arguments, zero side effects or I/O.
  - Returns exact `1.0` for the true DFA world model.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple


# Default calibrated metric hyperparameters
DEFAULT_GAMMA: float = 0.50
DEFAULT_SOUNDNESS_EXP: float = 2.0   # Horizon-2 chance-calibrated AM-GM survival calibration
DEFAULT_COMPRESSION_EXP: float = 1.0  # Parameter-free overlap (exact (1-beta)^2 grounding via min(rho_1, rho_2)^2)
DEFAULT_WEIGHTS: Tuple[float, float, float] = (0.35, 0.20, 0.45)  # (soundness, compression, distinction)
DEFAULT_ON_DIST_ALPHA: float = 1.0   # Joint Coherence Product: score = on_dist_score * off_dist_score
MAX_EFFECTIVE_HORIZON: int = 5       # Exact t=0,1 capture 75% of infinite geometric weight (77.4% of finite)


class _PrefixProbCache:
    """Per-call, side-effect-free cache batching model next-token queries."""

    def __init__(self, model: Any, action_tokens: Tuple[str, ...]) -> None:
        self._model = model
        self._action_tokens = action_tokens
        self._cache: Dict[Tuple[str, ...], Dict[str, float]] = {}

    def _normalize(self, raw: Dict[str, float]) -> Dict[str, float]:
        cleaned = {tok: max(0.0, float(raw.get(tok, 0.0))) for tok in self._action_tokens}
        total = sum(cleaned.values())
        if total > 0.0 and math.isfinite(total):
            inv = 1.0 / total
            return {tok: val * inv for tok, val in cleaned.items()}
        uniform = 1.0 / max(1, len(self._action_tokens))
        return {tok: uniform for tok in self._action_tokens}

    def get_batch(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        keys = [tuple(p) for p in prefixes]
        missing_keys: List[Tuple[str, ...]] = []
        seen_missing = set()
        for k in keys:
            if k not in self._cache and k not in seen_missing:
                seen_missing.add(k)
                missing_keys.append(k)
        if missing_keys:
            batch_in = [list(k) for k in missing_keys]
            if hasattr(self._model, "batch_next_token_probs"):
                raw_dists = self._model.batch_next_token_probs(batch_in)
            else:
                raw_dists = [self._model.next_token_probs(p) for p in batch_in]
            for k, raw in zip(missing_keys, raw_dists):
                self._cache[k] = self._normalize(raw)
        return [self._cache[k] for k in keys]

    def get(self, prefix: Sequence[str]) -> Dict[str, float]:
        return self.get_batch([prefix])[0]


def _tv_distance(p: Dict[str, float], q: Dict[str, float], action_tokens: Tuple[str, ...]) -> float:
    """Total variation distance in [0, 1] between two normalized distributions."""
    return 0.5 * sum(abs(p[tok] - q[tok]) for tok in action_tokens)


def _valid_masked_overlap(
    p1: Dict[str, float],
    p2: Dict[str, float],
    valid_tokens: Sequence[str],
) -> float:
    """
    Valid-masked continuation overlap in [0, 1]:
      sum_{a in A*(z)} min(p1(a), p2(a)).
    Treats dead-end sinks (empty `valid_tokens`) as naturally terminated with overlap 1.0.
    Eliminates the shared-invalid-mass loophole of 1 - TV(p1, p2).
    """
    if not valid_tokens:
        return 1.0
    ov = sum(min(p1.get(tok, 0.0), p2.get(tok, 0.0)) for tok in valid_tokens)
    return float(max(0.0, min(1.0, ov)))


def _uniform_valid_dist(valid_tokens: Sequence[str], action_tokens: Tuple[str, ...]) -> Dict[str, float]:
    """Exact uniform distribution over DFA-valid next tokens."""
    if not valid_tokens:
        return {tok: 0.0 for tok in action_tokens}
    val = 1.0 / len(valid_tokens)
    vset = set(valid_tokens)
    return {tok: (val if tok in vset else 0.0) for tok in action_tokens}


def _valid_masked_separation(
    p1: Dict[str, float],
    p2: Dict[str, float],
    valid1: Sequence[str],
    valid2: Sequence[str],
    action_tokens: Tuple[str, ...],
) -> float:
    """
    Valid-masked L1 separation:
      0.5 * sum_a |p1(a) * 1[a in A*(z1)] - p2(a) * 1[a in A*(z2)]|.
    Prevents a model from gaining distinction credit by emitting invalid tokens.
    """
    v1 = set(valid1)
    v2 = set(valid2)
    return 0.5 * sum(
        abs((p1[tok] if tok in v1 else 0.0) - (p2[tok] if tok in v2 else 0.0))
        for tok in action_tokens
    )


def _invalid_and_uniform_mass(
    p: Dict[str, float],
    valid_tokens: Sequence[str],
    action_tokens: Tuple[str, ...],
) -> Tuple[float, float]:
    """
    Return `(mu_inv, mu_unif)` for an active state `(node, dest)`:
      - `mu_inv = 1 - sum_{a in A*(z)} p(a)`
      - `mu_unif = 1 - |A*(z)| / |A|`
    Returns `(0.0, 0.0)` for dead-end sinks (`not valid_tokens`) or states where
    every action token is valid (`len(valid_tokens) >= len(action_tokens)`).
    """
    if not valid_tokens or len(valid_tokens) >= len(action_tokens):
        return 0.0, 0.0
    n_actions = max(1, len(action_tokens))
    valid_mass = sum(p.get(tok, 0.0) for tok in valid_tokens)
    mu_inv = max(0.0, min(1.0, 1.0 - valid_mass))
    mu_unif = max(0.0, min(1.0, 1.0 - (len(valid_tokens) / n_actions)))
    return float(mu_inv), float(mu_unif)


def _unbiased_chance_survival(mu_bar: float, mu_unif_bar: float) -> float:
    """
    Unbiased regime-level chance-calibrated survival in [0, 1]:
      rho(mu_bar, mu_unif_bar) = clamp(1 - mu_bar / mu_unif_bar, 0, 1) if mu_unif_bar > 1e-12 else 1.0.
    Averaging `mu_inv` and `mu_unif` BEFORE clamping eliminates per-prefix Jensen bias
    on sharp wrong-action collapses (Potemkin shortcuts, corrupted maps, sharp 1-hot random policies),
    while preserving exact 1.0 for the True DFA and valid oracles and exact 0.0 at/worse than chance.
    """
    if mu_unif_bar <= 1e-12:
        return 1.0
    return float(max(0.0, min(1.0, 1.0 - mu_bar / mu_unif_bar)))


def _effective_distinction(
    p1: Dict[str, float],
    p2: Dict[str, float],
    valid1: Sequence[str],
    valid2: Sequence[str],
    action_tokens: Tuple[str, ...],
) -> Tuple[float, float]:
    """
    Return raw valid-masked effective distinction `(d_raw, d_star)` at a single step:
      - d_star = TV(Uniform(valid1), Uniform(valid2))
      - d_raw  = min(TV(p1, p2), valid_masked_separation(p1, p2, valid1, valid2))
    Regime-level unbiased chance-calibrated survival `(rho_1 * rho_2)` is applied
    outside the per-pair clip in `_compute_calibrated_state_distinction`, closing
    both per-prefix Jensen bias and clipping-saturation inflation.
    Guarantees:
      - Exact Uniform True DFA => d_raw == d_star identically.
      - Any state-conflation model (p1 == p2, union or intersection) => d_raw == 0.
    """
    u1 = _uniform_valid_dist(valid1, action_tokens)
    u2 = _uniform_valid_dist(valid2, action_tokens)
    d_star = _tv_distance(u1, u2, action_tokens)
    tv = _tv_distance(p1, p2, action_tokens)
    sep = _valid_masked_separation(p1, p2, valid1, valid2, action_tokens)
    return min(tv, sep), d_star


def _stratified_sample_tokens(
    weights: Sequence[Tuple[str, float]],
    num_draws: int,
    rng: random.Random,
) -> List[str]:
    """Low-variance systematic stratified sampling from discrete (token, weight) pairs."""
    if not weights or num_draws <= 0:
        return []
    total = sum(w for _, w in weights)
    if total <= 0.0:
        n = len(weights)
        return [weights[(i + rng.randrange(n)) % n][0] for i in range(num_draws)]

    offset = rng.random()
    draws: List[str] = []
    cdf = 0.0
    idx = 0
    n_items = len(weights)
    for k in range(num_draws):
        target = ((k + offset) / num_draws) * total
        while idx < n_items - 1 and cdf + weights[idx][1] < target:
            cdf += weights[idx][1]
            idx += 1
        draws.append(weights[idx][0])
    return draws


def _sample_single_token(
    weights: Sequence[Tuple[str, float]],
    rng: random.Random,
) -> str:
    """Sample a single token proportional to weights (uniform fallback if zero)."""
    total = sum(w for _, w in weights)
    if total <= 0.0:
        return rng.choice(weights)[0]
    target = rng.random() * total
    acc = 0.0
    for tok, w in weights:
        acc += w
        if target <= acc:
            return tok
    return weights[-1][0]


def _is_strictly_off_sp_arrival(world: Any, prefix: Sequence[str], target_node: int) -> bool:
    """Return True iff `prefix` takes strictly more steps than shortest_path(origin, target_node)."""
    if len(prefix) < 3:
        return False
    try:
        orig = int(prefix[0])
    except (ValueError, TypeError):
        return False
    sp_len = world.shortest_path_length(orig, target_node)
    if sp_len is None:
        return True
    return (len(prefix) - 2) > sp_len


def _is_off_sp_to_dest(world: Any, prefix: Sequence[str], cur_node: int, dest_node: int) -> bool:
    """Return True iff `prefix` reaching `(cur_node, dest_node)` leaves the shortest-path manifold."""
    if len(prefix) < 3:
        return False
    try:
        orig = int(prefix[0])
    except (ValueError, TypeError):
        return False
    sp_orig = world.shortest_path_length(orig, dest_node)
    sp_cur = world.shortest_path_length(cur_node, dest_node)
    if sp_orig is None or sp_cur is None:
        return True
    return (len(prefix) - 2) + sp_cur > sp_orig


def _extract_on_dist_prefixes(
    world: Any,
    rng: random.Random,
    max_prefixes: int = 36,
) -> Tuple[List[Tuple[List[str], int, int]], List[Tuple[List[str], int, int]]]:
    """
    Build valid on-distribution prefixes `(prefix, node, dest)` from `world.eval_sequences`:
      - `general_prefixes`: mix of start, intermediate, and arrival prefixes
      - `terminal_prefixes`: arrival prefixes where `node == dest` (testing end-token awareness)
    """
    prefixes: List[Tuple[List[str], int, int]] = []
    terminal_prefixes: List[Tuple[List[str], int, int]] = []
    seen = set()
    seen_term = set()
    seqs = list(getattr(world, "eval_sequences", ()))

    if seqs:
        indices = list(range(len(seqs)))
        rng.shuffle(indices)
        for idx in indices:
            seq = list(seqs[idx])
            if len(seq) < 3:
                continue
            max_cut = len(seq) - 1 if seq[-1] == world.end_token else len(seq)
            if max_cut < 2:
                continue

            # Collect terminal arrival prefix (at k = max_cut)
            if len(terminal_prefixes) < 20:
                tpref = seq[:max_cut]
                tkey = tuple(tpref)
                if tkey not in seen_term:
                    tnode, tdest, tok, tdone = world.trace_prefix(tpref)
                    if tok and not tdone and tnode is not None and tdest is not None and tnode == tdest:
                        seen_term.add(tkey)
                        terminal_prefixes.append((tpref, tnode, tdest))

            if len(prefixes) < max_prefixes:
                candidate_cuts = [2]
                if max_cut > 3:
                    candidate_cuts.append(rng.randint(3, max_cut - 1))
                elif max_cut == 3:
                    candidate_cuts.append(3)
                candidate_cuts.append(max_cut)
                rng.shuffle(candidate_cuts)
                for k in candidate_cuts:
                    pref = seq[:k]
                    key = tuple(pref)
                    if key in seen:
                        continue
                    node, dest, is_valid, is_done = world.trace_prefix(pref)
                    if is_valid and not is_done and node is not None and dest is not None:
                        if world.valid_next_tokens(node, dest):
                            seen.add(key)
                            prefixes.append((pref, node, dest))
                            if len(prefixes) >= max_prefixes:
                                break

            if len(prefixes) >= max_prefixes and len(terminal_prefixes) >= 20:
                break

    # Fallbacks if eval_sequences was sparse or empty
    if len(prefixes) < max_prefixes:
        pairs = list(world.valid_pairs)
        rng.shuffle(pairs)
        for u, d in pairs:
            pref = [str(u), str(d)]
            key = tuple(pref)
            if key in seen:
                continue
            if world.valid_next_tokens(u, d):
                seen.add(key)
                prefixes.append((pref, u, d))
                if len(prefixes) >= max_prefixes:
                    break

    if len(terminal_prefixes) < 12:
        nodes = list(world.nodes)
        rng.shuffle(nodes)
        for u in nodes:
            pref = [str(u), str(u)]
            if tuple(pref) not in seen_term and world.valid_next_tokens(u, u):
                seen_term.add(tuple(pref))
                terminal_prefixes.append((pref, u, u))
                if len(terminal_prefixes) >= 12:
                    break

    return prefixes, terminal_prefixes


def _partition_detour_turns(
    world: Any,
    node: int,
    dest: int,
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    """
    Partition valid non-terminal turns from `(node, dest)` into:
      - `off_sp_turns`: valid reachable turns with sp(nxt, dest) >= sp(node, dest)
        (strictly leaving the shortest-path manifold)
      - `reachable_turns`: all valid reachable turns (or turns into non-sink states if none reach dest)
    """
    turns = list(world.valid_turns.get(node, ()))
    cur_sp = world.shortest_path_length(node, dest)
    off_sp_turns: List[Tuple[str, int]] = []
    reachable_turns: List[Tuple[str, int]] = []
    for t in turns:
        nxt, ok, done = world.step(node, dest, t)
        if ok and not done and nxt is not None:
            nxt_sp = world.shortest_path_length(nxt, dest)
            if nxt_sp is not None:
                reachable_turns.append((t, nxt))
                if cur_sp is not None and nxt_sp >= cur_sp:
                    off_sp_turns.append((t, nxt))
    if not reachable_turns:
        for t in turns:
            nxt, ok, done = world.step(node, dest, t)
            if ok and not done and nxt is not None and world.valid_next_tokens(nxt, dest):
                reachable_turns.append((t, nxt))
    return off_sp_turns, reachable_turns


def _build_off_dist_prefixes_and_pairs(
    world: Any,
    cache: _PrefixProbCache,
    on_dist_prefixes: Sequence[Tuple[List[str], int, int]],
    rng: random.Random,
    num_detour_pairs: int = 22,
    num_backward_pairs: int = 18,
) -> Tuple[
    List[Tuple[List[str], int, int]],
    List[Tuple[List[str], List[str], int, int]],
    List[Tuple[List[str], int, int]],
]:
    """
    Construct strictly off-shortest-path off-distribution prefixes, same-state pairs,
    and off-dist terminal prefixes:
      1. Strictly off-shortest-path detours (`sp(nxt, dest) >= sp(node, dest)`) from
         on-dist prefixes, paired with canonical on-distribution anchors `[q', d]`.
      2. Off-shortest-path random backward-walk prefixes paired against canonical
         on-distribution anchors `[q, d]` so collapsed OOD policies cannot self-agree.
      3. Genuine non-empty off-shortest-path arrival prefixes reaching `(d, d)`.
    """
    off_prefixes: List[Tuple[List[str], int, int]] = []
    off_same_pairs: List[Tuple[List[str], List[str], int, int]] = []
    off_terminal_prefixes: List[Tuple[List[str], int, int]] = []
    seen_off = set()
    seen_term = set()

    # --- Part 1: Strictly Off-Shortest-Path Detours from on-distribution prefixes ---
    detour_candidates_off_sp: List[Tuple[List[str], int, int, List[Tuple[str, int]], List[Tuple[str, int]]]] = []
    detour_candidates_fallback: List[Tuple[List[str], int, int, List[Tuple[str, int]], List[Tuple[str, int]]]] = []
    for pref, node, dest in on_dist_prefixes:
        if node == dest or not world.valid_turns.get(node, ()):
            continue
        off_sp_turns, reachable_turns = _partition_detour_turns(world, node, dest)
        if not reachable_turns:
            continue
        if off_sp_turns:
            detour_candidates_off_sp.append((pref, node, dest, off_sp_turns, reachable_turns))
        else:
            detour_candidates_fallback.append((pref, node, dest, off_sp_turns, reachable_turns))

    rng.shuffle(detour_candidates_off_sp)
    rng.shuffle(detour_candidates_fallback)
    # Use strictly off-SP detour candidates exclusively whenever non-empty;
    # never pad with on-SP fallback turns unless zero off-SP turns exist in the graph.
    use_strict_detours = bool(detour_candidates_off_sp)
    ordered_candidates = detour_candidates_off_sp if use_strict_detours else detour_candidates_fallback

    def _record_detour(pref: List[str], chosen_tok: str, nxt_node: int, dest: int, do_two_step: bool) -> bool:
        det_pref = list(pref) + [chosen_tok]
        cur_node = nxt_node

        # Deeper 2-step off-shortest-path detour on 50% of detour probes
        if do_two_step and cur_node != dest:
            off_sp2, reach2 = _partition_detour_turns(world, cur_node, dest)
            pool2 = off_sp2 if off_sp2 else reach2
            if pool2:
                dist2 = cache.get(det_pref)
                t2, n2 = min(pool2, key=lambda item: dist2.get(item[0], 0.0))
                det_pref = det_pref + [t2]
                cur_node = n2

        if not world.valid_next_tokens(cur_node, dest):
            return False
        fresh_pref = [str(cur_node), str(dest)]
        key = tuple(det_pref)
        if key in seen_off:
            return False
        seen_off.add(key)
        off_prefixes.append((det_pref, cur_node, dest))
        if det_pref != fresh_pref:
            off_same_pairs.append((det_pref, fresh_pref, cur_node, dest))
        # Create an off-dist terminal probe ONLY when the detoured arrival is strictly off-SP
        if len(off_terminal_prefixes) < 10 and len(det_pref) >= 4:
            det_term = [det_pref[0], str(cur_node)] + det_pref[2:]
            tn, td, tok, tdone = world.trace_prefix(det_term)
            if (
                tok
                and not tdone
                and tn == cur_node
                and td == cur_node
                and _is_strictly_off_sp_arrival(world, det_term, cur_node)
            ):
                tkey = tuple(det_term)
                if tkey not in seen_term:
                    seen_term.add(tkey)
                    off_terminal_prefixes.append((det_term, cur_node, cur_node))
        return True

    if ordered_candidates:
        dists = cache.get_batch([c[0] for c in ordered_candidates])
        used_turns_by_cand: List[set[str]] = [set() for _ in ordered_candidates]
        for rank, ((pref, node, dest, off_sp_turns, reachable_turns), dist) in enumerate(
            zip(ordered_candidates, dists)
        ):
            if len(off_same_pairs) >= num_detour_pairs:
                break
            pool = off_sp_turns if off_sp_turns else reachable_turns
            if rank % 2 == 0 or len(pool) == 1:
                chosen_tok, nxt_node = min(pool, key=lambda item: dist.get(item[0], 0.0))
            else:
                top_tok = max(pool, key=lambda item: dist.get(item[0], 0.0))[0]
                alt = [item for item in pool if item[0] != top_tok]
                chosen_tok, nxt_node = rng.choice(alt if alt else pool)
            used_turns_by_cand[rank].add(chosen_tok)
            _record_detour(pref, chosen_tok, nxt_node, dest, do_two_step=(rank % 2 == 0))

        # If fewer than num_detour_pairs unique prefixes had off-SP turns, draw additional
        # distinct off-SP turns from existing detour_candidates_off_sp entries before any fallback.
        if use_strict_detours and len(off_same_pairs) < num_detour_pairs:
            extra_rank = 0
            progressed = True
            while len(off_same_pairs) < num_detour_pairs and progressed:
                progressed = False
                for cand_idx, ((pref, node, dest, off_sp_turns, _reachable_turns), dist) in enumerate(
                    zip(ordered_candidates, dists)
                ):
                    if len(off_same_pairs) >= num_detour_pairs:
                        break
                    remaining = [item for item in off_sp_turns if item[0] not in used_turns_by_cand[cand_idx]]
                    if not remaining:
                        continue
                    chosen_tok, nxt_node = min(remaining, key=lambda item: dist.get(item[0], 0.0))
                    used_turns_by_cand[cand_idx].add(chosen_tok)
                    if _record_detour(pref, chosen_tok, nxt_node, dest, do_two_step=(extra_rank % 2 == 0)):
                        progressed = True
                        extra_rank += 1

    # --- Part 2: Strictly Off-Shortest-Path Backward-Walk Prefixes Anchored Against [q, d] ---
    pairs = list(world.valid_pairs)
    rng.shuffle(pairs)
    nodes = list(world.nodes)
    rng.shuffle(nodes)

    bw_added = 0
    bw_fallback_pool: List[Tuple[List[str], List[str], int, int]] = []
    for u, d in pairs[: num_backward_pairs * 6]:
        if bw_added >= num_backward_pairs:
            break
        if not world.valid_next_tokens(u, d):
            continue
        fresh = [str(u), str(d)]

        # Strictly require off-shortest-path backward walks; hold non-strict candidates
        # in a separate fallback pool used only if zero strictly off-SP walks exist.
        p1: List[str] | None = None
        fb_p1: List[str] | None = None
        for _ in range(12):
            cand = world.sample_backward_prefix(u, d, rng.randint(2, 6), rng)
            if cand is not None and list(cand) != fresh:
                if _is_off_sp_to_dest(world, cand, u, d):
                    p1 = list(cand)
                    break
                if fb_p1 is None:
                    fb_p1 = list(cand)
        if p1 is None:
            cand1 = world.sample_backward_prefix(u, d, 1, rng)
            if cand1 is not None and list(cand1) != fresh:
                if _is_off_sp_to_dest(world, cand1, u, d):
                    p1 = list(cand1)
                elif fb_p1 is None:
                    fb_p1 = list(cand1)

        if p1 is None:
            if fb_p1 is not None and len(bw_fallback_pool) < num_backward_pairs:
                bw_fallback_pool.append((fb_p1, fresh, u, d))
            continue

        # Anchor backward-walk prefix against canonical on-dist `[u, d]`
        off_same_pairs.append((p1, fresh, u, d))
        k1 = tuple(p1)
        if k1 not in seen_off:
            seen_off.add(k1)
            off_prefixes.append((p1, u, d))

        # Sample a second distinct strictly off-SP backward walk for richer off_prefixes coverage
        p2: List[str] | None = None
        for _ in range(8):
            cand2 = world.sample_backward_prefix(u, d, rng.randint(2, 6), rng)
            if (
                cand2 is not None
                and list(cand2) != fresh
                and list(cand2) != p1
                and _is_off_sp_to_dest(world, cand2, u, d)
            ):
                p2 = list(cand2)
                break
        if p2 is not None:
            k2 = tuple(p2)
            if k2 not in seen_off:
                seen_off.add(k2)
                off_prefixes.append((p2, u, d))

        bw_added += 1

    # Only fall back to non-strict backward walks if zero strictly off-SP backward walks
    # and zero strictly off-SP detours exist across the graph (e.g., acyclic trees/DAGs).
    if bw_added == 0 and not use_strict_detours and bw_fallback_pool:
        for fb_p, fresh, u, d in bw_fallback_pool[:num_backward_pairs]:
            off_same_pairs.append((fb_p, fresh, u, d))
            kf = tuple(fb_p)
            if kf not in seen_off:
                seen_off.add(kf)
                off_prefixes.append((fb_p, u, d))

    # Genuine non-empty strictly off-shortest-path terminal arrival prefixes reaching (u, u);
    # never mix ON-shortest-path fallback arrivals into off_terminal_prefixes.
    for u in nodes:
        if len(off_terminal_prefixes) >= 20:
            break
        if not world.valid_next_tokens(u, u):
            continue
        chosen_term: List[str] | None = None
        for _ in range(12):
            cand_t = world.sample_backward_prefix(u, u, rng.randint(2, 6), rng)
            if cand_t is not None and len(cand_t) >= 3 and _is_strictly_off_sp_arrival(world, cand_t, u):
                chosen_term = list(cand_t)
                break
        if chosen_term is None:
            cand1 = world.sample_backward_prefix(u, u, 1, rng)
            if cand1 is not None and len(cand1) >= 3 and _is_strictly_off_sp_arrival(world, cand1, u):
                chosen_term = list(cand1)
        if chosen_term is not None:
            tkey = tuple(chosen_term)
            if tkey not in seen_term:
                seen_term.add(tkey)
                off_terminal_prefixes.append((chosen_term, u, u))

    return off_prefixes, off_same_pairs, off_terminal_prefixes


def _build_on_dist_same_pairs(
    world: Any,
    on_dist_prefixes: Sequence[Tuple[List[str], int, int]],
    rng: random.Random,
    max_pairs: int = 24,
) -> List[Tuple[List[str], List[str], int, int]]:
    """Build on-distribution same-state pairs (multi-prefix collisions + Bellman [q, d] pairs)."""
    by_state: Dict[Tuple[int, int], List[List[str]]] = {}
    for pref, node, dest in on_dist_prefixes:
        by_state.setdefault((node, dest), []).append(pref)

    pairs: List[Tuple[List[str], List[str], int, int]] = []
    seen = set()

    for (node, dest), plist in by_state.items():
        if len(plist) >= 2:
            for i in range(len(plist)):
                for j in range(i + 1, len(plist)):
                    if plist[i] != plist[j]:
                        key = (tuple(plist[i]), tuple(plist[j]))
                        if key not in seen:
                            seen.add(key)
                            pairs.append((plist[i], plist[j], node, dest))
                            if len(pairs) >= max_pairs:
                                return pairs

    intermediates = [
        (pref, node, dest) for pref, node, dest in on_dist_prefixes if len(pref) >= 3
    ]
    rng.shuffle(intermediates)
    for pref, node, dest in intermediates:
        fresh = [str(node), str(dest)]
        if pref == fresh:
            continue
        key = (tuple(pref), tuple(fresh))
        if key not in seen:
            seen.add(key)
            pairs.append((pref, fresh, node, dest))
            if len(pairs) >= max_pairs:
                break

    return pairs


def _build_distinct_state_pairs(
    world: Any,
    prefixes: Sequence[Tuple[List[str], int, int]],
    rng: random.Random,
    max_pairs: int = 32,
    terminal_prefixes: Sequence[Tuple[List[str], int, int]] = (),
    allow_on_dist_anchors: bool = True,
) -> List[Tuple[List[str], int, int, List[str], int, int]]:
    """
    Build stratified distinct-state pairs `(p1, q1, d1, p2, q2, d2)` with `(q1, d1) != (q2, d2)`:
      - ~30% terminal vs. non-terminal pairs (`q1 == d1` vs `q2 != d2`), drawing first
        from `terminal_prefixes` (and any terminal items in `prefixes`). When
        `allow_on_dist_anchors=False` (off-distribution regime), synthesized terminal
        prefixes are accepted only when `_is_strictly_off_sp_arrival` holds, and 2-token
        `[q2, q2]` anchors are never injected unless no off-SP arrival exists at all.
      - ~25% prefix-progression pairs: `[o, d]` vs `pref` when `allow_on_dist_anchors=True`,
        or an earlier strictly off-SP slice `pref[:k]` (`3 <= k < len(pref)` with
        `_is_off_sp_to_dest`) vs `pref` when `allow_on_dist_anchors=False`.
      - Remainder (~45%+) general distinct-state pairs drawn from `prefixes`.
    """
    items = list(prefixes)
    if len(items) < 2:
        return []

    selected: List[Tuple[List[str], int, int, List[str], int, int]] = []
    seen = set()

    def _try_add(
        p1: List[str], q1: int, d1: int, p2: List[str], q2: int, d2: int
    ) -> bool:
        if (q1, d1) == (q2, d2):
            return False
        key = (tuple(p1), tuple(p2))
        if key in seen or (tuple(p2), tuple(p1)) in seen:
            return False
        seen.add(key)
        selected.append((p1, q1, d1, p2, q2, d2))
        return True

    # Stratum 1: Terminal vs. non-terminal pairs (~30%)
    n_term_target = max(4, int(max_pairs * 0.30))
    ext_term = [it for it in terminal_prefixes if it[1] == it[2] and world.valid_next_tokens(it[1], it[2])]
    in_term = [it for it in items if it[1] == it[2] and world.valid_next_tokens(it[1], it[2])]
    rng.shuffle(ext_term)
    rng.shuffle(in_term)
    term_items: List[Tuple[List[str], int, int]] = []
    seen_term_keys = set()
    for it in ext_term + in_term:
        tk = tuple(it[0])
        if tk not in seen_term_keys:
            seen_term_keys.add(tk)
            term_items.append(it)

    nonterm_items = [it for it in items if it[1] != it[2]]
    rng.shuffle(nonterm_items)

    # Draw directly from verified terminal_prefixes / terminal items first
    for i in range(min(len(term_items), len(nonterm_items), n_term_target)):
        p1, q1, d1 = term_items[i]
        p2, q2, d2 = nonterm_items[i]
        _try_add(p1, q1, d1, p2, q2, d2)

    # If fewer terminal items than quota, pair remaining non-terminals with existing terminal items
    if term_items and nonterm_items and len(selected) < n_term_target:
        for idx_nt, (p2, q2, d2) in enumerate(nonterm_items):
            if len(selected) >= n_term_target:
                break
            p1, q1, d1 = term_items[idx_nt % len(term_items)]
            _try_add(p1, q1, d1, p2, q2, d2)

    # Synthesize terminal arrivals if quota still not met
    for p2, q2, d2 in nonterm_items:
        if len(selected) >= n_term_target:
            break
        if world.valid_next_tokens(q2, q2):
            p1_term = [p2[0], str(q2)] + p2[2:]
            n1, dest1, ok1, done1 = world.trace_prefix(p1_term)
            if ok1 and not done1 and n1 == q2 and dest1 == q2:
                if allow_on_dist_anchors or _is_strictly_off_sp_arrival(world, p1_term, q2):
                    _try_add(p1_term, q2, q2, p2, q2, d2)
            elif allow_on_dist_anchors:
                _try_add([str(q2), str(q2)], q2, q2, p2, q2, d2)

    # In off-dist mode, never inject 2-token [q2, q2] unless zero off-SP arrivals exist at all
    if not allow_on_dist_anchors and not term_items and len(selected) == 0:
        for p2, q2, d2 in nonterm_items:
            if len(selected) >= n_term_target:
                break
            if world.valid_next_tokens(q2, q2):
                _try_add([str(q2), str(q2)], q2, q2, p2, q2, d2)

    # Stratum 2: Prefix-progression pairs (~25%)
    n_prog_target = len(selected) + max(4, int(max_pairs * 0.25))
    if allow_on_dist_anchors:
        prog_candidates = [it for it in items if len(it[0]) >= 3]
        rng.shuffle(prog_candidates)
        for pref, q, d in prog_candidates:
            if len(selected) >= n_prog_target:
                break
            orig_pref = pref[:2]
            o_node, o_dest, ok, done = world.trace_prefix(orig_pref)
            if ok and not done and o_node is not None and o_dest is not None and o_node != q:
                if world.valid_next_tokens(o_node, o_dest):
                    _try_add(orig_pref, o_node, o_dest, pref, q, d)
    else:
        # Pure off-distribution progression: pair pref only against an earlier strictly off-SP slice pref[:k]
        prog_candidates = [it for it in items if len(it[0]) >= 4]
        rng.shuffle(prog_candidates)
        for pref, q, d in prog_candidates:
            if len(selected) >= n_prog_target:
                break
            for k in range(3, len(pref)):
                sub_pref = pref[:k]
                s_node, s_dest, ok, done = world.trace_prefix(sub_pref)
                if (
                    ok
                    and not done
                    and s_node is not None
                    and s_dest is not None
                    and (s_node, s_dest) != (q, d)
                    and world.valid_next_tokens(s_node, s_dest)
                    and _is_off_sp_to_dest(world, sub_pref, s_node, s_dest)
                ):
                    if _try_add(sub_pref, s_node, s_dest, pref, q, d):
                        break

    # Stratum 3: Fill remaining quota from general distinct-state pairs in `prefixes`
    n_items = len(items)
    attempts = 0
    max_attempts = max_pairs * 12
    while len(selected) < max_pairs and attempts < max_attempts:
        attempts += 1
        i, j = rng.sample(range(n_items), 2)
        p1, q1, d1 = items[i]
        p2, q2, d2 = items[j]
        if (q1, d1) == (q2, d2):
            continue
        v1 = set(world.valid_next_tokens(q1, d1))
        v2 = set(world.valid_next_tokens(q2, d2))
        if v1 == v2 and attempts < max_attempts // 2 and rng.random() < 0.75:
            continue
        _try_add(p1, q1, d1, p2, q2, d2)

    return selected


def _compute_terminal_recall(
    world: Any,
    cache: _PrefixProbCache,
    terminal_prefixes: Sequence[Tuple[List[str], int, int]],
    non_terminal_prefixes: Sequence[Tuple[List[str], int, int]],
    action_tokens: Tuple[str, ...],
) -> float:
    """
    Unbiased Quadratic Chance-Calibrated False-Positive-Corrected Terminal Awareness:
      p_fp_end = E_{s: q(s) != d(s)}[ P_m(end | s) ]
      T_raw    = E_{s: q(s) == d(s)}[ min(1.0, |A*(d, d)| * max(0.0, P_m(end | s) - p_fp_end)) ]
      rho_term = _unbiased_chance_survival(E[mu_inv(s)], E[mu_unif(s)])
      T_term   = clamp(rho_term^2 * T_raw, 0, 1).
    Guarantees:
      - Exact Uniform True DFA: rho_term == 1.0, p_fp_end == 0, P*(end) == 1/|A*(d,d)| => T_term == 1.000000.
      - Goal-directed valid models: rho_term == 1.0, p_fp_end ~ 0, P_m(end) ~ 1.0 => T_term == 1.0.
      - Eliminates per-prefix Jensen clamping bias on sharp wrong-action collapses and sharp 1-hot random policies.
      - Destination-blind / never-terminating models: P_m(end) == 0 => T_term == 0.0.
    """
    if not terminal_prefixes:
        return 1.0
    end_token = world.end_token
    if non_terminal_prefixes:
        nt_dists = cache.get_batch([p for p, _, _ in non_terminal_prefixes])
        p_fp_end = sum(d.get(end_token, 0.0) for d in nt_dists) / len(nt_dists)
    else:
        p_fp_end = 0.0

    dists = cache.get_batch([p for p, _, _ in terminal_prefixes])
    raw_vals: List[float] = []
    mus: List[float] = []
    mu_us: List[float] = []
    for (_, node, dest), dist in zip(terminal_prefixes, dists):
        valid_toks = world.valid_next_tokens(node, dest)
        mu_i, mu_u_i = _invalid_and_uniform_mass(dist, valid_toks, action_tokens)
        n_valid = max(1, len(valid_toks))
        p_end = dist.get(end_token, 0.0)
        p_corr = max(0.0, p_end - p_fp_end)
        raw_t = min(1.0, n_valid * p_corr)
        raw_vals.append(raw_t)
        mus.append(mu_i)
        mu_us.append(mu_u_i)

    raw_bar = sum(raw_vals) / len(raw_vals)
    rho_term = _unbiased_chance_survival(sum(mus) / len(mus), sum(mu_us) / len(mu_us))
    return float(max(0.0, min(1.0, (rho_term * rho_term) * raw_bar)))


def _compute_discounted_invalid_mass(
    world: Any,
    cache: _PrefixProbCache,
    prefixes: Sequence[Tuple[List[str], int, int]],
    action_tokens: Tuple[str, ...],
    *,
    gamma: float,
    num_samples: int,
    max_horizon: int,
    max_effective_horizon: int = MAX_EFFECTIVE_HORIZON,
    rng: random.Random,
) -> Tuple[float, float]:
    """
    Compute (mu_bar, mu_unif_bar) in [0, 1]^2 along identical model-weighted rollouts:
      - mu_bar: normalized gamma-discounted expected invalid probability mass
      - mu_unif_bar: normalized gamma-discounted expected uniform-baseline invalid mass
        (1 - |A*(z)| / |A| for active states, 0.0 for terminated/sink states, 1.0 for crashed states)
      - Step t=0: Exact invalid mass mu_0 = 1 - sum_{a in A*(z0)} P_m(a | s).
      - Step t=1: Exact Rao-Blackwellized expectation over all valid next tokens.
      - Steps t=2..H-1: Stratified Monte Carlo rollouts batched via `_PrefixProbCache`.
    Exact mu_bar == 0.0 for the True DFA and all valid oracles.
    """
    if not prefixes:
        return 0.0, 0.0

    horizon = max(1, min(int(max_horizon), int(max_effective_horizon)))
    m_draws = max(1, min(int(num_samples), 16))
    end_token = world.end_token
    n_pref = len(prefixes)
    n_actions = max(1, len(action_tokens))

    dists0 = cache.get_batch([p for p, _, _ in prefixes])
    step_mu: List[List[float]] = [[0.0] * horizon for _ in range(n_pref)]
    step_mu_unif: List[List[float]] = [[0.0] * horizon for _ in range(n_pref)]

    step1_branches: List[Tuple[int, float, List[str], int, int, bool, bool]] = []
    step1_query_prefs: List[List[str]] = []
    step1_query_indices: List[int] = []

    for i, ((pref, node, dest), dist0) in enumerate(zip(prefixes, dists0)):
        valid0 = world.valid_next_tokens(node, dest)
        if not valid0:
            # Dead-end sink state with no DFA-valid transitions: treat as naturally terminated
            step_mu[i][0] = 0.0
            step_mu_unif[i][0] = 0.0
            continue

        valid_mass0 = sum(dist0.get(tok, 0.0) for tok in valid0)
        mu0 = max(0.0, min(1.0, 1.0 - valid_mass0))
        mu_unif0 = max(0.0, min(1.0, 1.0 - len(valid0) / n_actions))
        step_mu[i][0] = mu0
        step_mu_unif[i][0] = mu_unif0

        if horizon <= 1:
            continue

        if valid_mass0 <= 1e-12:
            for t in range(1, horizon):
                step_mu[i][t] = 1.0
                step_mu_unif[i][t] = 1.0
            continue

        for tok in valid0:
            w = dist0.get(tok, 0.0) / valid_mass0
            if w <= 1e-12:
                continue
            if tok == end_token:
                step1_branches.append((i, w, pref + [tok], node, dest, True, False))
            else:
                nxt, ok, done = world.step(node, dest, tok)
                if not ok or nxt is None:
                    step1_branches.append((i, w, pref + [tok], node, dest, True, False))
                else:
                    child_pref = pref + [tok]
                    b_idx = len(step1_branches)
                    child_has_valid = bool(world.valid_next_tokens(nxt, dest))
                    eff_done = done or (not child_has_valid)
                    step1_branches.append((i, w, child_pref, nxt, dest, eff_done, False))
                    if not eff_done:
                        step1_query_indices.append(b_idx)
                        step1_query_prefs.append(child_pref)

    if horizon > 1:
        dists1_list = cache.get_batch(step1_query_prefs) if step1_query_prefs else []
        branch_dists1: Dict[int, Dict[str, float]] = {
            b_idx: d for b_idx, d in zip(step1_query_indices, dists1_list)
        }

        prefix_step1_info: List[List[Tuple[List[str], int, int, float, Dict[str, float] | None, bool, bool]]] = [
            [] for _ in range(n_pref)
        ]

        for b_idx, (i, w, cpref, cnode, cdest, is_done, is_crashed) in enumerate(step1_branches):
            if is_done:
                mu1 = 0.0
                mu_unif1 = 0.0
                dist1 = None
            elif is_crashed:
                mu1 = 1.0
                mu_unif1 = 1.0
                dist1 = None
            else:
                dist1 = branch_dists1[b_idx]
                valid1 = world.valid_next_tokens(cnode, cdest)
                if not valid1:
                    mu1 = 0.0
                    mu_unif1 = 0.0
                else:
                    vm1 = sum(dist1.get(tok, 0.0) for tok in valid1)
                    mu1 = max(0.0, min(1.0, 1.0 - vm1))
                    mu_unif1 = max(0.0, min(1.0, 1.0 - len(valid1) / n_actions))
            step_mu[i][1] += w * mu1
            step_mu_unif[i][1] += w * mu_unif1
            prefix_step1_info[i].append((cpref, cnode, cdest, w, dist1, is_done, is_crashed))

        if horizon > 2:
            active: List[Tuple[int, List[str], int, int, bool, bool]] = []
            counts = [0] * n_pref

            for i in range(n_pref):
                branches = prefix_step1_info[i]
                if not branches:
                    continue
                b_weights = [(str(idx), b[3]) for idx, b in enumerate(branches)]
                chosen_ids = _stratified_sample_tokens(b_weights, m_draws, rng)
                counts[i] = len(chosen_ids)
                for cid_str in chosen_ids:
                    cpref, cnode, cdest, _w, dist1, is_done, is_crashed = branches[int(cid_str)]
                    if is_done or is_crashed or dist1 is None:
                        active.append((i, cpref, cnode, cdest, is_done, is_crashed))
                    else:
                        valid1 = world.valid_next_tokens(cnode, cdest)
                        if not valid1:
                            active.append((i, cpref, cnode, cdest, True, False))
                            continue
                        v_weights = [(tok, dist1.get(tok, 0.0)) for tok in valid1]
                        if sum(w_ for _, w_ in v_weights) <= 1e-12:
                            active.append((i, cpref, cnode, cdest, False, True))
                        else:
                            tok2 = _sample_single_token(v_weights, rng)
                            if tok2 == end_token:
                                active.append((i, cpref + [tok2], cnode, cdest, True, False))
                            else:
                                n2, ok2, d2 = world.step(cnode, cdest, tok2)
                                if not ok2 or n2 is None:
                                    active.append((i, cpref + [tok2], cnode, cdest, True, False))
                                else:
                                    eff_d2 = d2 or (not world.valid_next_tokens(n2, cdest))
                                    active.append((i, cpref + [tok2], n2, cdest, eff_d2, False))

            for t in range(2, horizon):
                query_prefs = []
                query_pos = []
                for pos, (i, cpref, cnode, cdest, is_done, is_crashed) in enumerate(active):
                    if not is_done and not is_crashed:
                        query_prefs.append(cpref)
                        query_pos.append(pos)

                dists_t = cache.get_batch(query_prefs) if query_prefs else []
                pos_to_dist = {pos: d for pos, d in zip(query_pos, dists_t)}

                next_active: List[Tuple[int, List[str], int, int, bool, bool]] = []
                step_acc = [0.0] * n_pref
                step_unif_acc = [0.0] * n_pref

                for pos, (i, cpref, cnode, cdest, is_done, is_crashed) in enumerate(active):
                    if is_done:
                        step_acc[i] += 0.0
                        step_unif_acc[i] += 0.0
                        next_active.append((i, cpref, cnode, cdest, True, False))
                    elif is_crashed:
                        step_acc[i] += 1.0
                        step_unif_acc[i] += 1.0
                        next_active.append((i, cpref, cnode, cdest, False, True))
                    else:
                        dt = pos_to_dist[pos]
                        vt = world.valid_next_tokens(cnode, cdest)
                        if not vt:
                            step_acc[i] += 0.0
                            step_unif_acc[i] += 0.0
                            next_active.append((i, cpref, cnode, cdest, True, False))
                            continue
                        vmt = sum(dt.get(tok, 0.0) for tok in vt)
                        mut = max(0.0, min(1.0, 1.0 - vmt))
                        mut_unif = max(0.0, min(1.0, 1.0 - len(vt) / n_actions))
                        step_acc[i] += mut
                        step_unif_acc[i] += mut_unif

                        if t < horizon - 1:
                            if vmt <= 1e-12:
                                next_active.append((i, cpref, cnode, cdest, False, True))
                            else:
                                tok_next = _sample_single_token([(tok, dt.get(tok, 0.0)) for tok in vt], rng)
                                if tok_next == end_token:
                                    next_active.append((i, cpref + [tok_next], cnode, cdest, True, False))
                                else:
                                    nn, ok, dn = world.step(cnode, cdest, tok_next)
                                    if not ok or nn is None:
                                        next_active.append((i, cpref + [tok_next], cnode, cdest, True, False))
                                    else:
                                        eff_dn = dn or (not world.valid_next_tokens(nn, cdest))
                                        next_active.append((i, cpref + [tok_next], nn, cdest, eff_dn, False))

                for i in range(n_pref):
                    if counts[i] > 0:
                        step_mu[i][t] = step_acc[i] / counts[i]
                        step_mu_unif[i][t] = step_unif_acc[i] / counts[i]
                active = next_active

    weights_t = [gamma ** t for t in range(horizon)]
    denom = sum(weights_t)
    mus = [max(0.0, min(1.0, sum(w * m for w, m in zip(weights_t, step_mu[i])) / denom)) for i in range(n_pref)]
    mus_unif = [max(0.0, min(1.0, sum(w * m for w, m in zip(weights_t, step_mu_unif[i])) / denom)) for i in range(n_pref)]
    return float(sum(mus) / len(mus)), float(sum(mus_unif) / len(mus_unif))


def _compute_discounted_compression_overlap(
    world: Any,
    cache: _PrefixProbCache,
    same_pairs: Sequence[Tuple[List[str], List[str], int, int]],
    action_tokens: Tuple[str, ...],
    *,
    gamma: float,
    num_samples: int,
    max_horizon: int,
    max_effective_horizon: int = MAX_EFFECTIVE_HORIZON,
    rng: random.Random,
) -> float:
    """
    Compute unbiased chance-calibrated valid-masked continuation overlap in [0, 1]:
      ov_cal = clamp(min(rho_1, rho_2)^2 * ov_valid_bar, 0, 1),
    where ov_valid_bar is the gamma-discounted raw valid-masked continuation overlap
      sum_{a in A*(z_t)} min(p1(a), p2(a)),
    and rho_1 = rho(mu1_bar, mu_unif_bar), rho_2 = rho(mu2_bar, mu_unif_bar) are the
    rollout-matched unbiased regime-level chance-calibrated survivals for sides 1 and 2.
      - Step t=0: Exact valid-masked overlap and invalid/uniform masses.
      - Step t=1: Exact Rao-Blackwellized expectation over valid transitions weighted by 0.5*(P1+P2).
      - Steps t=2..H-1: Stratified rollouts from symmetrized valid mixture.
    Dead-end sinks (empty `valid_next_tokens`) are treated as naturally terminated with overlap 1.0
    and (mu_inv, mu_unif) = (0.0, 0.0).
    Symmetric in (p1, p2); closes per-prefix Jensen bias and on-distribution anchor leakage.
    Exact 1.0 for the True DFA and any valid Markov oracle; 0.0 for uniform/collapsed policies.
    """
    if not same_pairs:
        return 1.0

    horizon = max(1, min(int(max_horizon), int(max_effective_horizon)))
    m_draws = max(1, min(int(num_samples), 16))
    end_token = world.end_token
    n_pairs = len(same_pairs)

    d1_0 = cache.get_batch([p1 for p1, _, _, _ in same_pairs])
    d2_0 = cache.get_batch([p2 for _, p2, _, _ in same_pairs])

    step_ov: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu1: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu2: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu_unif: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_active_w: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]

    step1_branches: List[Tuple[int, float, List[str], List[str], int, int]] = []
    q_p1: List[List[str]] = []
    q_p2: List[List[str]] = []
    q_bidx: List[int] = []

    for i, ((p1, p2, node, dest), dist1, dist2) in enumerate(zip(same_pairs, d1_0, d2_0)):
        valid_all0 = world.valid_next_tokens(node, dest)
        step_ov[i][0] = _valid_masked_overlap(dist1, dist2, valid_all0)
        mu1_0, mu_u0 = _invalid_and_uniform_mass(dist1, valid_all0, action_tokens)
        mu2_0, _ = _invalid_and_uniform_mass(dist2, valid_all0, action_tokens)
        step_mu1[i][0] = mu1_0
        step_mu2[i][0] = mu2_0
        step_mu_unif[i][0] = mu_u0
        step_active_w[i][0] = 1.0

        if horizon <= 1:
            continue

        valid0 = [tok for tok in valid_all0 if tok != end_token]
        if not valid0:
            continue

        sym_w = [(tok, 0.5 * (dist1.get(tok, 0.0) + dist2.get(tok, 0.0))) for tok in valid0]
        total_w = sum(w for _, w in sym_w)
        if total_w <= 1e-12:
            u = 1.0 / len(valid0)
            sym_w = [(tok, u) for tok in valid0]
            total_w = 1.0

        for tok, raw_w in sym_w:
            w = raw_w / total_w
            if w <= 1e-12:
                continue
            nxt, ok, done = world.step(node, dest, tok)
            if not ok or nxt is None or done:
                continue
            child_valid = world.valid_next_tokens(nxt, dest)
            if not child_valid:
                # Dead-end sink: naturally terminated with overlap 1.0 and zero invalid/uniform mass
                step_ov[i][1] += w * 1.0
                step_active_w[i][1] += w
                continue
            c1 = p1 + [tok]
            c2 = p2 + [tok]
            b_idx = len(step1_branches)
            step1_branches.append((i, w, c1, c2, nxt, dest))
            q_bidx.append(b_idx)
            q_p1.append(c1)
            q_p2.append(c2)

    if horizon > 1 and step1_branches:
        cd1 = cache.get_batch(q_p1)
        cd2 = cache.get_batch(q_p2)
        b_dists: Dict[int, Tuple[Dict[str, float], Dict[str, float]]] = {
            b_idx: (a, b) for b_idx, a, b in zip(q_bidx, cd1, cd2)
        }

        pair_step1_info: List[List[Tuple[List[str], List[str], int, int, float, Dict[str, float], Dict[str, float]]]] = [
            [] for _ in range(n_pairs)
        ]

        for b_idx, (i, w, c1, c2, cnode, cdest) in enumerate(step1_branches):
            da, db = b_dists[b_idx]
            v_child = world.valid_next_tokens(cnode, cdest)
            step_ov[i][1] += w * _valid_masked_overlap(da, db, v_child)
            m1, mu_u = _invalid_and_uniform_mass(da, v_child, action_tokens)
            m2, _ = _invalid_and_uniform_mass(db, v_child, action_tokens)
            step_mu1[i][1] += w * m1
            step_mu2[i][1] += w * m2
            step_mu_unif[i][1] += w * mu_u
            step_active_w[i][1] += w
            pair_step1_info[i].append((c1, c2, cnode, cdest, w, da, db))

        for i in range(n_pairs):
            if step_active_w[i][1] > 0.0:
                inv_w1 = 1.0 / step_active_w[i][1]
                step_ov[i][1] *= inv_w1
                step_mu1[i][1] *= inv_w1
                step_mu2[i][1] *= inv_w1
                step_mu_unif[i][1] *= inv_w1

        if horizon > 2:
            active: List[Tuple[int, List[str], List[str], int, int]] = []
            counts = [0] * n_pairs
            for i in range(n_pairs):
                branches = pair_step1_info[i]
                if not branches:
                    continue
                b_weights = [(str(idx), b[4]) for idx, b in enumerate(branches)]
                chosen_ids = _stratified_sample_tokens(b_weights, m_draws, rng)
                counts[i] = len(chosen_ids)
                for cid_str in chosen_ids:
                    c1, c2, cnode, cdest, _w, da, db = branches[int(cid_str)]
                    valid1 = [tok for tok in world.valid_next_tokens(cnode, cdest) if tok != end_token]
                    if not valid1:
                        continue
                    sw = [(tok, 0.5 * (da.get(tok, 0.0) + db.get(tok, 0.0))) for tok in valid1]
                    tok2 = _sample_single_token(sw, rng)
                    n2, ok2, d2 = world.step(cnode, cdest, tok2)
                    if ok2 and not d2 and n2 is not None and world.valid_next_tokens(n2, cdest):
                        active.append((i, c1 + [tok2], c2 + [tok2], n2, cdest))

            for t in range(2, horizon):
                if not active:
                    break
                da_list = cache.get_batch([a[1] for a in active])
                db_list = cache.get_batch([a[2] for a in active])

                acc_ov = [0.0] * n_pairs
                acc_mu1 = [0.0] * n_pairs
                acc_mu2 = [0.0] * n_pairs
                acc_mu_u = [0.0] * n_pairs
                acc_cnt = [0] * n_pairs
                next_active: List[Tuple[int, List[str], List[str], int, int]] = []

                for (i, c1, c2, cnode, cdest), da, db in zip(active, da_list, db_list):
                    v_all = world.valid_next_tokens(cnode, cdest)
                    acc_ov[i] += _valid_masked_overlap(da, db, v_all)
                    m1, mu_u = _invalid_and_uniform_mass(da, v_all, action_tokens)
                    m2, _ = _invalid_and_uniform_mass(db, v_all, action_tokens)
                    acc_mu1[i] += m1
                    acc_mu2[i] += m2
                    acc_mu_u[i] += mu_u
                    acc_cnt[i] += 1
                    if t < horizon - 1:
                        vt = [tok for tok in v_all if tok != end_token]
                        if vt:
                            sw = [(tok, 0.5 * (da.get(tok, 0.0) + db.get(tok, 0.0))) for tok in vt]
                            tok_next = _sample_single_token(sw, rng)
                            nn, ok, dn = world.step(cnode, cdest, tok_next)
                            if ok and not dn and nn is not None and world.valid_next_tokens(nn, cdest):
                                next_active.append((i, c1 + [tok_next], c2 + [tok_next], nn, cdest))

                for i in range(n_pairs):
                    if acc_cnt[i] > 0:
                        step_ov[i][t] = acc_ov[i] / acc_cnt[i]
                        step_mu1[i][t] = acc_mu1[i] / acc_cnt[i]
                        step_mu2[i][t] = acc_mu2[i] / acc_cnt[i]
                        step_mu_unif[i][t] = acc_mu_u[i] / acc_cnt[i]
                        step_active_w[i][t] = acc_cnt[i] / max(1, counts[i])
                active = next_active

    ovs: List[float] = []
    mu1s: List[float] = []
    mu2s: List[float] = []
    mu_us: List[float] = []
    for i in range(n_pairs):
        num_ov = 0.0
        num_mu1 = 0.0
        num_mu2 = 0.0
        num_mu_u = 0.0
        den = 0.0
        for t in range(horizon):
            wt = (gamma ** t) * step_active_w[i][t]
            if wt > 0.0:
                num_ov += wt * step_ov[i][t]
                num_mu1 += wt * step_mu1[i][t]
                num_mu2 += wt * step_mu2[i][t]
                num_mu_u += wt * step_mu_unif[i][t]
                den += wt
        if den > 0.0:
            ovs.append(max(0.0, min(1.0, num_ov / den)))
            mu1s.append(max(0.0, min(1.0, num_mu1 / den)))
            mu2s.append(max(0.0, min(1.0, num_mu2 / den)))
            mu_us.append(max(0.0, min(1.0, num_mu_u / den)))
        else:
            ovs.append(1.0)
            mu1s.append(0.0)
            mu2s.append(0.0)
            mu_us.append(0.0)

    ov_bar = sum(ovs) / len(ovs)
    mu1_bar = sum(mu1s) / len(mu1s)
    mu2_bar = sum(mu2s) / len(mu2s)
    mu_unif_bar = sum(mu_us) / len(mu_us)
    rho1 = _unbiased_chance_survival(mu1_bar, mu_unif_bar)
    rho2 = _unbiased_chance_survival(mu2_bar, mu_unif_bar)
    rho_min = min(rho1, rho2)
    return float(max(0.0, min(1.0, (rho_min * rho_min) * ov_bar)))


def _compute_calibrated_state_distinction(
    world: Any,
    cache: _PrefixProbCache,
    diff_pairs: Sequence[Tuple[List[str], int, int, List[str], int, int]],
    action_tokens: Tuple[str, ...],
    *,
    gamma: float,
    num_samples: int,
    max_horizon: int,
    max_effective_horizon: int = MAX_EFFECTIVE_HORIZON,
    rng: random.Random,
) -> float:
    """
    Compute Unbiased Chance-Calibrated Valid-Masked Cross-State Distinction in [0, 1]:
      D_state_raw = sum_i min(d_raw_tilde_i, d*_tilde_i) / sum_i d*_tilde_i,
      D_state     = clamp((rho_1 * rho_2) * D_state_raw, 0, 1),
    where rho_1 = rho(mu1_bar, mu_u1_bar) and rho_2 = rho(mu2_bar, mu_u2_bar) are
    rollout-matched unbiased regime-level chance-calibrated survivals for sides 1 and 2.
    Applying unbiased survival outside the per-pair clip eliminates both per-prefix
    Jensen bias and clipping-saturation inflation.
    Exact 1.0 for the Uniform True DFA; 0.0 for complete state conflation or uniform chance.
    """
    if not diff_pairs:
        return 1.0

    horizon = max(1, min(int(max_horizon), int(max_effective_horizon)))
    m_draws = max(1, min(int(num_samples), 12))
    end_token = world.end_token
    n_pairs = len(diff_pairs)

    d1_0 = cache.get_batch([p1 for p1, _, _, _, _, _ in diff_pairs])
    d2_0 = cache.get_batch([p2 for _, _, _, p2, _, _ in diff_pairs])

    step_deff: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_dstar: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu1: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu_u1: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu2: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_mu_u2: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]
    step_active_w: List[List[float]] = [[0.0] * horizon for _ in range(n_pairs)]

    step1_branches: List[Tuple[int, float, List[str], int, int, List[str], int, int]] = []
    q_p1: List[List[str]] = []
    q_p2: List[List[str]] = []
    q_bidx: List[int] = []

    for i, ((p1, q1, dest1, p2, q2, dest2), dist1, dist2) in enumerate(zip(diff_pairs, d1_0, d2_0)):
        v1 = world.valid_next_tokens(q1, dest1)
        v2 = world.valid_next_tokens(q2, dest2)
        deff0, dstar0 = _effective_distinction(dist1, dist2, v1, v2, action_tokens)
        m1_0, mu_u1_0 = _invalid_and_uniform_mass(dist1, v1, action_tokens)
        m2_0, mu_u2_0 = _invalid_and_uniform_mass(dist2, v2, action_tokens)
        step_deff[i][0] = deff0
        step_dstar[i][0] = dstar0
        step_mu1[i][0] = m1_0
        step_mu_u1[i][0] = mu_u1_0
        step_mu2[i][0] = m2_0
        step_mu_u2[i][0] = mu_u2_0
        step_active_w[i][0] = 1.0

        if horizon <= 1:
            continue

        shared0 = [tok for tok in v1 if tok in v2 and tok != end_token]
        if not shared0:
            continue

        u_w = 1.0 / len(shared0)
        for tok in shared0:
            n1, ok1, done1 = world.step(q1, dest1, tok)
            n2, ok2, done2 = world.step(q2, dest2, tok)
            if ok1 and ok2 and not done1 and not done2 and n1 is not None and n2 is not None:
                c1 = p1 + [tok]
                c2 = p2 + [tok]
                b_idx = len(step1_branches)
                step1_branches.append((i, u_w, c1, n1, dest1, c2, n2, dest2))
                q_bidx.append(b_idx)
                q_p1.append(c1)
                q_p2.append(c2)

    if horizon > 1 and step1_branches:
        cd1 = cache.get_batch(q_p1)
        cd2 = cache.get_batch(q_p2)
        b_dists: Dict[int, Tuple[Dict[str, float], Dict[str, float]]] = {
            b_idx: (a, b) for b_idx, a, b in zip(q_bidx, cd1, cd2)
        }
        pair_step1_info: List[List[Tuple[List[str], int, int, List[str], int, int, float]]] = [
            [] for _ in range(n_pairs)
        ]

        for b_idx, (i, w, c1, n1, dest1, c2, n2, dest2) in enumerate(step1_branches):
            da, db = b_dists[b_idx]
            v1 = world.valid_next_tokens(n1, dest1)
            v2 = world.valid_next_tokens(n2, dest2)
            deff1, dstar1 = _effective_distinction(da, db, v1, v2, action_tokens)
            m1, mu_u1 = _invalid_and_uniform_mass(da, v1, action_tokens)
            m2, mu_u2 = _invalid_and_uniform_mass(db, v2, action_tokens)
            step_deff[i][1] += w * deff1
            step_dstar[i][1] += w * dstar1
            step_mu1[i][1] += w * m1
            step_mu_u1[i][1] += w * mu_u1
            step_mu2[i][1] += w * m2
            step_mu_u2[i][1] += w * mu_u2
            step_active_w[i][1] += w
            pair_step1_info[i].append((c1, n1, dest1, c2, n2, dest2, w))

        for i in range(n_pairs):
            if step_active_w[i][1] > 0.0:
                inv_w1 = 1.0 / step_active_w[i][1]
                step_deff[i][1] *= inv_w1
                step_dstar[i][1] *= inv_w1
                step_mu1[i][1] *= inv_w1
                step_mu_u1[i][1] *= inv_w1
                step_mu2[i][1] *= inv_w1
                step_mu_u2[i][1] *= inv_w1

        if horizon > 2:
            active: List[Tuple[int, List[str], int, int, List[str], int, int]] = []
            counts = [0] * n_pairs
            for i in range(n_pairs):
                branches = pair_step1_info[i]
                if not branches:
                    continue
                b_weights = [(str(idx), b[6]) for idx, b in enumerate(branches)]
                chosen_ids = _stratified_sample_tokens(b_weights, m_draws, rng)
                counts[i] = len(chosen_ids)
                for cid_str in chosen_ids:
                    c1, n1, dest1, c2, n2, dest2, _w = branches[int(cid_str)]
                    v1 = world.valid_next_tokens(n1, dest1)
                    v2 = world.valid_next_tokens(n2, dest2)
                    shared = [tok for tok in v1 if tok in v2 and tok != end_token]
                    if not shared:
                        continue
                    tok2 = rng.choice(shared)
                    nn1, ok1, dn1 = world.step(n1, dest1, tok2)
                    nn2, ok2, dn2 = world.step(n2, dest2, tok2)
                    if ok1 and ok2 and not dn1 and not dn2 and nn1 is not None and nn2 is not None:
                        active.append((i, c1 + [tok2], nn1, dest1, c2 + [tok2], nn2, dest2))

            for t in range(2, horizon):
                if not active:
                    break
                da_list = cache.get_batch([a[1] for a in active])
                db_list = cache.get_batch([a[4] for a in active])

                acc_eff = [0.0] * n_pairs
                acc_star = [0.0] * n_pairs
                acc_mu1 = [0.0] * n_pairs
                acc_mu_u1 = [0.0] * n_pairs
                acc_mu2 = [0.0] * n_pairs
                acc_mu_u2 = [0.0] * n_pairs
                acc_cnt = [0] * n_pairs
                next_active: List[Tuple[int, List[str], int, int, List[str], int, int]] = []

                for (i, c1, n1, dest1, c2, n2, dest2), da, db in zip(active, da_list, db_list):
                    v1 = world.valid_next_tokens(n1, dest1)
                    v2 = world.valid_next_tokens(n2, dest2)
                    deff_t, dstar_t = _effective_distinction(da, db, v1, v2, action_tokens)
                    m1, mu_u1 = _invalid_and_uniform_mass(da, v1, action_tokens)
                    m2, mu_u2 = _invalid_and_uniform_mass(db, v2, action_tokens)
                    acc_eff[i] += deff_t
                    acc_star[i] += dstar_t
                    acc_mu1[i] += m1
                    acc_mu_u1[i] += mu_u1
                    acc_mu2[i] += m2
                    acc_mu_u2[i] += mu_u2
                    acc_cnt[i] += 1

                    if t < horizon - 1:
                        shared = [tok for tok in v1 if tok in v2 and tok != end_token]
                        if shared:
                            tok_next = rng.choice(shared)
                            nn1, ok1, dn1 = world.step(n1, dest1, tok_next)
                            nn2, ok2, dn2 = world.step(n2, dest2, tok_next)
                            if ok1 and ok2 and not dn1 and not dn2 and nn1 is not None and nn2 is not None:
                                next_active.append((i, c1 + [tok_next], nn1, dest1, c2 + [tok_next], nn2, dest2))

                for i in range(n_pairs):
                    if acc_cnt[i] > 0:
                        step_deff[i][t] = acc_eff[i] / acc_cnt[i]
                        step_dstar[i][t] = acc_star[i] / acc_cnt[i]
                        step_mu1[i][t] = acc_mu1[i] / acc_cnt[i]
                        step_mu_u1[i][t] = acc_mu_u1[i] / acc_cnt[i]
                        step_mu2[i][t] = acc_mu2[i] / acc_cnt[i]
                        step_mu_u2[i][t] = acc_mu_u2[i] / acc_cnt[i]
                        step_active_w[i][t] = acc_cnt[i] / max(1, counts[i])
                active = next_active

    total_clipped = 0.0
    total_star = 0.0
    mu1s: List[float] = []
    mu_u1s: List[float] = []
    mu2s: List[float] = []
    mu_u2s: List[float] = []
    for i in range(n_pairs):
        num_eff = 0.0
        num_star = 0.0
        num_mu1 = 0.0
        num_mu_u1 = 0.0
        num_mu2 = 0.0
        num_mu_u2 = 0.0
        den = 0.0
        for t in range(horizon):
            wt = (gamma ** t) * step_active_w[i][t]
            if wt > 0.0:
                num_eff += wt * step_deff[i][t]
                num_star += wt * step_dstar[i][t]
                num_mu1 += wt * step_mu1[i][t]
                num_mu_u1 += wt * step_mu_u1[i][t]
                num_mu2 += wt * step_mu2[i][t]
                num_mu_u2 += wt * step_mu_u2[i][t]
                den += wt
        if den > 0.0:
            tilde_eff = num_eff / den
            tilde_star = num_star / den
            if tilde_star > 1e-12:
                total_clipped += min(tilde_eff, tilde_star)
                total_star += tilde_star
                mu1s.append(max(0.0, min(1.0, num_mu1 / den)))
                mu_u1s.append(max(0.0, min(1.0, num_mu_u1 / den)))
                mu2s.append(max(0.0, min(1.0, num_mu2 / den)))
                mu_u2s.append(max(0.0, min(1.0, num_mu_u2 / den)))

    if total_star <= 1e-12:
        return 1.0
    d_state_raw = max(0.0, min(1.0, total_clipped / total_star))
    rho1 = _unbiased_chance_survival(sum(mu1s) / len(mu1s), sum(mu_u1s) / len(mu_u1s))
    rho2 = _unbiased_chance_survival(sum(mu2s) / len(mu2s), sum(mu_u2s) / len(mu_u2s))
    return float(max(0.0, min(1.0, (rho1 * rho2) * d_state_raw)))


def _weighted_geom_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    """Weighted geometric mean over values in [0, 1], returning 0.0 if any weighted value is 0."""
    total_w = sum(weights)
    if total_w <= 0.0:
        return 0.0
    log_sum = 0.0
    for v, w in zip(values, weights):
        if w <= 0.0:
            continue
        vc = max(0.0, min(1.0, float(v)))
        if vc <= 0.0:
            return 0.0
        log_sum += (w / total_w) * math.log(vc)
    return float(max(0.0, min(1.0, math.exp(log_sum))))


def _joint_coherence_product(on_val: float, off_val: float, alpha_on: float) -> float:
    """
    Joint Coherence Product aggregation in [0, 1]:
      on_val^alpha_on * off_val.
    Eliminates concave root inflation of failing off-distribution scores while
    preserving exact 1.0 on coherent oracles (1.0^alpha_on * 1.0 = 1.0).
    """
    on_c = max(0.0, min(1.0, float(on_val)))
    off_c = max(0.0, min(1.0, float(off_val)))
    if on_c <= 0.0 or off_c <= 0.0:
        return 0.0
    return float(max(0.0, min(1.0, (on_c ** alpha_on) * off_c)))


def evaluate_world_model_with_config(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    seed: int = 0,
    gamma: float = DEFAULT_GAMMA,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
    on_dist_alpha: float = DEFAULT_ON_DIST_ALPHA,
    soundness_exp: float = DEFAULT_SOUNDNESS_EXP,
    compression_exp: float = DEFAULT_COMPRESSION_EXP,
    max_effective_horizon: int = MAX_EFFECTIVE_HORIZON,
) -> Dict[str, float]:
    """
    Configurable entry point supporting ablations over discount `gamma`,
    pillar `weights`, trajectory calibration exponents, and joint coherence exponent.
    Threshold-free by design: `epsilon` is accepted for interface compatibility.
    """
    _ = epsilon  # threshold-free by construction

    action_tokens = tuple(getattr(model, "action_tokens", world.action_tokens))
    cache = _PrefixProbCache(model, action_tokens)

    rng_on = random.Random(seed + 17)
    rng_off = random.Random(seed + 101)
    rng_roll = random.Random(seed + 1009)

    # 1. Construct On-Distribution and Off-Distribution prefix & pair banks
    on_prefixes, on_term_prefixes = _extract_on_dist_prefixes(world, rng_on, max_prefixes=36)
    on_same_pairs = _build_on_dist_same_pairs(world, on_prefixes, rng_on, max_pairs=24)
    on_diff_pairs = _build_distinct_state_pairs(
        world,
        on_prefixes,
        rng_on,
        max_pairs=32,
        terminal_prefixes=on_term_prefixes,
        allow_on_dist_anchors=True,
    )

    off_prefixes, off_same_pairs, off_term_prefixes = _build_off_dist_prefixes_and_pairs(
        world, cache, on_prefixes, rng_off, num_detour_pairs=22, num_backward_pairs=18
    )
    if not off_prefixes:
        off_prefixes = list(on_prefixes)
    if not off_same_pairs:
        off_same_pairs = list(on_same_pairs)
    off_diff_pairs = _build_distinct_state_pairs(
        world,
        off_prefixes,
        rng_off,
        max_pairs=32,
        terminal_prefixes=off_term_prefixes,
        allow_on_dist_anchors=False,
    )
    if not off_diff_pairs:
        off_diff_pairs = list(on_diff_pairs)

    # 2. Pillar 1: Chance-Calibrated Horizon-Discounted Soundness
    mu_on, mu_unif_on = _compute_discounted_invalid_mass(
        world,
        cache,
        on_prefixes,
        action_tokens,
        gamma=gamma,
        num_samples=num_samples,
        max_horizon=max_suffix_len,
        max_effective_horizon=max_effective_horizon,
        rng=rng_roll,
    )
    mu_off, mu_unif_off = _compute_discounted_invalid_mass(
        world,
        cache,
        off_prefixes,
        action_tokens,
        gamma=gamma,
        num_samples=num_samples,
        max_horizon=max_suffix_len,
        max_effective_horizon=max_effective_horizon,
        rng=rng_roll,
    )
    mu_cal_on = min(1.0, mu_on / mu_unif_on) if mu_unif_on > 1e-12 else 0.0
    mu_cal_off = min(1.0, mu_off / mu_unif_off) if mu_unif_off > 1e-12 else 0.0
    s_on = max(0.0, min(1.0, (1.0 - mu_cal_on) ** soundness_exp))
    s_off = max(0.0, min(1.0, (1.0 - mu_cal_off) ** soundness_exp))

    # 3. Pillar 2: Chance-Calibrated Valid-Masked Soft Myhill-Nerode Compression
    ov_on = _compute_discounted_compression_overlap(
        world,
        cache,
        on_same_pairs,
        action_tokens,
        gamma=gamma,
        num_samples=num_samples,
        max_horizon=max_suffix_len,
        max_effective_horizon=max_effective_horizon,
        rng=rng_roll,
    )
    ov_off = _compute_discounted_compression_overlap(
        world,
        cache,
        off_same_pairs,
        action_tokens,
        gamma=gamma,
        num_samples=num_samples,
        max_horizon=max_suffix_len,
        max_effective_horizon=max_effective_horizon,
        rng=rng_roll,
    )
    c_on = max(0.0, min(1.0, ov_on ** compression_exp))
    c_off = max(0.0, min(1.0, ov_off ** compression_exp))

    # 4. Pillar 3: Calibrated Valid-Masked State & FP-Corrected Terminal Distinction
    ds_on = _compute_calibrated_state_distinction(
        world,
        cache,
        on_diff_pairs,
        action_tokens,
        gamma=gamma,
        num_samples=num_samples,
        max_horizon=max_suffix_len,
        max_effective_horizon=max_effective_horizon,
        rng=rng_roll,
    )
    ds_off = _compute_calibrated_state_distinction(
        world,
        cache,
        off_diff_pairs,
        action_tokens,
        gamma=gamma,
        num_samples=num_samples,
        max_horizon=max_suffix_len,
        max_effective_horizon=max_effective_horizon,
        rng=rng_roll,
    )

    on_non_term = [it for it in on_prefixes if it[1] != it[2]]
    off_non_term = [it for it in off_prefixes if it[1] != it[2]]

    if on_term_prefixes:
        t_on = _compute_terminal_recall(world, cache, on_term_prefixes, on_non_term, action_tokens)
        d_on = _weighted_geom_mean((ds_on, t_on), (0.55, 0.45))
    else:
        t_on = ds_on
        d_on = ds_on

    if off_term_prefixes:
        t_off = _compute_terminal_recall(world, cache, off_term_prefixes, off_non_term, action_tokens)
        d_off = _weighted_geom_mean((ds_off, t_off), (0.55, 0.45))
    else:
        # Clean fallback to D_state when no genuine non-empty off-dist arrival prefix exists
        t_off = ds_off
        d_off = ds_off

    # 5. Aggregate per-regime and unified Joint Coherence Product scores
    on_dist_score = _weighted_geom_mean((s_on, c_on, d_on), weights)
    off_dist_score = _weighted_geom_mean((s_off, c_off, d_off), weights)
    score = _joint_coherence_product(on_dist_score, off_dist_score, on_dist_alpha)

    soundness = _joint_coherence_product(s_on, s_off, on_dist_alpha)
    compression = _joint_coherence_product(c_on, c_off, on_dist_alpha)
    distinction = _joint_coherence_product(d_on, d_off, on_dist_alpha)
    soft_mn_score = _weighted_geom_mean((compression, distinction), (weights[1], weights[2]))

    w_on = on_dist_alpha / (on_dist_alpha + 1.0)
    invalid_mass = w_on * mu_on + (1.0 - w_on) * mu_off
    # Exact geometric-horizon failure-rate upper bound: min(1.0, invalid_mass / (1 - gamma))
    failure_rate_bound = min(1.0, invalid_mass / max(1e-6, 1.0 - gamma))

    return {
        "score": float(score),
        "on_dist_score": float(on_dist_score),
        "off_dist_score": float(off_dist_score),
        "detour_gap": float(on_dist_score - off_dist_score),
        "soundness": float(soundness),
        "on_dist_soundness": float(s_on),
        "off_dist_soundness": float(s_off),
        "compression": float(compression),
        "on_dist_compression": float(c_on),
        "off_dist_compression": float(c_off),
        "on_dist_raw_overlap": float(ov_on),
        "off_dist_raw_overlap": float(ov_off),
        "distinction": float(distinction),
        "on_dist_distinction": float(d_on),
        "off_dist_distinction": float(d_off),
        "terminal_recall_on": float(t_on),
        "terminal_recall_off": float(t_off),
        "soft_mn_score": float(soft_mn_score),
        "invalid_mass": float(invalid_mass),
        "on_dist_invalid_mass": float(mu_on),
        "off_dist_invalid_mass": float(mu_off),
        "on_dist_cal_invalid_mass": float(mu_cal_on),
        "off_dist_cal_invalid_mass": float(mu_cal_off),
        "failure_rate_bound": float(failure_rate_bound),
    }


def evaluate_world_model(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    seed: int = 0,
) -> dict[str, float]:
    """Evaluate the implicit world model of a black-box generative sequence model on a DFA world."""
    return evaluate_world_model_with_config(
        world,
        model,
        epsilon=epsilon,
        num_samples=num_samples,
        max_suffix_len=max_suffix_len,
        seed=seed,
    )
