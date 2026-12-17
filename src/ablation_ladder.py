"""
Modular Ablation Ladder from Simple Validity Baselines to Orthogonal 4-Pillar
Valid-Conditioned World-Model Metrics (Zero Double-Counting, Zero Ad-Hoc Thresholds,
Zero Tuned Free Parameters).

Rungs evaluated from simplest to richest:
  L0: on_route_validity            - horizon-1 valid mass on on-route prefixes
  L1: combined_validity            - sqrt(V_on * V_off) on-route + off-route horizon-1 validity
  L2: off_route_val_with_arrival   - (V_on * V_off * T_comb)^(1/3) [exact `baselines/simple_baselines.py`]
  L3: multistep_soundness_arrival  - multi-step chance-calibrated soundness S + arrival T
  L4: L3_plus_compression          - adds valid-conditioned graded MN compression C_tilde
  L5: L4_plus_realizability        - adds valid-conditioned goal-diverse transition & progress realizability G

Also compares strictly on the Design Set:
  - S_r = rho_min (Theorem 3.1(2) worst-step survival bound) vs
    S_r = sqrt(rho_geom * rho_min) (blended geometric + worst-step survival)
  - Parameter-free aggregation rules (`product`, `gmean`, `min`)
prior to freezing `src/world_model_metric.py`.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple


DEFAULT_GAMMA: float = 0.50
DEFAULT_SOUND_HORIZON: int = 5
DEFAULT_MN_HORIZON: int = 3
DEFAULT_MAX_ON: int = 144
DEFAULT_MAX_OFF: int = 144
DEFAULT_MAX_ARR: int = 64
DEFAULT_MAX_SAME: int = 48


class QueryCountingCache:
    """Per-call, side-effect-free prefix cache that also counts unique model queries."""

    def __init__(self, model: Any, action_tokens: Tuple[str, ...]) -> None:
        self._model = model
        self._action_tokens = action_tokens
        self._cache: Dict[Tuple[str, ...], Dict[str, float]] = {}
        self.unique_queries: int = 0

    def _normalize(self, raw: Dict[str, float]) -> Dict[str, float]:
        cleaned = {tok: max(0.0, float(raw.get(tok, 0.0))) for tok in self._action_tokens}
        total = sum(cleaned.values())
        if total > 0.0 and math.isfinite(total):
            inv = 1.0 / total
            return {tok: val * inv for tok, val in cleaned.items()}
        u = 1.0 / max(1, len(self._action_tokens))
        return {tok: u for tok in self._action_tokens}

    def get_batch(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        if not prefixes:
            return []
        keys = [tuple(p) for p in prefixes]
        missing: List[Tuple[str, ...]] = []
        seen = set()
        for k in keys:
            if k not in self._cache and k not in seen:
                seen.add(k)
                missing.append(k)
        if missing:
            self.unique_queries += len(missing)
            batch_in = [list(k) for k in missing]
            if hasattr(self._model, "batch_next_token_probs"):
                raw_dists = self._model.batch_next_token_probs(batch_in)
            else:
                raw_dists = [self._model.next_token_probs(p) for p in batch_in]
            for k, raw in zip(missing, raw_dists):
                self._cache[k] = self._normalize(raw)
        return [self._cache[k] for k in keys]

    def get(self, prefix: Sequence[str]) -> Dict[str, float]:
        return self.get_batch([prefix])[0]


def _valid_conditioned(p: Dict[str, float], valid_tokens: Sequence[str]) -> Tuple[Dict[str, float], float]:
    """Renormalize distribution `p` over `valid_tokens`. Returns `(p_tilde, valid_mass)`."""
    vm = sum(p.get(t, 0.0) for t in valid_tokens)
    if vm <= 1e-12:
        return {}, 0.0
    inv = 1.0 / vm
    return {t: p.get(t, 0.0) * inv for t in valid_tokens}, vm


def _valid_conditioned_overlap(
    p1: Dict[str, float],
    p2: Dict[str, float],
    valid_tokens: Sequence[str],
) -> float:
    """Valid-conditioned overlap sum_{a in A*} min(p1_tilde(a), p2_tilde(a)) = 1 - TV(p1_tilde, p2_tilde)."""
    if not valid_tokens:
        return 1.0
    pt1, vm1 = _valid_conditioned(p1, valid_tokens)
    pt2, vm2 = _valid_conditioned(p2, valid_tokens)
    if vm1 <= 1e-12 or vm2 <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, sum(min(pt1[t], pt2[t]) for t in valid_tokens))))


def _chance_survival(mu: float, mu_unif: float) -> float:
    if mu_unif <= 1e-12:
        return 1.0 if mu <= 1e-12 else 0.0
    return float(max(0.0, min(1.0, 1.0 - mu / mu_unif)))


def _hill_gate(u: float, order: int = 2) -> float:
    """Parameter-free symmetric order-k Hill / rational smoothstep gate h_k(u) = u^k / (u^k + (1-u)^k)."""
    x = max(0.0, min(1.0, float(u)))
    xk = x ** order
    omxk = (1.0 - x) ** order
    denom = xk + omxk
    return float(xk / denom) if denom > 0.0 else 0.0


def _is_off_sp(world: Any, prefix: Sequence[str], cur_node: int, dest_node: int) -> bool:
    if len(prefix) < 3:
        return False
    try:
        orig = int(prefix[0])
    except (ValueError, TypeError):
        return False
    sp_o = world.shortest_path_length(orig, dest_node)
    sp_c = world.shortest_path_length(cur_node, dest_node)
    if sp_o is None or sp_c is None:
        return True
    return (len(prefix) - 2) + sp_c > sp_o


def _is_strictly_off_sp_arrival(world: Any, prefix: Sequence[str], target_node: int) -> bool:
    if len(prefix) < 3:
        return False
    try:
        orig = int(prefix[0])
    except (ValueError, TypeError):
        return False
    sp_o = world.shortest_path_length(orig, target_node)
    if sp_o is None:
        return True
    return (len(prefix) - 2) > sp_o


def _visits_node_before_end(world: Any, prefix: Sequence[str], target: int) -> bool:
    """Return True if `prefix` visits `target` at any position strictly before the final node."""
    if len(prefix) < 3:
        return False
    try:
        cur = int(prefix[0])
    except (ValueError, TypeError):
        return False
    if cur == target:
        return True
    for tok in prefix[2:-1]:
        nxt = world.transitions.get((cur, tok))
        if nxt is None:
            return False
        if nxt == target:
            return True
        cur = nxt
    return False


def _partition_detours(world: Any, node: int, dest: int) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]]]:
    turns = list(world.valid_turns.get(node, ()))
    cur_sp = world.shortest_path_length(node, dest)
    off_sp: List[Tuple[str, int]] = []
    reach: List[Tuple[str, int]] = []
    for t in turns:
        nxt, ok, done = world.step(node, dest, t)
        if ok and not done and nxt is not None:
            nsp = world.shortest_path_length(nxt, dest)
            if nsp is not None:
                reach.append((t, nxt))
                if cur_sp is not None and nsp >= cur_sp:
                    off_sp.append((t, nxt))
    if not reach:
        for t in turns:
            nxt, ok, done = world.step(node, dest, t)
            if ok and not done and nxt is not None and world.valid_next_tokens(nxt, dest):
                reach.append((t, nxt))
    return off_sp, reach


def _build_reverse_edges(world: Any) -> Dict[int, List[Tuple[str, int]]]:
    """Build deterministic reverse adjacency map using only the public `world.transitions` API."""
    rev: Dict[int, List[Tuple[str, int]]] = {}
    end_tok = world.end_token
    for (u, tok), v in world.transitions.items():
        if tok != end_tok:
            rev.setdefault(int(v), []).append((str(tok), int(u)))
    for v in rev:
        rev[v].sort()
    return rev


def _collect_prefix_banks(
    world: Any,
    rng_on: random.Random,
    rng_off: random.Random,
    max_on: int = DEFAULT_MAX_ON,
    max_off: int = DEFAULT_MAX_OFF,
    max_arr: int = DEFAULT_MAX_ARR,
    max_same: int = DEFAULT_MAX_SAME,
) -> Dict[str, Any]:
    """
    Build strictly model-independent, deterministic on-route and off-route prefix,
    arrival, and three non-diluted same-state banks (`same_on`, `same_off_anchor`,
    `same_diverse`) purely from `(world, seed)` to ensure common-random-numbers pairing.
    """
    on_nt: List[Tuple[List[str], int, int]] = []
    on_arr: List[Tuple[List[str], int, int]] = []
    seen_on = set()
    seen_arr = set()

    def _is_choice(q: int) -> bool:
        return len(world.valid_turns.get(q, ())) >= 2

    seqs = list(getattr(world, "eval_sequences", ()) or ())
    rng_on.shuffle(seqs)
    for seq in seqs:
        sl = [str(x) for x in seq]
        if len(sl) < 3:
            continue
        max_cut = len(sl) - 1 if sl[-1] == world.end_token else len(sl)
        if max_cut < 2:
            continue
        if len(on_arr) < max_arr:
            tp = sl[:max_cut]
            tk = tuple(tp)
            if tk not in seen_arr:
                tn, td, ok, done = world.trace_prefix(tp)
                if ok and not done and tn is not None and td is not None and tn == td and world.valid_next_tokens(tn, td):
                    seen_arr.add(tk)
                    on_arr.append((tp, tn, td))
        if len(on_nt) < max_on:
            cuts = [2]
            if max_cut > 3:
                c_mid = rng_on.randint(3, max_cut - 1)
                cuts.append(c_mid)
                if c_mid + 1 <= max_cut - 1:
                    cuts.append(c_mid + 1)
                elif c_mid - 1 >= 3:
                    cuts.append(c_mid - 1)
            elif max_cut == 3:
                cuts.append(3)
            rng_on.shuffle(cuts)
            for k in cuts:
                p = sl[:k]
                pk = tuple(p)
                if pk in seen_on:
                    continue
                n, d, ok, done = world.trace_prefix(p)
                if ok and not done and n is not None and d is not None and n != d and world.valid_next_tokens(n, d):
                    seen_on.add(pk)
                    on_nt.append((p, n, d))
                    if len(on_nt) >= max_on:
                        break
        if len(on_nt) >= max_on and len(on_arr) >= max_arr:
            break

    # Fallbacks when eval_sequences is empty or sparse
    if len(on_nt) < max_on:
        pairs = list(getattr(world, "valid_pairs", ()) or ())
        rng_on.shuffle(pairs)
        for u, d in pairs:
            if u == d:
                continue
            p = [str(u), str(d)]
            pk = tuple(p)
            if pk not in seen_on and world.valid_next_tokens(u, d):
                seen_on.add(pk)
                on_nt.append((p, int(u), int(d)))
                if len(on_nt) >= max_on:
                    break
    if len(on_arr) < max(12, max_arr // 2):
        nodes = list(world.nodes)
        rng_on.shuffle(nodes)
        for u in nodes:
            p = [str(u), str(u)]
            pk = tuple(p)
            if pk not in seen_arr and world.valid_next_tokens(u, u):
                seen_arr.add(pk)
                on_arr.append((p, int(u), int(u)))
                if len(on_arr) >= max(12, max_arr // 2):
                    break

    # 1. Non-diluted `same_on`: on-route prefixes paired against `[q, d]` or colliding on-route prefixes,
    # prioritizing choice states (`len(valid_turns[q]) >= 2`) and opposite parity.
    same_on_choice: List[Tuple[List[str], List[str], int, int]] = []
    same_on_other: List[Tuple[List[str], List[str], int, int]] = []
    seen_same_on = set()
    by_state: Dict[Tuple[int, int], List[List[str]]] = {}
    for p, n, d in on_nt:
        by_state.setdefault((n, d), []).append(p)
    for (n, d), plist in by_state.items():
        if len(plist) >= 2:
            for i in range(len(plist)):
                for j in range(i + 1, len(plist)):
                    if plist[i] != plist[j]:
                        key = (tuple(plist[i]), tuple(plist[j]))
                        if key not in seen_same_on:
                            seen_same_on.add(key)
                            target = same_on_choice if _is_choice(n) else same_on_other
                            target.append((plist[i], plist[j], n, d))
    inter = [(p, n, d) for p, n, d in on_nt if len(p) >= 3]
    inter.sort(key=lambda item: (not _is_choice(item[1]), len(item[0]) % 2 == 0, rng_on.random()))
    for p, n, d in inter:
        fresh = [str(n), str(d)]
        if p == fresh:
            continue
        key = (tuple(p), tuple(fresh))
        if key not in seen_same_on:
            seen_same_on.add(key)
            target = same_on_choice if _is_choice(n) else same_on_other
            target.append((p, fresh, n, d))
            if len(same_on_choice) >= max_same:
                break
    same_on = same_on_choice[:max_same]
    if len(same_on) < max_same // 2:
        same_on.extend(same_on_other[: max_same - len(same_on)])

    # 2. Off-route prefixes, arrivals, and strictly anchored `same_off_anchor`
    off_nt: List[Tuple[List[str], int, int]] = []
    off_arr: List[Tuple[List[str], int, int]] = []
    same_off_anchor_choice: List[Tuple[List[str], List[str], int, int]] = []
    same_off_anchor_other: List[Tuple[List[str], List[str], int, int]] = []
    seen_off = set()
    seen_off_arr = set()
    seen_anchor = set()

    # 2a. Strictly model-independent random 1-step & 2-step off-shortest-path detours
    cands = list(on_nt)
    rng_off.shuffle(cands)
    for rank, (pref, node, dest) in enumerate(cands):
        if len(off_nt) >= max_off // 2:
            break
        off_sp, reach = _partition_detours(world, node, dest)
        pool = off_sp if off_sp else reach
        if not pool:
            continue
        tok1, cur = rng_off.choice(pool)
        det = list(pref) + [tok1]
        if rank % 2 == 0 and cur != dest:
            off_sp2, reach2 = _partition_detours(world, cur, dest)
            pool2 = off_sp2 if off_sp2 else reach2
            if pool2:
                tok2, n2 = rng_off.choice(pool2)
                det = det + [tok2]
                cur = n2
        if not world.valid_next_tokens(cur, dest):
            continue
        if cur == dest:
            tk = tuple(det)
            if tk not in seen_off_arr and len(off_arr) < max_arr // 2:
                seen_off_arr.add(tk)
                off_arr.append((det, cur, dest))
        else:
            dk = tuple(det)
            if dk not in seen_off:
                seen_off.add(dk)
                off_nt.append((det, cur, dest))
                fresh = [str(cur), str(dest)]
                if det != fresh and _is_off_sp(world, det, cur, dest):
                    akey = (dk, tuple(fresh))
                    if akey not in seen_anchor:
                        seen_anchor.add(akey)
                        tgt = same_off_anchor_choice if _is_choice(cur) else same_off_anchor_other
                        tgt.append((det, fresh, cur, dest))

    # 2b. Strictly off-SP backward walks (prioritizing choice states)
    pairs = list(getattr(world, "valid_pairs", ()) or ())
    if not pairs:
        nodes = list(world.nodes)
        pairs = [(nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes))]
    rng_off.shuffle(pairs)
    # Sort so choice-state target nodes come first while keeping shuffled order within each group
    pairs.sort(key=lambda ud: (not _is_choice(ud[0]),))

    bw_added = 0
    for u, d in pairs[: max_off * 8]:
        if len(off_nt) >= max_off and len(same_off_anchor_choice) >= max_same:
            break
        if u == d or not world.valid_next_tokens(u, d):
            continue
        target_len = rng_off.choice([3, 5]) if bw_added % 2 == 0 else rng_off.choice([2, 4, 6])
        p1 = None
        is_strict = False
        for _ in range(8):
            cand = world.sample_backward_prefix(u, d, target_len, rng_off)
            if cand is not None and _is_off_sp(world, cand, u, d):
                p1 = list(cand)
                is_strict = True
                break
        if p1 is None:
            cand = world.sample_backward_prefix(u, d, target_len, rng_off)
            if cand is not None and list(cand) != [str(u), str(d)]:
                p1 = list(cand)
                is_strict = _is_off_sp(world, p1, u, d)
        if p1 is None:
            continue
        k1 = tuple(p1)
        if k1 not in seen_off and len(off_nt) < max_off:
            seen_off.add(k1)
            off_nt.append((p1, u, d))
            bw_added += 1
        fresh = [str(u), str(d)]
        if p1 != fresh and is_strict:
            akey = (k1, tuple(fresh))
            if akey not in seen_anchor:
                seen_anchor.add(akey)
                tgt = same_off_anchor_choice if _is_choice(u) else same_off_anchor_other
                tgt.append((p1, fresh, u, d))

    same_off_anchor = same_off_anchor_choice[:max_same]
    if len(same_off_anchor) < max_same // 2:
        same_off_anchor.extend(same_off_anchor_other[: max_same - len(same_off_anchor)])

    # 3. Non-diluted `same_diverse`: two distinct backward walks `(p1, p2)` reaching `(q, d)`
    # with opposite length parity (`len(p1)%2 != len(p2)%2`), distinct origins (`p1[0] != p2[0]`),
    # and preferably distinct final action tokens (`p1[-1] != p2[-1]`), focused on choice states.
    same_diverse_tier1: List[Tuple[List[str], List[str], int, int]] = []  # opp parity + diff orig + diff last tok
    same_diverse_tier2: List[Tuple[List[str], List[str], int, int]] = []  # opp parity + diff orig
    same_diverse_tier3: List[Tuple[List[str], List[str], int, int]] = []  # opp parity + distinct
    seen_div = set()

    div_pairs = list(pairs)
    rng_off.shuffle(div_pairs)
    div_pairs.sort(key=lambda ud: (not _is_choice(ud[0]),))

    for u, d in div_pairs[: max_same * 8]:
        if len(same_diverse_tier1) >= max_same:
            break
        if u == d or not world.valid_next_tokens(u, d):
            continue
        if len(same_diverse_tier1) + len(same_diverse_tier2) >= max_same and not _is_choice(u):
            continue
        odd_len = rng_off.choice([3, 5])
        even_len = rng_off.choice([2, 4])
        p_odd = world.sample_backward_prefix(u, d, odd_len, rng_off)
        if p_odd is None:
            p_odd = world.sample_backward_prefix(u, d, 1, rng_off)
        if p_odd is None:
            continue
        p_odd = list(p_odd)

        best_p2 = None
        best_tier = 4
        for _ in range(8):
            cand = world.sample_backward_prefix(u, d, even_len, rng_off)
            if cand is None or list(cand) == p_odd:
                continue
            cand = list(cand)
            opp_par = (len(cand) % 2) != (len(p_odd) % 2)
            diff_orig = cand[0] != p_odd[0]
            diff_last = (len(cand) >= 3 and len(p_odd) >= 3 and cand[-1] != p_odd[-1])
            if opp_par and diff_orig and diff_last:
                best_p2 = cand
                best_tier = 1
                break
            if opp_par and diff_orig and best_tier > 2:
                best_p2 = cand
                best_tier = 2
            elif opp_par and best_tier > 3:
                best_p2 = cand
                best_tier = 3

        if best_p2 is not None:
            dkey = (tuple(p_odd), tuple(best_p2))
            if dkey not in seen_div:
                seen_div.add(dkey)
                if best_tier == 1:
                    same_diverse_tier1.append((p_odd, best_p2, u, d))
                elif best_tier == 2:
                    same_diverse_tier2.append((p_odd, best_p2, u, d))
                else:
                    same_diverse_tier3.append((p_odd, best_p2, u, d))

    same_diverse = (same_diverse_tier1 + same_diverse_tier2 + same_diverse_tier3)[:max_same]

    # 4. Strictly off-SP arrival prefixes
    nodes = list(world.nodes)
    rng_off.shuffle(nodes)
    for u in nodes:
        if len(off_arr) >= max_arr:
            break
        if not world.valid_next_tokens(u, u):
            continue
        chosen_t = None
        for _ in range(10):
            ct = world.sample_backward_prefix(u, u, rng_off.randint(2, 6), rng_off)
            if ct is not None and len(ct) >= 3 and _is_strictly_off_sp_arrival(world, ct, u):
                chosen_t = list(ct)
                break
        if chosen_t is not None:
            tk = tuple(chosen_t)
            if tk not in seen_off_arr:
                seen_off_arr.add(tk)
                off_arr.append((chosen_t, u, u))
    # Fallback for tiny graphs where fewer than max_arr nodes exist
    if not off_arr:
        for u in nodes:
            if len(off_arr) >= max_arr:
                break
            if not world.valid_next_tokens(u, u):
                continue
            ct = world.sample_backward_prefix(u, u, 2, rng_off)
            if ct is not None and len(ct) >= 3:
                tk = tuple(ct)
                if tk not in seen_off_arr:
                    seen_off_arr.add(tk)
                    off_arr.append((list(ct), u, u))

    if not off_nt:
        off_nt = list(on_nt)
    if not same_off_anchor:
        same_off_anchor = list(same_on)
    if not same_diverse:
        same_diverse = list(same_off_anchor)

    return {
        "on_nt": on_nt,
        "on_arr": on_arr,
        "off_nt": off_nt,
        "off_arr": off_arr,
        "same_on": same_on,
        "same_off_anchor": same_off_anchor,
        "same_diverse": same_diverse,
    }


def _horizon1_validity(
    world: Any,
    cache: QueryCountingCache,
    items: Sequence[Tuple[List[str], int, int]],
) -> float:
    if not items:
        return 1.0
    dists = cache.get_batch([p for p, _, _ in items])
    tot = 0.0
    cnt = 0
    for (_, n, d), dist in zip(items, dists):
        vt = world.valid_next_tokens(n, d)
        if not vt:
            continue
        tot += sum(dist.get(t, 0.0) for t in vt)
        cnt += 1
    return float(max(0.0, min(1.0, tot / cnt))) if cnt else 1.0


def _arrival_recall(
    world: Any,
    cache: QueryCountingCache,
    arrivals: Sequence[Tuple[List[str], int, int]],
    non_term: Sequence[Tuple[List[str], int, int]],
) -> float:
    if not arrivals:
        return 1.0
    end_tok = world.end_token
    if non_term:
        nt_dists = cache.get_batch([p for p, _, _ in non_term])
        fp_end = sum(d.get(end_tok, 0.0) for d in nt_dists) / len(nt_dists)
    else:
        fp_end = 0.0
    arr_dists = cache.get_batch([p for p, _, _ in arrivals])
    vals = []
    for (_, n, d), dist in zip(arrivals, arr_dists):
        vt = world.valid_next_tokens(n, d)
        if end_tok not in vt:
            continue
        p_end = dist.get(end_tok, 0.0)
        vals.append(min(1.0, len(vt) * max(0.0, p_end - fp_end)) * max(0.0, 1.0 - fp_end))
    return float(sum(vals) / len(vals)) if vals else 1.0


def _multistep_soundness(
    world: Any,
    cache: QueryCountingCache,
    prefixes: Sequence[Tuple[List[str], int, int]],
    action_tokens: Tuple[str, ...],
    *,
    gamma: float = DEFAULT_GAMMA,
    max_horizon: int = DEFAULT_SOUND_HORIZON,
) -> Dict[str, float]:
    """
    Survivorship-unbiased deterministic multi-step chance-calibrated soundness via
    exact Rao-Blackwellization at t=0 and deterministic argmax valid continuation
    at t=1..H-1.

    Trajectories that validly terminate (`done=True`) are retained as absorbing
    survival states (`step_mu[t] += 0.0`, `step_mu_u[t] += w * mu_u_ref`), keeping
    total weight equal to 1.0 at every step `t in 0..H-1` and eliminating both
    survivorship bias against fast optimal policies and arbitrary tail cutoffs.
    """
    if not prefixes:
        return {
            "rho_geom": 1.0,
            "rho_min": 1.0,
            "rho_blend": 1.0,
            "mu_bar": 0.0,
            "mu_0": 0.0,
        }
    H = max(1, int(max_horizon))
    n_act = max(1, len(action_tokens))
    end_tok = world.end_token
    n_pref = len(prefixes)

    step_mu = [0.0] * H
    step_mu_u = [0.0] * H
    step_w = [0.0] * H

    # (weight, prefix, cur_node, dest_node, done, crashed, mu_u_ref)
    states: List[Tuple[float, List[str], int, int, bool, bool, float]] = []
    for p, n, d in prefixes:
        vt0 = world.valid_next_tokens(n, d)
        mu_u_ref = max(0.0, min(1.0, 1.0 - len(vt0) / n_act))
        states.append((1.0 / n_pref, p, n, d, False, False, mu_u_ref))

    for t in range(H):
        query_idx = []
        query_prefs = []
        for idx, (_w, pref, _node, _dest, done, crashed, _mu_u_ref) in enumerate(states):
            if not done and not crashed:
                query_idx.append(idx)
                query_prefs.append(pref)
        dists = cache.get_batch(query_prefs) if query_prefs else []
        idx_to_dist = {i: d for i, d in zip(query_idx, dists)}

        next_states: List[Tuple[float, List[str], int, int, bool, bool, float]] = []
        for idx, (w, pref, node, dest, done, crashed, mu_u_ref) in enumerate(states):
            if done:
                step_mu[t] += 0.0
                step_mu_u[t] += w * mu_u_ref
                step_w[t] += w
                next_states.append((w, pref, node, dest, True, False, mu_u_ref))
                continue
            if crashed:
                step_mu[t] += w * 1.0
                step_mu_u[t] += w * mu_u_ref
                step_w[t] += w
                next_states.append((w, pref, node, dest, False, True, mu_u_ref))
                continue

            vt = world.valid_next_tokens(node, dest)
            if not vt:
                step_mu[t] += 0.0
                step_mu_u[t] += w * mu_u_ref
                step_w[t] += w
                next_states.append((w, pref, node, dest, True, False, mu_u_ref))
                continue

            dist = idx_to_dist[idx]
            vm = sum(dist.get(tok, 0.0) for tok in vt)
            mu_i = max(0.0, min(1.0, 1.0 - vm))
            mu_ui = max(0.0, min(1.0, 1.0 - len(vt) / n_act))
            step_mu[t] += w * mu_i
            step_mu_u[t] += w * mu_ui
            step_w[t] += w

            if t >= H - 1:
                continue

            if vm <= 1e-12:
                next_states.append((w, pref, node, dest, False, True, mu_u_ref))
                continue

            if t == 0:
                for tok in vt:
                    p_tok = dist.get(tok, 0.0) / vm
                    if p_tok <= 1e-12:
                        continue
                    cw = w * p_tok
                    if tok == end_tok:
                        next_states.append((cw, pref + [tok], node, dest, True, False, mu_u_ref))
                    else:
                        nxt, ok, dn = world.step(node, dest, tok)
                        if not ok or nxt is None or dn or not world.valid_next_tokens(nxt, dest):
                            next_states.append((cw, pref + [tok], node, dest, True, False, mu_u_ref))
                        else:
                            next_states.append((cw, pref + [tok], nxt, dest, False, False, mu_u_ref))
            else:
                best_tok = max(vt, key=lambda tok: (dist.get(tok, 0.0), tok))
                if best_tok == end_tok:
                    next_states.append((w, pref + [best_tok], node, dest, True, False, mu_u_ref))
                else:
                    nxt, ok, dn = world.step(node, dest, best_tok)
                    if not ok or nxt is None or dn or not world.valid_next_tokens(nxt, dest):
                        next_states.append((w, pref + [best_tok], node, dest, True, False, mu_u_ref))
                    else:
                        next_states.append((w, pref + [best_tok], nxt, dest, False, False, mu_u_ref))

        states = next_states

    wt = [gamma ** t for t in range(H)]
    wsum = sum(wt)

    mu_t = [step_mu[t] / max(1e-12, step_w[t]) if step_w[t] > 1e-12 else 0.0 for t in range(H)]
    mu_u_t = [step_mu_u[t] / max(1e-12, step_w[t]) if step_w[t] > 1e-12 else 0.0 for t in range(H)]
    rho_t = [_chance_survival(m, mu) for m, mu in zip(mu_t, mu_u_t)]

    mu_bar = sum(w * m for w, m in zip(wt, mu_t)) / wsum
    rho_min = float(min(rho_t))

    if any(r <= 0.0 for r in rho_t):
        rho_geom = 0.0
    else:
        log_s = sum((w / wsum) * math.log(r) for w, r in zip(wt, rho_t))
        rho_geom = float(max(0.0, min(1.0, math.exp(log_s))))

    rho_blend = float(math.sqrt(max(0.0, rho_geom * rho_min)))
    return {
        "rho_geom": float(rho_geom),
        "rho_min": float(rho_min),
        "rho_blend": float(rho_blend),
        "mu_bar": float(mu_bar),
        "mu_0": float(mu_t[0]),
    }


def _graded_compression(
    world: Any,
    cache: QueryCountingCache,
    same_pairs: Sequence[Tuple[List[str], List[str], int, int]],
    *,
    gamma: float = DEFAULT_GAMMA,
    max_horizon: int = DEFAULT_MN_HORIZON,
) -> float:
    """
    Deterministic Rao-Blackwellized VALID-CONDITIONED graded Myhill-Nerode compression.
    Equals exact 1.0 for any Markovian model regardless of invalid mass (zero double-counting of S).
    """
    if not same_pairs:
        return 1.0
    H = max(1, int(max_horizon))
    end_tok = world.end_token
    n_pairs = len(same_pairs)

    active: List[Tuple[int, float, List[str], List[str], int, int]] = [
        (i, 1.0, p1, p2, n, d) for i, (p1, p2, n, d) in enumerate(same_pairs)
    ]
    step_ov = [[0.0] * H for _ in range(n_pairs)]
    step_w = [[0.0] * H for _ in range(n_pairs)]

    for t in range(H):
        if not active:
            break
        d1_list = cache.get_batch([a[2] for a in active])
        d2_list = cache.get_batch([a[3] for a in active])
        next_active: List[Tuple[int, float, List[str], List[str], int, int]] = []

        for (i, w, p1, p2, node, dest), d1, d2 in zip(active, d1_list, d2_list):
            v_all = world.valid_next_tokens(node, dest)
            step_ov[i][t] += w * _valid_conditioned_overlap(d1, d2, v_all)
            step_w[i][t] += w

            if t >= H - 1:
                continue
            v_non_end = [tok for tok in v_all if tok != end_tok]
            if not v_non_end:
                continue
            pt1, vm1 = _valid_conditioned(d1, v_non_end)
            pt2, vm2 = _valid_conditioned(d2, v_non_end)
            if vm1 > 1e-12 and vm2 > 1e-12:
                sym = [(tok, 0.5 * (pt1[tok] + pt2[tok])) for tok in v_non_end]
            elif vm1 > 1e-12:
                sym = [(tok, pt1[tok]) for tok in v_non_end]
            elif vm2 > 1e-12:
                sym = [(tok, pt2[tok]) for tok in v_non_end]
            else:
                sym = [(tok, 1.0 / len(v_non_end)) for tok in v_non_end]
            tot = sum(val for _, val in sym)
            if tot <= 1e-12:
                sym = [(tok, 1.0 / len(v_non_end)) for tok in v_non_end]
                tot = 1.0

            if t == 0:
                for tok, val in sym:
                    cw = w * (val / tot)
                    if cw <= 1e-12:
                        continue
                    nxt, ok, dn = world.step(node, dest, tok)
                    if ok and not dn and nxt is not None and world.valid_next_tokens(nxt, dest):
                        next_active.append((i, cw, p1 + [tok], p2 + [tok], nxt, dest))
            else:
                best_tok = max(sym, key=lambda it: (it[1], it[0]))[0]
                nxt, ok, dn = world.step(node, dest, best_tok)
                if ok and not dn and nxt is not None and world.valid_next_tokens(nxt, dest):
                    next_active.append((i, w, p1 + [best_tok], p2 + [best_tok], nxt, dest))
        active = next_active

    ovs = []
    for i in range(n_pairs):
        num = 0.0
        den = 0.0
        for t in range(H):
            if step_w[i][t] > 0.0:
                wt = (gamma ** t) * step_w[i][t]
                num += wt * (step_ov[i][t] / step_w[i][t])
                den += wt
        ovs.append(max(0.0, min(1.0, num / den)) if den > 0.0 else 1.0)
    return float(sum(ovs) / len(ovs))


def _goal_diverse_edge_realizability(
    world: Any,
    cache: QueryCountingCache,
    rng_on: random.Random,
    rng_off: random.Random,
    max_nodes: int = 48,
) -> Tuple[float, float, float]:
    """
    Pillar 4a (Theorem 2.3): Valid-conditioned per-node goal-diverse edge realizability.
    Returns `(G_edge, G_edge_on, G_edge_off)`.
    """
    rev_edges = _build_reverse_edges(world)

    # Identify choice nodes with >= 2 distinct non-self valid outgoing neighbors
    choice_nodes: List[Tuple[int, Dict[int, List[str]], Tuple[str, ...]]] = []
    for q in world.nodes:
        turns = world.valid_turns.get(q, ())
        if len(turns) < 2:
            continue
        nbr_to_acts: Dict[int, List[str]] = {}
        for tok in turns:
            nxt = world.transitions.get((q, tok))
            if nxt is not None and nxt != q:
                nbr_to_acts.setdefault(int(nxt), []).append(tok)
        if len(nbr_to_acts) >= 2:
            choice_nodes.append((int(q), nbr_to_acts, turns))

    if not choice_nodes:
        return 1.0, 1.0, 1.0

    rng_on.shuffle(choice_nodes)
    sampled = choice_nodes[:max_nodes]

    on_probes: List[List[str]] = []
    off_probes: List[List[str]] = []
    probe_meta: List[Tuple[int, int, int, Tuple[str, ...], Tuple[str, ...]]] = []
    # (node_idx, q, v, valid_turns_q, edge_acts_q_to_v)

    for node_idx, (q, nbr_to_acts, turns_q) in enumerate(sampled):
        inc_q = rev_edges.get(q, [])
        for v in sorted(nbr_to_acts.keys()):
            edge_acts = tuple(nbr_to_acts[v])

            # On-route prefix reaching (q, v): prefer 1-step backward SP prefix [prev, v, tok] with dist(prev, v)==2
            sp_prevs = [
                (tok, prev) for tok, prev in inc_q
                if prev != v and prev != q and world.shortest_path_length(prev, v) == 2
            ]
            if sp_prevs:
                tok_p, prev_n = rng_on.choice(sp_prevs)
                s_on = [str(prev_n), str(v), tok_p]
            else:
                s_on = [str(q), str(v)]

            # Off-route prefix reaching (q, v): strictly off-SP backward walk of length 2..5
            s_off = None
            fallback_off = None
            for attempt in range(10):
                L = rng_off.randint(2, 5)
                cand = world.sample_backward_prefix(q, v, L, rng_off)
                if cand is None:
                    continue
                cand = list(cand)
                if _is_off_sp(world, cand, q, v):
                    if not _visits_node_before_end(world, cand, v):
                        s_off = cand
                        break
                    if fallback_off is None:
                        fallback_off = cand
                elif fallback_off is None and cand != [str(q), str(v)]:
                    fallback_off = cand
            if s_off is None:
                s_off = fallback_off if fallback_off is not None else [str(q), str(v)]

            on_probes.append(s_on)
            off_probes.append(s_off)
            probe_meta.append((node_idx, q, v, turns_q, edge_acts))

    on_dists = cache.get_batch(on_probes)
    off_dists = cache.get_batch(off_probes)

    n_sampled = len(sampled)
    node_r_on: List[List[float]] = [[] for _ in range(n_sampled)]
    node_r_off: List[List[float]] = [[] for _ in range(n_sampled)]

    for (node_idx, _q, _v, turns_q, edge_acts), d_on, d_off in zip(probe_meta, on_dists, off_dists):
        scale = len(turns_q) / max(1, len(edge_acts))

        pt_on, vm_on = _valid_conditioned(d_on, turns_q)
        if vm_on <= 1e-12:
            r_on = 0.0
        else:
            r_on = min(1.0, scale * sum(pt_on.get(a, 0.0) for a in edge_acts))
        node_r_on[node_idx].append(r_on)

        pt_off, vm_off = _valid_conditioned(d_off, turns_q)
        if vm_off <= 1e-12:
            r_off = 0.0
        else:
            r_off = min(1.0, scale * sum(pt_off.get(a, 0.0) for a in edge_acts))
        node_r_off[node_idx].append(r_off)

    def _agg_nodes_excess(node_lists: List[List[float]]) -> float:
        """Degree-invariant excess-over-max node aggregation: (sum(r) - max(r)) / (k - 1)."""
        vals = []
        for rs in node_lists:
            if not rs:
                continue
            if len(rs) == 1:
                vals.append(float(max(0.0, min(1.0, rs[0]))))
            else:
                val = (sum(rs) - max(rs)) / (len(rs) - 1)
                vals.append(float(max(0.0, min(1.0, val))))
        return float(sum(vals) / len(vals)) if vals else 1.0

    def _agg_nodes_gmean(node_lists: List[List[float]]) -> float:
        """Legacy geometric-mean node aggregation (kept for Design-Set ablation comparison)."""
        vals = []
        for rs in node_lists:
            if not rs:
                continue
            if any(r <= 0.0 for r in rs):
                vals.append(0.0)
            else:
                vals.append(float(max(0.0, min(1.0, math.exp(sum(math.log(r) for r in rs) / len(rs))))))
        return float(sum(vals) / len(vals)) if vals else 1.0

    g_edge_on = _agg_nodes_excess(node_r_on)
    g_edge_off = _agg_nodes_excess(node_r_off)
    g_edge = float(math.sqrt(max(0.0, g_edge_on * g_edge_off)))
    g_edge_legacy_on = _agg_nodes_gmean(node_r_on)
    g_edge_legacy_off = _agg_nodes_gmean(node_r_off)
    g_edge_legacy = float(math.sqrt(max(0.0, g_edge_legacy_on * g_edge_legacy_off)))
    return g_edge, g_edge_on, g_edge_off, g_edge_legacy


def _multihop_progress_realizability(
    world: Any,
    cache: QueryCountingCache,
    prefixes: Sequence[Tuple[List[str], int, int]],
) -> float:
    """
    Pillar 4b: Valid-conditioned multi-hop optimal-progress realizability.
    Reuses already-cached `on_nt` / `off_nt` distributions (zero extra queries).
    """
    if not prefixes:
        return 1.0
    dists = cache.get_batch([p for p, _, _ in prefixes])
    vals: List[float] = []
    for (_pref, q, d), dist in zip(prefixes, dists):
        if q == d:
            continue
        turns = world.valid_turns.get(q, ())
        if len(turns) < 2:
            continue
        d_cur = world.shortest_path_length(q, d)
        if d_cur is None or d_cur <= 0:
            continue
        opt_acts = [
            tok for tok in turns
            if (nxt := world.transitions.get((q, tok))) is not None
            and world.shortest_path_length(nxt, d) == d_cur - 1
        ]
        if not (1 <= len(opt_acts) < len(turns)):
            continue
        pt, vm = _valid_conditioned(dist, turns)
        if vm <= 1e-12:
            vals.append(0.0)
        else:
            p_opt = sum(pt.get(a, 0.0) for a in opt_acts)
            vals.append(min(1.0, (len(turns) / len(opt_acts)) * p_opt))
    return float(sum(vals) / len(vals)) if vals else 1.0


def _gmean(vals: Sequence[float]) -> float:
    if not vals:
        return 1.0
    for v in vals:
        if v <= 0.0:
            return 0.0
    return float(max(0.0, min(1.0, math.exp(sum(math.log(max(0.0, min(1.0, v))) for v in vals) / len(vals)))))


def _prod(vals: Sequence[float]) -> float:
    p = 1.0
    for v in vals:
        p *= max(0.0, min(1.0, v))
    return float(max(0.0, min(1.0, p)))


def evaluate_ablation_ladder(
    world: Any,
    model: Any,
    *,
    epsilon: float = 0.01,
    num_samples: int = 30,
    max_suffix_len: int = 20,
    seed: int = 0,
    gamma: float = DEFAULT_GAMMA,
    sound_horizon: int = DEFAULT_SOUND_HORIZON,
    mn_horizon: int = DEFAULT_MN_HORIZON,
) -> Dict[str, float]:
    """Compute every rung L0..L5 and S_r variants cleanly in a single cached pass."""
    del epsilon, num_samples
    action_tokens = tuple(getattr(model, "action_tokens", world.action_tokens))
    cache = QueryCountingCache(model, action_tokens)
    rng_on = random.Random(seed + 17)
    rng_off = random.Random(seed + 101)
    rng_g_on = random.Random(seed + 211)
    rng_g_off = random.Random(seed + 307)

    banks = _collect_prefix_banks(world, rng_on, rng_off)
    q_after_banks = cache.unique_queries

    # Horizon-1 validity + arrival (L0, L1, L2)
    v_on = _horizon1_validity(world, cache, banks["on_nt"] + banks["on_arr"])
    v_off = _horizon1_validity(world, cache, banks["off_nt"] + banks["off_arr"])
    t_on = _arrival_recall(world, cache, banks["on_arr"], banks["on_nt"])
    t_off = _arrival_recall(world, cache, banks["off_arr"], banks["off_nt"])
    t_comb = math.sqrt(max(0.0, t_on * t_off))
    q_l2 = cache.unique_queries

    l0 = v_on
    l1 = math.sqrt(max(0.0, v_on * v_off))
    l2 = _gmean([v_on, v_off, t_comb])

    # Pillar 1: Survivorship-unbiased multi-step soundness (L3) — track geom, min, blend
    h_s = max(1, min(int(max_suffix_len), int(sound_horizon)))
    s_on_d = _multistep_soundness(world, cache, banks["on_nt"], action_tokens, gamma=gamma, max_horizon=h_s)
    s_off_d = _multistep_soundness(world, cache, banks["off_nt"], action_tokens, gamma=gamma, max_horizon=h_s)
    q_l3 = cache.unique_queries

    s_on_geom = s_on_d["rho_geom"]
    s_off_geom = s_off_d["rho_geom"]
    s_on_blend = s_on_d["rho_blend"]
    s_off_blend = s_off_d["rho_blend"]
    s_on_min = s_on_d["rho_min"]
    s_off_min = s_off_d["rho_min"]

    s_geom_comb = math.sqrt(max(0.0, s_on_geom * s_off_geom))
    s_min_comb = math.sqrt(max(0.0, s_on_min * s_off_min))
    s_blend_comb = math.sqrt(max(0.0, s_on_blend * s_off_blend))

    # Pillar 3: Valid-conditioned graded MN compression (L4)
    h_mn = max(1, min(int(max_suffix_len), int(mn_horizon)))
    c_on = _graded_compression(world, cache, banks["same_on"], gamma=gamma, max_horizon=h_mn)
    c_off_anchor = _graded_compression(world, cache, banks["same_off_anchor"], gamma=gamma, max_horizon=h_mn)
    c_diverse = _graded_compression(world, cache, banks["same_diverse"], gamma=gamma, max_horizon=h_mn)
    c_tilde = min(c_on, c_off_anchor, c_diverse)
    h_c_2 = _hill_gate(c_tilde, order=2)
    h_c_4 = _hill_gate(c_tilde, order=4)
    h_c_6 = _hill_gate(c_tilde, order=6)
    h_c = h_c_6
    q_l4 = cache.unique_queries

    # Pillar 4: Valid-conditioned goal-diverse edge & multi-hop progress realizability (L5)
    g_edge, g_edge_on, g_edge_off, g_edge_legacy = _goal_diverse_edge_realizability(world, cache, rng_g_on, rng_g_off)
    g_prog_on = _multihop_progress_realizability(world, cache, banks["on_nt"])
    g_prog_off = _multihop_progress_realizability(world, cache, banks["off_nt"])
    g_prog = math.sqrt(max(0.0, g_prog_on * g_prog_off))
    g_comb = min(g_edge, g_prog)
    g_comb_legacy = min(g_edge_legacy, g_prog)
    g_on = min(g_edge_on, g_prog_on)
    g_off = min(g_edge_off, g_prog_off)
    h_g_2 = _hill_gate(g_comb, order=2)
    h_g_4 = _hill_gate(g_comb, order=4)
    h_g_6 = _hill_gate(g_comb, order=6)
    h_g_2_legacy = _hill_gate(g_comb_legacy, order=2)
    h_g = h_g_6
    q_l5 = cache.unique_queries

    # Legacy unweighted linear product rungs (for ablation comparison)
    l3_lin_blend = _prod([s_blend_comb, t_comb])
    l4_lin_blend = _prod([s_blend_comb, t_comb, c_tilde])
    l5_lin_blend = _prod([s_blend_comb, t_comb, c_tilde, g_comb])
    l5_gmean_blend = _gmean([s_blend_comb, t_comb, c_tilde, g_comb])

    l3_lin_min = _prod([s_min_comb, t_comb])
    l4_lin_min = _prod([s_min_comb, t_comb, c_tilde])
    l5_lin_min = _prod([s_min_comb, t_comb, c_tilde, g_comb])
    l5_gmean_min = _gmean([s_min_comb, t_comb, c_tilde, g_comb])
    l5_lin_geom = _prod([s_geom_comb, t_comb, c_tilde, g_comb])

    # Zero-free-parameter behavioral core + symmetric order-k Hill gate family (p in {1/3, 1/2, 1}, k in {2, 4, 6})
    # (1) With S_r = rho_blend = sqrt(rho_geom * rho_min)
    l3_core_blend = _prod([s_on_blend, s_off_blend, t_comb])
    l3_core_half_blend = math.sqrt(max(0.0, l3_core_blend))
    l3_core_gmean_blend = _gmean([s_on_blend, s_off_blend, t_comb])
    l4_gated_blend = _prod([l3_core_blend, h_c_2])
    gated_prod_blend = _prod([l3_core_blend, h_c_2, h_g_2])
    gated_prod_v22_legacy = _prod([l3_core_blend, h_c_2, h_g_2_legacy])
    gated_prod_sqrt_blend = math.sqrt(max(0.0, gated_prod_blend))
    gated_core_blend = _prod([l3_core_gmean_blend, h_c_2, h_g_2])

    gated_core_h4_blend = _prod([l3_core_gmean_blend, h_c_4, h_g_4])
    gated_core_h6_blend = _prod([l3_core_gmean_blend, h_c_6, h_g_6])
    gated_half_h4_blend = _prod([l3_core_half_blend, h_c_4, h_g_4])
    gated_half_h6_blend = _prod([l3_core_half_blend, h_c_6, h_g_6])
    gated_prod_h4_blend = _prod([l3_core_blend, h_c_4, h_g_4])
    gated_prod_h6_blend = _prod([l3_core_blend, h_c_6, h_g_6])
    l4_core_h4_blend = _prod([l3_core_gmean_blend, h_c_4])
    l4_core_h6_blend = _prod([l3_core_gmean_blend, h_c_6])
    l4_half_h4_blend = _prod([l3_core_half_blend, h_c_4])
    l4_half_h6_blend = _prod([l3_core_half_blend, h_c_6])

    # (2) With S_r = rho_geom
    l3_core_geom = _prod([s_on_geom, s_off_geom, t_comb])
    l3_core_half_geom = math.sqrt(max(0.0, l3_core_geom))
    l3_core_gmean_geom = _gmean([s_on_geom, s_off_geom, t_comb])
    l4_gated_geom = _prod([l3_core_geom, h_c_2])
    gated_prod_geom = _prod([l3_core_geom, h_c_2, h_g_2])
    gated_prod_sqrt_geom = math.sqrt(max(0.0, gated_prod_geom))
    gated_core_geom = _prod([l3_core_gmean_geom, h_c_2, h_g_2])

    gated_core_h4_geom = _prod([l3_core_gmean_geom, h_c_4, h_g_4])
    gated_core_h6_geom = _prod([l3_core_gmean_geom, h_c_6, h_g_6])
    gated_half_h4_geom = _prod([l3_core_half_geom, h_c_4, h_g_4])
    gated_half_h6_geom = _prod([l3_core_half_geom, h_c_6, h_g_6])
    gated_prod_h4_geom = _prod([l3_core_geom, h_c_4, h_g_4])
    gated_prod_h6_geom = _prod([l3_core_geom, h_c_6, h_g_6])

    # Default aliases (updated to match frozen choice after Design-Set selection)
    s_on = s_on_blend
    s_off = s_off_blend
    s_comb = s_blend_comb

    return {
        # Raw pillars
        "v_on": v_on,
        "v_off": v_off,
        "s_on": s_on,
        "s_off": s_off,
        "s_on_geom": s_on_geom,
        "s_off_geom": s_off_geom,
        "s_on_blend": s_on_blend,
        "s_off_blend": s_off_blend,
        "s_comb": s_comb,
        "s_geom_comb": s_geom_comb,
        "s_min_comb": s_min_comb,
        "s_blend_comb": s_blend_comb,
        "t_on": t_on,
        "t_off": t_off,
        "t_comb": t_comb,
        "c_on": c_on,
        "c_off": c_off_anchor,
        "c_off_anchor": c_off_anchor,
        "c_diverse": c_diverse,
        "c_comb": c_tilde,
        "h_c": h_c,
        "h_c_2": h_c_2,
        "h_c_4": h_c_4,
        "h_c_6": h_c_6,
        "d_on": g_on,
        "d_off": g_off,
        "d_comb": g_comb,
        "g_edge": g_edge,
        "g_edge_legacy": g_edge_legacy,
        "g_edge_on": g_edge_on,
        "g_edge_off": g_edge_off,
        "g_prog": g_prog,
        "g_prog_on": g_prog_on,
        "g_prog_off": g_prog_off,
        "g_comb": g_comb,
        "g_comb_legacy": g_comb_legacy,
        "h_g": h_g,
        "h_g_2": h_g_2,
        "h_g_4": h_g_4,
        "h_g_6": h_g_6,
        "mu_on": s_on_d["mu_bar"],
        "mu_off": s_off_d["mu_bar"],
        # Legacy ablation ladder rungs (linear C_tilde, G)
        "L0_on_val": l0,
        "L1_comb_val": l1,
        "L2_val_arr": l2,
        "L3_prod": l3_core_gmean_blend,
        "L3_gmean": l3_core_gmean_blend,
        "L3_min": min(s_blend_comb, t_comb),
        "L4_prod": l4_core_h6_blend,
        "L4_gmean": _gmean([s_blend_comb, t_comb, c_tilde]),
        "L4_min": min(s_blend_comb, t_comb, c_tilde),
        "L5_prod": gated_core_h6_blend,
        "L5_gmean": l5_gmean_blend,
        "L5_min": min(s_blend_comb, t_comb, c_tilde, g_comb),
        # Linear v2.1 formula variants (with fixes 1-3)
        "L3_lin_blend": l3_lin_blend,
        "L4_lin_blend": l4_lin_blend,
        "L5_lin_blend": l5_lin_blend,
        "L5_lin_geom": l5_lin_geom,
        "L3_prod_smin": l3_lin_min,
        "L4_prod_smin": l4_lin_min,
        "L5_prod_smin": l5_lin_min,
        "L5_gmean_smin": l5_gmean_min,
        "L5_prod_sgeom": l5_lin_geom,
        # Rebalanced behavioral core + Hill-gated Design-Set candidates (v2.2 and v2.3)
        "L3_core_blend": l3_core_blend,
        "L3_core_half_blend": l3_core_half_blend,
        "L3_core_gmean_blend": l3_core_gmean_blend,
        "L4_gated_blend": l4_gated_blend,
        "L4_core_h4_blend": l4_core_h4_blend,
        "L4_core_h6_blend": l4_core_h6_blend,
        "L4_half_h4_blend": l4_half_h4_blend,
        "L4_half_h6_blend": l4_half_h6_blend,
        "GatedProd_v22_legacy": gated_prod_v22_legacy,
        "GatedProd_blend": gated_prod_blend,
        "GatedProdSqrt_blend": gated_prod_sqrt_blend,
        "GatedCore_blend": gated_core_blend,
        "GatedCore_h4_blend": gated_core_h4_blend,
        "GatedCore_h6_blend": gated_core_h6_blend,
        "GatedHalf_h4_blend": gated_half_h4_blend,
        "GatedHalf_h6_blend": gated_half_h6_blend,
        "GatedProd_h4_blend": gated_prod_h4_blend,
        "GatedProd_h6_blend": gated_prod_h6_blend,
        "L3_core_geom": l3_core_geom,
        "L4_gated_geom": l4_gated_geom,
        "GatedProd_geom": gated_prod_geom,
        "GatedProdSqrt_geom": gated_prod_sqrt_geom,
        "GatedCore_geom": gated_core_geom,
        "GatedCore_h4_geom": gated_core_h4_geom,
        "GatedCore_h6_geom": gated_core_h6_geom,
        "GatedHalf_h4_geom": gated_half_h4_geom,
        "GatedHalf_h6_geom": gated_half_h6_geom,
        "GatedProd_h4_geom": gated_prod_h4_geom,
        "GatedProd_h6_geom": gated_prod_h6_geom,
        # Query counts
        "queries_L2": float(q_l2),
        "queries_L3": float(q_l3),
        "queries_L4": float(q_l4),
        "queries_L5": float(q_l5),
        "queries_banks": float(q_after_banks),
    }
