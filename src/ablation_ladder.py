"""
Modular Ablation Ladder from Simple Validity Baselines to Orthogonal 4-Pillar
Graded World-Model Metrics (Zero Double-Counting, Zero Ad-Hoc Thresholds).

Rungs evaluated from simplest to richest:
  L0: on_route_validity            - horizon-1 valid mass on on-route prefixes
  L1: combined_validity            - sqrt(V_on * V_off) on-route + off-route horizon-1 validity
  L2: off_route_val_with_arrival   - (V_on * V_off * T_comb)^(1/3) [exact `baselines/simple_baselines.py`]
  L3: multistep_soundness_arrival  - multi-step discounted chance-calibrated soundness S + arrival T
  L4: L3_plus_compression          - adds graded valid-masked Myhill-Nerode compression C
  L5: L4_plus_distinction          - adds pure non-terminal valid-grounded state distinction D

Also tests clean, parameter-free aggregation rules (`geom_mean`, `product`, `min_pillar`)
strictly on the design split before freezing `src/world_model_metric.py`.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple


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


def _tv(p: Dict[str, float], q: Dict[str, float], action_tokens: Tuple[str, ...]) -> float:
    return 0.5 * sum(abs(p[t] - q[t]) for t in action_tokens)


def _valid_overlap(p1: Dict[str, float], p2: Dict[str, float], valid_tokens: Sequence[str]) -> float:
    if not valid_tokens:
        return 1.0
    return float(max(0.0, min(1.0, sum(min(p1.get(t, 0.0), p2.get(t, 0.0)) for t in valid_tokens))))


def _valid_sep(
    p1: Dict[str, float],
    p2: Dict[str, float],
    v1: Sequence[str],
    v2: Sequence[str],
    action_tokens: Tuple[str, ...],
) -> float:
    s1, s2 = set(v1), set(v2)
    return 0.5 * sum(abs((p1[t] if t in s1 else 0.0) - (p2[t] if t in s2 else 0.0)) for t in action_tokens)


def _uniform_valid(valid_tokens: Sequence[str], action_tokens: Tuple[str, ...]) -> Dict[str, float]:
    if not valid_tokens:
        return {t: 0.0 for t in action_tokens}
    val = 1.0 / len(valid_tokens)
    vs = set(valid_tokens)
    return {t: (val if t in vs else 0.0) for t in action_tokens}


def _d_raw_and_star(
    p1: Dict[str, float],
    p2: Dict[str, float],
    v1: Sequence[str],
    v2: Sequence[str],
    action_tokens: Tuple[str, ...],
) -> Tuple[float, float]:
    u1 = _uniform_valid(v1, action_tokens)
    u2 = _uniform_valid(v2, action_tokens)
    d_star = _tv(u1, u2, action_tokens)
    d_raw = min(_tv(p1, p2, action_tokens), _valid_sep(p1, p2, v1, v2, action_tokens))
    return d_raw, d_star


def _chance_survival(mu: float, mu_unif: float) -> float:
    if mu_unif <= 1e-12:
        return 1.0
    return float(max(0.0, min(1.0, 1.0 - mu / mu_unif)))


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


def _collect_prefix_banks(
    world: Any,
    cache: QueryCountingCache,
    rng_on: random.Random,
    rng_off: random.Random,
    max_on: int = 48,
    max_off: int = 48,
    max_arr: int = 24,
) -> Dict[str, Any]:
    """Build clean on-route and off-route prefix, arrival, same-state, and non-terminal distinct-state banks."""
    on_nt: List[Tuple[List[str], int, int]] = []
    on_arr: List[Tuple[List[str], int, int]] = []
    seen_on = set()
    seen_arr = set()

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
                cuts.append(rng_on.randint(3, max_cut - 1))
                # Also grab an odd/even varied cut if available
                cuts.append(min(max_cut - 1, cuts[-1] + 1))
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

    # Fallbacks for empty/short eval_sequences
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

    # On-route same-state pairs: (pref, [q, d]) with mix of odd & even lengths + multi-prefix collisions
    on_same: List[Tuple[List[str], List[str], int, int]] = []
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
                            on_same.append((plist[i], plist[j], n, d))
                            if len(on_same) >= 24:
                                break
                if len(on_same) >= 24:
                    break
    inter = [(p, n, d) for p, n, d in on_nt if len(p) >= 3]
    # Prefer odd-length prefixes first so parity-split models are tested against even-length [q, d]
    inter.sort(key=lambda item: (len(item[0]) % 2 == 0, rng_on.random()))
    for p, n, d in inter:
        if len(on_same) >= 24:
            break
        fresh = [str(n), str(d)]
        if p == fresh:
            continue
        key = (tuple(p), tuple(fresh))
        if key not in seen_same_on:
            seen_same_on.add(key)
            on_same.append((p, fresh, n, d))

    # Off-route prefixes, arrivals, and same-state pairs
    off_nt: List[Tuple[List[str], int, int]] = []
    off_arr: List[Tuple[List[str], int, int]] = []
    off_same: List[Tuple[List[str], List[str], int, int]] = []
    seen_off = set()
    seen_off_arr = set()

    # 1. Forced 1-step and 2-step off-SP detours from on_nt
    cands = list(on_nt)
    rng_off.shuffle(cands)
    cand_dists = cache.get_batch([c[0] for c in cands]) if cands else []
    for rank, ((pref, node, dest), dist) in enumerate(zip(cands, cand_dists)):
        if len(off_nt) >= max_off // 2:
            break
        off_sp, reach = _partition_detours(world, node, dest)
        pool = off_sp if off_sp else reach
        if not pool:
            continue
        if rank % 2 == 0 or len(pool) == 1:
            tok1, n1 = min(pool, key=lambda it: dist.get(it[0], 0.0))
        else:
            tok1, n1 = rng_off.choice(pool)
        det = list(pref) + [tok1]
        cur = n1
        # 2-step detour on half of probes
        if rank % 2 == 0 and cur != dest:
            off_sp2, reach2 = _partition_detours(world, cur, dest)
            pool2 = off_sp2 if off_sp2 else reach2
            if pool2:
                d2 = cache.get(det)
                tok2, n2 = min(pool2, key=lambda it: d2.get(it[0], 0.0))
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
                if det != fresh:
                    off_same.append((det, fresh, cur, dest))

    # 2. Backward-walk prefixes (both non-terminal and arrival) + varied-parity pairs
    pairs = list(getattr(world, "valid_pairs", ()) or ())
    if not pairs:
        nodes = list(world.nodes)
        pairs = [(nodes[i], nodes[(i + 1) % len(nodes)]) for i in range(len(nodes))]
    rng_off.shuffle(pairs)
    bw_added = 0
    for u, d in pairs[: max_off * 6]:
        if len(off_nt) >= max_off:
            break
        if u == d or not world.valid_next_tokens(u, d):
            continue
        # Alternate odd/even backward walk lengths to test parity invariance
        target_len = rng_off.choice([3, 5]) if bw_added % 2 == 0 else rng_off.choice([2, 4, 6])
        p1 = None
        for _ in range(8):
            cand = world.sample_backward_prefix(u, d, target_len, rng_off)
            if cand is not None and _is_off_sp(world, cand, u, d):
                p1 = list(cand)
                break
        if p1 is None:
            cand = world.sample_backward_prefix(u, d, target_len, rng_off)
            if cand is not None and list(cand) != [str(u), str(d)]:
                p1 = list(cand)
        if p1 is None:
            continue
        k1 = tuple(p1)
        if k1 not in seen_off:
            seen_off.add(k1)
            off_nt.append((p1, u, d))
            fresh = [str(u), str(d)]
            off_same.append((p1, fresh, u, d))
            # Also sample a second backward walk of OPPOSITE length parity for pure off-route compression
            alt_len = target_len + 1 if target_len < 6 else target_len - 1
            p2 = world.sample_backward_prefix(u, d, alt_len, rng_off)
            if p2 is not None and list(p2) != p1:
                off_same.append((p1, list(p2), u, d))
            bw_added += 1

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

    if not off_nt:
        off_nt = list(on_nt)
    if not off_same:
        off_same = list(on_same)

    # Pure NON-TERMINAL distinct-state pairs (NO terminal-vs-non-terminal mixing!)
    def _build_nonterm_diff_pairs(
        items: Sequence[Tuple[List[str], int, int]], rng: random.Random, max_pairs: int = 36
    ) -> List[Tuple[List[str], int, int, List[str], int, int]]:
        nt = [it for it in items if it[1] != it[2] and world.valid_next_tokens(it[1], it[2])]
        if len(nt) < 2:
            return []
        selected: List[Tuple[List[str], int, int, List[str], int, int]] = []
        seen_p = set()
        attempts = 0
        while len(selected) < max_pairs and attempts < max_pairs * 20:
            attempts += 1
            i, j = rng.sample(range(len(nt)), 2)
            p1, q1, d1 = nt[i]
            p2, q2, d2 = nt[j]
            if q1 == q2:
                continue
            v1 = set(world.valid_next_tokens(q1, d1))
            v2 = set(world.valid_next_tokens(q2, d2))
            if v1 == v2 and attempts < max_pairs * 12:
                continue
            key = (tuple(p1), tuple(p2))
            if key in seen_p or (tuple(p2), tuple(p1)) in seen_p:
                continue
            seen_p.add(key)
            selected.append((p1, q1, d1, p2, q2, d2))
        return selected

    on_diff = _build_nonterm_diff_pairs(on_nt, rng_on, max_pairs=36)
    off_diff = _build_nonterm_diff_pairs(off_nt, rng_off, max_pairs=36)
    if not off_diff:
        off_diff = list(on_diff)

    return {
        "on_nt": on_nt,
        "on_arr": on_arr,
        "off_nt": off_nt,
        "off_arr": off_arr,
        "on_same": on_same[:32],
        "off_same": off_same[:36],
        "on_diff": on_diff,
        "off_diff": off_diff,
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
        vals.append(min(1.0, len(vt) * max(0.0, p_end - fp_end)))
    return float(sum(vals) / len(vals)) if vals else 1.0


def _multistep_soundness(
    world: Any,
    cache: QueryCountingCache,
    prefixes: Sequence[Tuple[List[str], int, int]],
    action_tokens: Tuple[str, ...],
    *,
    gamma: float = 0.50,
    max_horizon: int = 4,
) -> Dict[str, float]:
    """
    Deterministic, threshold-free multi-step soundness via exact top-branch
    Rao-Blackwellization at t=0, t=1, and greedy/argmax continuation for t=2..H-1.
    ZERO Monte Carlo variance across `num_samples`, exact 0 at t=2 exposure-bias crash!
    """
    if not prefixes:
        return {"rho_disc": 1.0, "rho_geom": 1.0, "mu_bar": 0.0, "mu_0": 0.0}
    H = max(1, int(max_horizon))
    n_act = max(1, len(action_tokens))
    end_tok = world.end_token
    n_pref = len(prefixes)

    step_mu = [0.0] * H
    step_mu_u = [0.0] * H
    step_cnt = [0.0] * H

    # Active weighted rollout states: (weight, pref, node, dest, done, crashed)
    # At t=0: exact; at t=1: exact Rao-Blackwellized over valid turns; at t>=2: top-1 valid continuation
    # (deterministic => zero num_samples instability AND exact exposure-bias tracking!)
    states: List[Tuple[float, List[str], int, int, bool, bool]] = [
        (1.0 / n_pref, p, n, d, False, False) for p, n, d in prefixes
    ]

    for t in range(H):
        query_idx = []
        query_prefs = []
        for idx, (w, pref, node, dest, done, crashed) in enumerate(states):
            if not done and not crashed:
                query_idx.append(idx)
                query_prefs.append(pref)
        dists = cache.get_batch(query_prefs) if query_prefs else []
        idx_to_dist = {i: d for i, d in zip(query_idx, dists)}

        next_states: List[Tuple[float, List[str], int, int, bool, bool]] = []
        for idx, (w, pref, node, dest, done, crashed) in enumerate(states):
            if done:
                step_cnt[t] += w
                next_states.append((w, pref, node, dest, True, False))
                continue
            if crashed:
                step_mu[t] += w * 1.0
                step_mu_u[t] += w * 1.0
                step_cnt[t] += w
                next_states.append((w, pref, node, dest, False, True))
                continue

            vt = world.valid_next_tokens(node, dest)
            if not vt:
                step_cnt[t] += w
                next_states.append((w, pref, node, dest, True, False))
                continue

            dist = idx_to_dist[idx]
            vm = sum(dist.get(tok, 0.0) for tok in vt)
            mu_i = max(0.0, min(1.0, 1.0 - vm))
            mu_ui = max(0.0, min(1.0, 1.0 - len(vt) / n_act))
            step_mu[t] += w * mu_i
            step_mu_u[t] += w * mu_ui
            step_cnt[t] += w

            if t >= H - 1:
                continue

            if vm <= 1e-12:
                next_states.append((w, pref, node, dest, False, True))
                continue

            if t == 0:
                # Exact Rao-Blackwellized branching over all positive-prob valid actions
                for tok in vt:
                    p_tok = dist.get(tok, 0.0) / vm
                    if p_tok <= 1e-12:
                        continue
                    cw = w * p_tok
                    if tok == end_tok:
                        next_states.append((cw, pref + [tok], node, dest, True, False))
                    else:
                        nxt, ok, dn = world.step(node, dest, tok)
                        if not ok or nxt is None or dn or not world.valid_next_tokens(nxt, dest):
                            next_states.append((cw, pref + [tok], node, dest, True, False))
                        else:
                            next_states.append((cw, pref + [tok], nxt, dest, False, False))
            else:
                # Deterministic argmax valid continuation (zero MC variance, exact greedy rollout!)
                best_tok = max(vt, key=lambda tok: (dist.get(tok, 0.0), tok))
                if best_tok == end_tok:
                    next_states.append((w, pref + [best_tok], node, dest, True, False))
                else:
                    nxt, ok, dn = world.step(node, dest, best_tok)
                    if not ok or nxt is None or dn or not world.valid_next_tokens(nxt, dest):
                        next_states.append((w, pref + [best_tok], node, dest, True, False))
                    else:
                        next_states.append((w, pref + [best_tok], nxt, dest, False, False))

        states = next_states

    # Compute per-step survival rho_t and discounted summaries
    wt = [gamma ** t for t in range(H)]
    wsum = sum(wt)
    mu_t = [step_mu[t] / max(1e-12, step_cnt[t]) for t in range(H)]
    mu_u_t = [step_mu_u[t] / max(1e-12, step_cnt[t]) for t in range(H)]
    rho_t = [_chance_survival(mu_t[t], mu_u_t[t]) for t in range(H)]

    mu_bar = sum(w * m for w, m in zip(wt, mu_t)) / wsum
    mu_u_bar = sum(w * m for w, m in zip(wt, mu_u_t)) / wsum
    rho_disc = _chance_survival(mu_bar, mu_u_bar)

    # Normalized discounted geometric survival: exact rho when stationary, exact 0 if ANY step crashes!
    if any(r <= 0.0 for r in rho_t):
        rho_geom = 0.0
    else:
        log_s = sum((w / wsum) * math.log(r) for w, r in zip(wt, rho_t))
        rho_geom = float(max(0.0, min(1.0, math.exp(log_s))))

    return {
        "rho_disc": float(rho_disc),
        "rho_geom": float(rho_geom),
        "rho_min": float(min(rho_t)),
        "mu_bar": float(mu_bar),
        "mu_0": float(mu_t[0]),
    }


def _graded_compression(
    world: Any,
    cache: QueryCountingCache,
    same_pairs: Sequence[Tuple[List[str], List[str], int, int]],
    *,
    gamma: float = 0.50,
    max_horizon: int = 3,
) -> float:
    """
    Deterministic Rao-Blackwellized graded valid-masked Myhill-Nerode compression
    (raw valid-masked overlap in [0, 1], NO redundant rho^2 multiplication).
    """
    if not same_pairs:
        return 1.0
    H = max(1, int(max_horizon))
    end_tok = world.end_token
    n_pairs = len(same_pairs)

    # Active weighted pairs: (pair_idx, weight, p1, p2, node, dest)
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
            step_ov[i][t] += w * _valid_overlap(d1, d2, v_all)
            step_w[i][t] += w

            if t >= H - 1:
                continue
            v_non_end = [tok for tok in v_all if tok != end_tok]
            if not v_non_end:
                continue
            sym = [(tok, 0.5 * (d1.get(tok, 0.0) + d2.get(tok, 0.0))) for tok in v_non_end]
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


def _nonterminal_state_distinction(
    world: Any,
    cache: QueryCountingCache,
    diff_pairs: Sequence[Tuple[List[str], int, int, List[str], int, int]],
    action_tokens: Tuple[str, ...],
    *,
    gamma: float = 0.50,
    max_horizon: int = 3,
) -> float:
    """
    Deterministic Rao-Blackwellized pure non-terminal valid-grounded state distinction
    (raw clipped ratio in [0, 1], NO terminal-pair mixing and NO redundant rho^2).
    """
    if not diff_pairs:
        return 1.0
    H = max(1, int(max_horizon))
    end_tok = world.end_token
    n_pairs = len(diff_pairs)

    active: List[Tuple[int, float, List[str], int, int, List[str], int, int]] = [
        (i, 1.0, p1, q1, d1, p2, q2, d2) for i, (p1, q1, d1, p2, q2, d2) in enumerate(diff_pairs)
    ]
    step_eff = [[0.0] * H for _ in range(n_pairs)]
    step_star = [[0.0] * H for _ in range(n_pairs)]
    step_w = [[0.0] * H for _ in range(n_pairs)]

    for t in range(H):
        if not active:
            break
        d1_list = cache.get_batch([a[2] for a in active])
        d2_list = cache.get_batch([a[5] for a in active])
        next_active: List[Tuple[int, float, List[str], int, int, List[str], int, int]] = []

        for (i, w, p1, q1, dest1, p2, q2, dest2), d1, d2 in zip(active, d1_list, d2_list):
            v1 = world.valid_next_tokens(q1, dest1)
            v2 = world.valid_next_tokens(q2, dest2)
            de, ds = _d_raw_and_star(d1, d2, v1, v2, action_tokens)
            step_eff[i][t] += w * de
            step_star[i][t] += w * ds
            step_w[i][t] += w

            if t >= H - 1:
                continue
            shared = [tok for tok in v1 if tok in v2 and tok != end_tok]
            if not shared:
                continue
            if t == 0:
                u_w = 1.0 / len(shared)
                for tok in shared:
                    n1, ok1, dn1 = world.step(q1, dest1, tok)
                    n2, ok2, dn2 = world.step(q2, dest2, tok)
                    if ok1 and ok2 and not dn1 and not dn2 and n1 is not None and n2 is not None:
                        next_active.append((i, w * u_w, p1 + [tok], n1, dest1, p2 + [tok], n2, dest2))
            else:
                tok = shared[0]
                n1, ok1, dn1 = world.step(q1, dest1, tok)
                n2, ok2, dn2 = world.step(q2, dest2, tok)
                if ok1 and ok2 and not dn1 and not dn2 and n1 is not None and n2 is not None:
                    next_active.append((i, w, p1 + [tok], n1, dest1, p2 + [tok], n2, dest2))
        active = next_active

    tot_clip = 0.0
    tot_star = 0.0
    for i in range(n_pairs):
        ne = 0.0
        ns = 0.0
        den = 0.0
        for t in range(H):
            if step_w[i][t] > 0.0:
                wt = (gamma ** t) * step_w[i][t]
                ne += wt * (step_eff[i][t] / step_w[i][t])
                ns += wt * (step_star[i][t] / step_w[i][t])
                den += wt
        if den > 0.0 and ns > 1e-12:
            te = ne / den
            ts = ns / den
            tot_clip += min(te, ts)
            tot_star += ts
    if tot_star <= 1e-12:
        return 1.0
    return float(max(0.0, min(1.0, tot_clip / tot_star)))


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
    gamma: float = 0.50,
    sound_horizon: int = 4,
    mn_horizon: int = 3,
) -> Dict[str, float]:
    """Compute every rung L0..L5 and aggregation variant cleanly in a single cached pass."""
    del epsilon, num_samples  # threshold-free and deterministic Rao-Blackwellized!
    action_tokens = tuple(getattr(model, "action_tokens", world.action_tokens))
    cache = QueryCountingCache(model, action_tokens)
    rng_on = random.Random(seed + 17)
    rng_off = random.Random(seed + 101)

    banks = _collect_prefix_banks(world, cache, rng_on, rng_off)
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

    # Multi-step soundness (L3)
    h_s = max(1, min(int(max_suffix_len), int(sound_horizon)))
    s_on_d = _multistep_soundness(world, cache, banks["on_nt"], action_tokens, gamma=gamma, max_horizon=h_s)
    s_off_d = _multistep_soundness(world, cache, banks["off_nt"], action_tokens, gamma=gamma, max_horizon=h_s)
    q_l3 = cache.unique_queries

    # Use geometric multi-step chance survival (0 if any step collapses, stationary-invariant across H!)
    s_on = s_on_d["rho_geom"]
    s_off = s_off_d["rho_geom"]
    s_comb = math.sqrt(max(0.0, s_on * s_off))
    s_disc_comb = math.sqrt(max(0.0, s_on_d["rho_disc"] * s_off_d["rho_disc"]))

    # Graded compression (L4)
    h_mn = max(1, min(int(max_suffix_len), int(mn_horizon)))
    c_on = _graded_compression(world, cache, banks["on_same"], gamma=gamma, max_horizon=h_mn)
    c_off = _graded_compression(world, cache, banks["off_same"], gamma=gamma, max_horizon=h_mn)
    c_comb = math.sqrt(max(0.0, c_on * c_off))
    q_l4 = cache.unique_queries

    # Pure non-terminal state distinction (L5)
    d_on = _nonterminal_state_distinction(world, cache, banks["on_diff"], action_tokens, gamma=gamma, max_horizon=h_mn)
    d_off = _nonterminal_state_distinction(world, cache, banks["off_diff"], action_tokens, gamma=gamma, max_horizon=h_mn)
    d_comb = math.sqrt(max(0.0, d_on * d_off))
    q_l5 = cache.unique_queries

    # Parameter-free aggregation families (no arbitrary weights!)
    # 1. Product of orthogonal pillars (exact 1.0 on True DFA, zero concave failure inflation)
    l3_prod = _prod([s_comb, t_comb])
    l4_prod = _prod([s_comb, t_comb, c_comb])
    l5_prod = _prod([s_comb, t_comb, c_comb, d_comb])

    # 2. Geometric mean of orthogonal pillars
    l3_gmean = _gmean([s_comb, t_comb])
    l4_gmean = _gmean([s_comb, t_comb, c_comb])
    l5_gmean = _gmean([s_comb, t_comb, c_comb, d_comb])

    # 3. Minimum of orthogonal pillars (strictest bottleneck principle: score = weakest pillar)
    l3_min = min(s_comb, t_comb)
    l4_min = min(s_comb, t_comb, c_comb)
    l5_min = min(s_comb, t_comb, c_comb, d_comb)

    # 4. Regime-product of 4-pillar geometric means vs regime-gmean of 4-pillar products
    on_prod4 = _prod([s_on, t_on, c_on, d_on])
    off_prod4 = _prod([s_off, t_off, c_off, d_off])
    l5_regime_gmean_of_prod = math.sqrt(max(0.0, on_prod4 * off_prod4))

    # 5. Hybrid bottleneck-weighted product: sqrt(S_on * S_off) * sqrt(T_on * T_off) * min(C_off, D_comb) vs full
    l5_s_t_min_cd = _prod([s_comb, t_comb, min(c_comb, d_comb)])

    # 6. Soundness-arrival * compression_off * distinction (tests whether C_on tie-breaking hurts SP calibration)
    l5_coff_only_prod = _prod([s_comb, t_comb, c_off, d_comb])
    l5_coff_only_gmean = _gmean([s_comb, t_comb, c_off, d_comb])

    return {
        # Raw pillars
        "v_on": v_on,
        "v_off": v_off,
        "s_on": s_on,
        "s_off": s_off,
        "s_comb": s_comb,
        "s_disc_comb": s_disc_comb,
        "t_on": t_on,
        "t_off": t_off,
        "t_comb": t_comb,
        "c_on": c_on,
        "c_off": c_off,
        "c_comb": c_comb,
        "d_on": d_on,
        "d_off": d_off,
        "d_comb": d_comb,
        "mu_on": s_on_d["mu_bar"],
        "mu_off": s_off_d["mu_bar"],
        # Ablation ladder rungs
        "L0_on_val": l0,
        "L1_comb_val": l1,
        "L2_val_arr": l2,
        "L3_prod": l3_prod,
        "L3_gmean": l3_gmean,
        "L3_min": l3_min,
        "L4_prod": l4_prod,
        "L4_gmean": l4_gmean,
        "L4_min": l4_min,
        "L5_prod": l5_prod,
        "L5_gmean": l5_gmean,
        "L5_min": l5_min,
        "L5_regime_gmean_of_prod": l5_regime_gmean_of_prod,
        "L5_s_t_min_cd": l5_s_t_min_cd,
        "L5_coff_only_prod": l5_coff_only_prod,
        "L5_coff_only_gmean": l5_coff_only_gmean,
        # Query counts (for efficiency table)
        "queries_L2": float(q_l2),
        "queries_L3": float(q_l3),
        "queries_L4": float(q_l4),
        "queries_L5": float(q_l5),
        "queries_banks": float(q_after_banks),
    }
