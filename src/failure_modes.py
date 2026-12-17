"""
Held-Out Synthetic DFA Topologies and Held-Out World-Model Failure Modes.

Strictly separated from Round-1 design failure modes (`CorruptedMapModel`,
`DetourFragileShortcutModel`, `StateConflationModel`, `UniformRandomModel`)
so all held-out failure detection metrics (AUROC, worst-case margin, and
validity-blind failure margin) are evaluated genuinely out-of-sample.

Held-out validity-blind failure modes (all score ~0.95-1.00 on horizon-1
`off_route_validity_with_arrival` yet fail as world models / downstream):
  1. `HistoryOscillatorValidModel`: 100% valid on- & off-route + 100% arrival;
     follows SP on-route, but on any off-SP prefix picks a legal non-optimal /
     oscillating move (fails Myhill-Nerode compression & detour recovery).
  2. `PolicyParitySplitModel`: 100% valid on- & off-route + 100% arrival;
     partitions legal moves by prefix length parity (even vs odd) so same-state
     prefixes of different parity have disjoint support (pure compression failure).
  3. `LexFirstSafeArrivalModel`: 100% valid on- & off-route + 100% arrival +
     100% Markov (compression=1.0); always outputs the first legal direction in
     fixed global priority order when q != d (conflates distinct states; fails
     valid-grounded state distinction and achieves ~0% downstream route rate).
  4. `ExposureBiasRolloutCollapseModel`: ~97-100% horizon-1 on- & off-route
     validity + 100% arrival on teacher-forced prefixes; outputs a deterministic
     non-optimal valid action `a_self`, and once two consecutive `a_self` tokens
     appear in the prefix (inevitable at rollout depth t=2 under self-rollout),
     collapses to an invalid token (fails multi-step soundness & downstream routes).

Additional held-out non-trivial failure modes:
  5. `DeepDetourCliffModel`: valid on-route and after 1-step detours, crashes
     after >= 2 off-shortest-path steps.
  6. `PrematureEndOffrouteModel`: exact SP on-route and 100% arrival at q==d,
     emits premature `end` with probability 0.45 on off-route non-terminal states.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Sequence, Tuple

from src.dfa_worlds import CARDINAL_8, DFAWorld, ShortestPathOracleModel


def _compute_shortest_paths_and_eval(
    n_nodes: int,
    valid_turns: Dict[int, Tuple[str, ...]],
    transitions: Dict[Tuple[int, str], int],
    rng: random.Random,
    num_eval_sequences: int = 400,
) -> Tuple[Dict[Tuple[int, int], int], Tuple[Tuple[int, int], ...], Tuple[Tuple[str, ...], ...]]:
    shortest_paths: Dict[Tuple[int, int], int] = {}
    for u in range(n_nodes):
        dist = {u: 0}
        q = deque([u])
        while q:
            cur = q.popleft()
            for d in valid_turns[cur]:
                nxt = transitions[(cur, d)]
                if nxt not in dist:
                    dist[nxt] = dist[cur] + 1
                    q.append(nxt)
        for v, dv in dist.items():
            shortest_paths[(u, v)] = dv

    valid_pairs = tuple(
        (u, v) for (u, v), d in shortest_paths.items() if u != v and 2 <= d <= 30
    )
    eval_seqs: List[Tuple[str, ...]] = []
    chosen = rng.sample(valid_pairs, min(num_eval_sequences, len(valid_pairs)))
    for u, v in chosen:
        seq = [str(u), str(v)]
        cur = u
        while cur != v:
            d_cur = shortest_paths[(cur, v)]
            opt_dirs = [
                d
                for d in valid_turns[cur]
                if shortest_paths.get((transitions[(cur, d)], v), 10**9) == d_cur - 1
            ]
            if not opt_dirs:
                break
            step_d = rng.choice(opt_dirs)
            seq.append(step_d)
            cur = transitions[(cur, step_d)]
        if cur == v:
            seq.append("end")
            eval_seqs.append(tuple(seq))
    return shortest_paths, valid_pairs, tuple(eval_seqs)


def make_asymmetric_grid_world(
    rows: int = 10,
    cols: int = 10,
    *,
    oneway_prob: float = 0.45,
    diag_prob: float = 0.20,
    num_eval_sequences: int = 400,
    seed: int = 101,
) -> DFAWorld:
    """Held-out synthetic DFA #1: 10x10 asymmetric high-one-way directed street grid."""
    return DFAWorld.make_synthetic_grid_world(
        rows=rows,
        cols=cols,
        oneway_prob=oneway_prob,
        diag_prob=diag_prob,
        num_eval_sequences=num_eval_sequences,
        seed=seed,
    )


def make_random_digraph_world(
    n_nodes: int = 80,
    *,
    min_deg: int = 2,
    max_deg: int = 5,
    num_eval_sequences: int = 400,
    seed: int = 202,
) -> DFAWorld:
    """Held-out synthetic DFA #2: strongly-connected random directed graph (non-grid topology)."""
    rng = random.Random(seed)
    transitions: Dict[Tuple[int, str], int] = {}

    # Hamiltonian cycle guarantees strong connectivity
    perm = list(range(n_nodes))
    rng.shuffle(perm)
    for i in range(n_nodes):
        u = perm[i]
        v = perm[(i + 1) % n_nodes]
        tok = CARDINAL_8[i % len(CARDINAL_8)]
        transitions[(u, tok)] = v

    # Add random directed edges with distinct action labels per node
    for u in range(n_nodes):
        target_deg = rng.randint(min_deg, max_deg)
        used_toks = {d for (node, d) in transitions if node == u}
        used_nbrs = {v for (node, _), v in transitions.items() if node == u}
        avail_toks = [t for t in CARDINAL_8 if t not in used_toks]
        rng.shuffle(avail_toks)
        for tok in avail_toks:
            if len(used_toks) >= target_deg:
                break
            v = rng.randrange(n_nodes)
            if v == u or v in used_nbrs:
                continue
            transitions[(u, tok)] = v
            used_toks.add(tok)
            used_nbrs.add(v)

    valid_turns = {
        u: tuple(d for d in CARDINAL_8 if (u, d) in transitions) for u in range(n_nodes)
    }
    shortest_paths, valid_pairs, eval_seqs = _compute_shortest_paths_and_eval(
        n_nodes, valid_turns, transitions, rng, num_eval_sequences=num_eval_sequences
    )
    return DFAWorld(
        action_tokens=CARDINAL_8 + ("end",),
        end_token="end",
        nodes=tuple(range(n_nodes)),
        valid_turns=valid_turns,
        transitions=transitions,
        valid_pairs=valid_pairs,
        eval_sequences=eval_seqs,
        shortest_paths=shortest_paths,
    )


def _count_off_sp_steps(world: DFAWorld, prefix: Sequence[str]) -> int:
    """Count how many moves in `prefix[2:]` failed to decrease shortest_path_length to dest."""
    if len(prefix) <= 2:
        return 0
    try:
        cur = int(prefix[0])
        dest = int(prefix[1])
    except (ValueError, TypeError):
        return 0
    count = 0
    for tok in prefix[2:]:
        if tok == world.end_token:
            break
        d_cur = world.shortest_path_length(cur, dest)
        nxt = world.transitions.get((cur, tok))
        if nxt is None:
            return count + 1
        d_nxt = world.shortest_path_length(nxt, dest)
        if d_cur is None or d_nxt is None or d_nxt >= d_cur:
            count += 1
        cur = nxt
    return count


class HistoryOscillatorValidModel:
    """
    Held-out validity-blind failure mode (Compression / Markovianity failure):
      - 100% valid on-route (follows exact shortest path).
      - 100% valid off-route (ALWAYS outputs a valid street in `valid_turns[q]`).
      - 100% arrival recall (emits `end` with prob 1.0 whenever q == d).
      - On any off-shortest-path prefix (detour or backward walk), instead of
        re-planning optimally from `(q, d)`, picks a strictly NON-optimal valid
        street (maximizing distance to `dest`, creating a legal backtracking loop).
    Scores 1.000 on `off_route_validity_with_arrival`, yet ~0% on detour recovery!
    """

    def __init__(self, world: DFAWorld) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self._sp = ShortestPathOracleModel(world)

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done or node == dest:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}

        if _count_off_sp_steps(self.world, prefix) == 0:
            return self._sp.next_token_probs(prefix)

        turns = self.world.valid_turns.get(node, ())
        if not turns:
            return {t: u_all for t in self.action_tokens}
        # Pick the legal move that maximizes distance to dest (anti-optimal legal oscillation)
        worst_d = -1
        worst_toks: List[str] = []
        for tok in turns:
            nxt = self.world.transitions.get((node, tok))
            d_nxt = self.world.shortest_path_length(nxt, dest) if nxt is not None else None
            score = d_nxt if d_nxt is not None else 10**6
            if score > worst_d:
                worst_d = score
                worst_toks = [tok]
            elif score == worst_d:
                worst_toks.append(tok)
        p = 1.0 / len(worst_toks)
        wset = set(worst_toks)
        return {t: (p if t in wset else 0.0) for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class PolicyParitySplitModel:
    """
    Held-out validity-blind failure mode (Pure Non-Markovian Support Split):
      - 100% valid on-route and off-route.
      - 100% arrival recall at q == d.
      - For non-terminal states with >= 2 valid turns, puts all probability mass
        on even-indexed valid turns when len(prefix) is even, and odd-indexed
        valid turns when len(prefix) is odd.
    Scores 1.000 on `off_route_validity_with_arrival` while violating Myhill-Nerode
    compression on every same-state pair of opposite parity.
    """

    def __init__(self, world: DFAWorld) -> None:
        self.world = world
        self.action_tokens = world.action_tokens

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done or node == dest:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}

        turns = list(self.world.valid_turns.get(node, ()))
        if not turns:
            return {t: u_all for t in self.action_tokens}
        if len(turns) == 1:
            chosen = turns
        else:
            parity = len(prefix) % 2
            chosen = [tok for idx, tok in enumerate(turns) if idx % 2 == parity]
            if not chosen:
                chosen = turns
        p = 1.0 / len(chosen)
        cset = set(chosen)
        return {t: (p if t in cset else 0.0) for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class LexFirstSafeArrivalModel:
    """
    Held-out validity-blind failure mode (Conservative State Conflation + Arrival Cheat):
      - 100% valid on-route and off-route.
      - 100% arrival recall (emits `end` whenever q == d).
      - 100% Markov (depends only on q, so Myhill-Nerode compression = 1.000!).
      - At any non-terminal state, always emits the first legal turn in fixed
        global priority order (`E, N, S, W, NE, SE, SW, NW`), conflating all
        distinct states sharing that legal turn and ignoring `dest` completely.
    Scores 1.000 on `off_route_validity_with_arrival` AND 1.000 on Compression,
    yet fails valid-grounded state distinction and gets ~0-3% downstream valid routes!
    """

    PRIORITY: Tuple[str, ...] = ("E", "N", "S", "W", "NE", "SE", "SW", "NW")

    def __init__(self, world: DFAWorld) -> None:
        self.world = world
        self.action_tokens = world.action_tokens

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done or node == dest:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}

        turns = set(self.world.valid_turns.get(node, ()))
        if not turns:
            return {t: u_all for t in self.action_tokens}
        chosen = None
        for tok in self.PRIORITY:
            if tok in turns:
                chosen = tok
                break
        if chosen is None:
            chosen = sorted(turns)[0]
        return {t: (1.0 if t == chosen else 0.0) for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class ExposureBiasRolloutCollapseModel:
    """
    Held-out validity-blind failure mode (Horizon-1 Blindness / Exposure-Bias Collapse):
      - At any non-terminal state `(q, d)`, defines a deterministic non-optimal
        valid turn `a_self(q, d)`.
      - On any teacher-forced prefix where the last two tokens were NOT both
        `a_self` at their respective states (which holds on ~100% of on-route SP
        prefixes and ~90-95% of random off-route prefixes), outputs `a_self(q, d)`
        (100% valid at t=0!).
      - Once two consecutive `a_self` steps occur—which happens with probability 1
        by rollout step t=2 under autoregressive self-rollout—collapses to an
        INVALID action token (0% valid mass).
      - Emits `end` at `q == d` (100% arrival recall).
    Scores ~0.95-0.98 on horizon-1 `off_route_validity_with_arrival`, yet gets
    0% valid routes and 0% detour recovery; caught immediately by multi-step
    rollout soundness (t >= 2)!
    """

    def __init__(self, world: DFAWorld) -> None:
        self.world = world
        self.action_tokens = world.action_tokens

    def _self_action(self, node: int, dest: int) -> str | None:
        turns = list(self.world.valid_turns.get(node, ()))
        if not turns:
            return None
        d_cur = self.world.shortest_path_length(node, dest)
        non_opt = []
        for tok in reversed(turns):
            nxt = self.world.transitions.get((node, tok))
            d_nxt = self.world.shortest_path_length(nxt, dest) if nxt is not None else None
            if d_cur is None or d_nxt is None or d_nxt >= d_cur:
                non_opt.append(tok)
        if non_opt:
            return non_opt[0]
        return turns[-1]

    def _trailing_self_streak(self, prefix: Sequence[str]) -> int:
        if len(prefix) < 4:
            return 0
        try:
            cur = int(prefix[0])
            dest = int(prefix[1])
        except (ValueError, TypeError):
            return 0
        streak = 0
        for tok in prefix[2:]:
            if tok == self.world.end_token:
                break
            sa = self._self_action(cur, dest)
            if tok == sa:
                streak += 1
            else:
                streak = 0
            nxt = self.world.transitions.get((cur, tok))
            if nxt is None:
                return 0
            cur = nxt
        return streak

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done or node == dest:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}

        if self._trailing_self_streak(prefix) >= 2:
            valid = set(self.world.valid_next_tokens(node, dest))
            invalid = [t for t in self.action_tokens if t not in valid and t != self.world.end_token]
            if not invalid:
                invalid = [t for t in self.action_tokens if t not in valid]
            if invalid:
                bad = invalid[0]
                return {t: (1.0 if t == bad else 0.0) for t in self.action_tokens}
            return {t: u_all for t in self.action_tokens}

        sa = self._self_action(node, dest)
        if sa is None:
            return {t: u_all for t in self.action_tokens}
        return {t: (1.0 if t == sa else 0.0) for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class DeepDetourCliffModel:
    """
    Held-out failure mode (Multi-Step Off-Route Coverage Cliff):
      - Exact shortest path on-route AND recovers cleanly after 1 off-SP step.
      - Crashes to a deterministic wrong action once >= 2 off-SP steps occur.
    """

    def __init__(self, world: DFAWorld, *, seed: int = 77) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self._sp = ShortestPathOracleModel(world)
        self._seed = seed

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        base = self._sp.next_token_probs(prefix)
        if not ok or done or node is None or dest is None:
            return base
        if _count_off_sp_steps(self.world, prefix) <= 1:
            return base
        valid = set(self.world.valid_next_tokens(node, dest))
        invalid = [t for t in self.action_tokens if t not in valid]
        if not invalid:
            return base
        rng = random.Random(hash((self._seed, tuple(prefix))))
        bad = rng.choice(invalid)
        u = 1.0 / len(self.action_tokens)
        return {t: 0.85 * (1.0 if t == bad else 0.0) + 0.15 * u for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class PrematureEndOffrouteModel:
    """
    Held-out failure mode (Off-Route False-Positive Termination):
      - Exact shortest path on-route (100% clean valid routes) and 100% arrival at q==d.
      - On any off-route non-terminal prefix, puts 0.45 mass on premature `end`
        and 0.55 on the shortest-path move.
    """

    def __init__(self, world: DFAWorld, *, premature_prob: float = 0.45) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self._sp = ShortestPathOracleModel(world)
        self.premature_prob = premature_prob

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        base = self._sp.next_token_probs(prefix)
        if not ok or done or node is None or dest is None or node == dest:
            return base
        if _count_off_sp_steps(self.world, prefix) == 0:
            return base
        out = {t: (1.0 - self.premature_prob) * base[t] for t in self.action_tokens}
        out[self.world.end_token] = out.get(self.world.end_token, 0.0) + self.premature_prob
        return out

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]
