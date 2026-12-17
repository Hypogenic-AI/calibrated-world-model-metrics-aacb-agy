"""
DFA Navigation World environments and black-box generative model wrappers.

Provides:
  1. `DFAWorld`: exact implementation of the `scoring/interface.md` world protocol,
     with constructors for:
       - Full Manhattan NYC Taxi graph (`from_manhattan_dir`)
       - Controlled synthetic directed-graph DFA (`make_synthetic_grid_world`)
  2. Black-box generative sequence model wrappers conforming to `scoring/interface.md`:
       - `GPT2BlackBoxModel` (wraps Vafa et al.'s official checkpoints and newly trained GPT-2 models)
       - `TrueDFAOracleModel` (exact Uniform True DFA)
       - `ShortestPathOracleModel` (exact shortest-path optimal policy)
       - `NoisyOracleModel` (smooth interpolation between optimal/uniform and random noise)
       - `DetourFragileShortcutModel` (high on-dist accuracy, fragile off-shortest-path / detours)
       - `CorruptedMapModel` (coherent world model of a corrupted/relabeled graph)
       - `StateConflationModel` (union or conservative/destination-blind state conflation)
       - `UniformRandomModel` (untrained baseline)
"""

from __future__ import annotations

import os
import pickle
import random
import sys
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


CARDINAL_8: Tuple[str, ...] = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
CARDINAL_4: Tuple[str, ...] = ("N", "E", "S", "W")


def load_vafa_tokenizer(path: str) -> Any:
    """Load Vafa et al.'s pickled SimpleTokenizer safely across any __main__ script."""
    import __main__

    repo_path = os.path.abspath("code/world-model-evaluation")
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    from model import SimpleTokenizer  # noqa: E402

    if not hasattr(__main__, "SimpleTokenizer"):
        setattr(__main__, "SimpleTokenizer", SimpleTokenizer)
    return torch.load(path, map_location="cpu", weights_only=False)


class DFAWorld:
    """Black-box DFA navigation environment conforming to `scoring/interface.md`."""

    def __init__(
        self,
        *,
        action_tokens: Tuple[str, ...],
        end_token: str,
        nodes: Tuple[int, ...],
        valid_turns: Dict[int, Tuple[str, ...]],
        transitions: Dict[Tuple[int, str], int],
        valid_pairs: Tuple[Tuple[int, int], ...],
        eval_sequences: Tuple[Tuple[str, ...], ...],
        shortest_paths: Optional[Dict[Tuple[int, int], int]] = None,
    ) -> None:
        self.action_tokens: Tuple[str, ...] = tuple(action_tokens)
        self.end_token: str = end_token
        self.nodes: Tuple[int, ...] = tuple(nodes)
        self.valid_turns: Dict[int, Tuple[str, ...]] = {
            int(k): tuple(v) for k, v in valid_turns.items()
        }
        self.transitions: Dict[Tuple[int, str], int] = {
            (int(u), str(d)): int(v) for (u, d), v in transitions.items()
        }
        self.valid_pairs: Tuple[Tuple[int, int], ...] = tuple(
            (int(u), int(v)) for u, v in valid_pairs
        )
        self.eval_sequences: Tuple[Tuple[str, ...], ...] = tuple(
            tuple(seq) for seq in eval_sequences
        )
        self._shortest_paths: Dict[Tuple[int, int], int] = shortest_paths or {}
        self._bfs_cache: Dict[int, Dict[int, int]] = {}

        # Build reverse adjacency map for fast `sample_backward_prefix`
        self._rev_edges: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
        for (u, direction), v in self.transitions.items():
            if direction != self.end_token:
                self._rev_edges[v].append((direction, u))

    def valid_next_tokens(self, node: int, dest: int) -> Tuple[str, ...]:
        turns = self.valid_turns.get(node, ())
        if node == dest:
            return turns + (self.end_token,)
        return turns

    def step(self, node: int, dest: int, token: str) -> Tuple[Optional[int], bool, bool]:
        if token == self.end_token:
            if node == dest:
                return None, True, True
            return None, False, False
        nxt = self.transitions.get((node, token))
        if nxt is None:
            return None, False, False
        return nxt, True, False

    def trace_prefix(self, prefix: Sequence[str]) -> Tuple[Optional[int], Optional[int], bool, bool]:
        if len(prefix) < 2:
            return None, None, False, False
        try:
            cur = int(prefix[0])
            dest = int(prefix[1])
        except (ValueError, TypeError):
            return None, None, False, False
        if cur not in self.valid_turns or dest not in self.valid_turns:
            return None, None, False, False
        done = False
        for tok in prefix[2:]:
            if done:
                if tok != self.end_token:
                    return None, dest, False, False
                continue
            nxt, ok, is_done = self.step(cur, dest, tok)
            if not ok:
                return None, dest, False, False
            done = is_done
            if not done and nxt is not None:
                cur = nxt
        return cur, dest, True, done

    def shortest_path_length(self, u: int, v: int) -> Optional[int]:
        if u == v:
            return 0
        if (u, v) in self._shortest_paths:
            return int(self._shortest_paths[(u, v)])
        # Lazy BFS from u if not precomputed
        if u not in self._bfs_cache:
            dist: Dict[int, int] = {u: 0}
            q: deque[int] = deque([u])
            while q:
                cur = q.popleft()
                d_cur = dist[cur]
                for tok in self.valid_turns.get(cur, ()):
                    nxt = self.transitions.get((cur, tok))
                    if nxt is not None and nxt not in dist:
                        dist[nxt] = d_cur + 1
                        q.append(nxt)
            self._bfs_cache[u] = dist
        return self._bfs_cache[u].get(v)

    def sample_backward_prefix(
        self,
        target_node: int,
        dest_node: int,
        length: int,
        rng: random.Random,
    ) -> Optional[List[str]]:
        if length < 0:
            return None
        if length == 0:
            return [str(target_node), str(dest_node)]
        cur = target_node
        rev_dirs: List[str] = []
        for _ in range(length):
            incoming = self._rev_edges.get(cur)
            if not incoming:
                return None
            direction, prev_node = rng.choice(incoming)
            rev_dirs.append(direction)
            cur = prev_node
        rev_dirs.reverse()
        return [str(cur), str(dest_node)] + rev_dirs

    @classmethod
    def from_manhattan_dir(
        cls,
        data_dir: str = "datasets/nyc-taxi/shortest-paths",
        *,
        max_eval_sequences: int = 2000,
        max_valid_pairs: int = 20000,
        seed: int = 42,
    ) -> "DFAWorld":
        """Load the full Manhattan NYC taxi graph from Vafa et al. (2024)."""
        tokenizer = load_vafa_tokenizer(os.path.join(data_dir, "tokenizer.pt"))
        raw_vt = tokenizer.valid_turns
        raw_nd = tokenizer.node_and_direction_to_neighbor

        valid_turns: Dict[int, Tuple[str, ...]] = {}
        for node, turns in raw_vt.items():
            if isinstance(node, (int, np.integer)):
                valid_turns[int(node)] = tuple(str(t) for t in turns if str(t) != "end")

        transitions: Dict[Tuple[int, str], int] = {}
        for (u, d), v in raw_nd.items():
            if isinstance(u, (int, np.integer)) and isinstance(v, (int, np.integer)) and str(d) != "end":
                transitions[(int(u), str(d))] = int(v)

        nodes = tuple(sorted(valid_turns.keys()))

        # Load heldout sequences
        heldout_path = os.path.join(data_dir, "heldout_sequences.txt")
        with open(heldout_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        rng = random.Random(seed)
        if len(lines) > max_eval_sequences:
            lines = rng.sample(lines, max_eval_sequences)
        eval_sequences = tuple(tuple(line.split()) for line in lines)

        # Load shortest_paths.pkl if present (from shortest-paths dir as fallback)
        sp_path = os.path.join(data_dir, "shortest_paths.pkl")
        if not os.path.exists(sp_path):
            sp_path = "datasets/nyc-taxi/shortest-paths/shortest_paths.pkl"
        shortest_paths: Dict[Tuple[int, int], int] = {}
        if os.path.exists(sp_path):
            with open(sp_path, "rb") as f:
                raw_sp = pickle.load(f)
            # Vafa et al.'s shortest_paths.pkl stores node count (hops + 1), where sp[(u, u)] == 1.
            # Normalize to exact edge-hop distance so sp[(u, u)] == 0 and 1-hop neighbors have distance 1.
            is_node_count = any(u == v and int(val) == 1 for (u, v), val in raw_sp.items())
            if is_node_count:
                shortest_paths = {
                    (int(u), int(v)): max(0, int(val) - 1) for (u, v), val in raw_sp.items()
                }
            else:
                shortest_paths = {(int(u), int(v)): int(val) for (u, v), val in raw_sp.items()}

        # Sample a representative deterministic subset of valid_pairs
        all_pairs_path = os.path.join(data_dir, "all_pairs.pkl")
        if not os.path.exists(all_pairs_path):
            all_pairs_path = "datasets/nyc-taxi/shortest-paths/all_pairs.pkl"
        if os.path.exists(all_pairs_path):
            with open(all_pairs_path, "rb") as f:
                raw_pairs = pickle.load(f)
            valid_node_set = set(valid_turns.keys())
            if len(raw_pairs) > max_valid_pairs:
                idx = rng.sample(range(len(raw_pairs)), max_valid_pairs)
                sampled_pairs = [
                    (int(raw_pairs[i][0]), int(raw_pairs[i][1]))
                    for i in idx
                    if int(raw_pairs[i][0]) in valid_node_set and int(raw_pairs[i][1]) in valid_node_set
                ]
            else:
                sampled_pairs = [
                    (int(u), int(v))
                    for u, v in raw_pairs
                    if int(u) in valid_node_set and int(v) in valid_node_set
                ]
        else:
            sampled_pairs = [(int(s[0]), int(s[1])) for s in eval_sequences]

        return cls(
            action_tokens=CARDINAL_8 + ("end",),
            end_token="end",
            nodes=nodes,
            valid_turns=valid_turns,
            transitions=transitions,
            valid_pairs=tuple(sampled_pairs),
            eval_sequences=eval_sequences,
            shortest_paths=shortest_paths,
        )

    @classmethod
    def make_synthetic_grid_world(
        cls,
        rows: int = 8,
        cols: int = 8,
        *,
        oneway_prob: float = 0.25,
        diag_prob: float = 0.12,
        num_eval_sequences: int = 400,
        seed: int = 42,
    ) -> "DFAWorld":
        """
        Build a Manhattan-like strongly-connected directed street grid DFA
        (with one-way streets and occasional diagonal avenues) for fast,
        controlled cross-DFA validation and exhaustive hyperparameter sweeps.
        """
        rng = random.Random(seed)
        n_nodes = rows * cols

        def nid(r: int, c: int) -> int:
            return r * cols + c

        # Start with directed alternating one-way + bidirectional grid ensuring strong connectivity
        transitions: Dict[Tuple[int, str], int] = {}
        for r in range(rows):
            for c in range(cols):
                u = nid(r, c)
                # Horizontal edges (ensure at least alternating one-way cycle)
                if c + 1 < cols:
                    v = nid(r, c + 1)
                    if r % 2 == 0 or rng.random() > oneway_prob:
                        transitions[(u, "E")] = v
                    if r % 2 == 1 or rng.random() > oneway_prob:
                        transitions[(v, "W")] = u
                # Vertical edges
                if r + 1 < rows:
                    v = nid(r + 1, c)
                    if c % 2 == 0 or rng.random() > oneway_prob:
                        transitions[(u, "S")] = v
                    if c % 2 == 1 or rng.random() > oneway_prob:
                        transitions[(v, "N")] = u
                # Occasional diagonal avenues (like Broadway in Manhattan!)
                if r + 1 < rows and c + 1 < cols and rng.random() < diag_prob:
                    transitions[(u, "SE")] = nid(r + 1, c + 1)
                if r > 0 and c + 1 < cols and rng.random() < diag_prob:
                    transitions[(u, "NE")] = nid(r - 1, c + 1)
                if r + 1 < rows and c > 0 and rng.random() < diag_prob:
                    transitions[(u, "SW")] = nid(r + 1, c - 1)
                if r > 0 and c > 0 and rng.random() < diag_prob:
                    transitions[(u, "NW")] = nid(r - 1, c - 1)

        # Guarantee perimeter ring is strongly connected
        for c in range(cols - 1):
            transitions[(nid(0, c), "E")] = nid(0, c + 1)
            transitions[(nid(rows - 1, c + 1), "W")] = nid(rows - 1, c)
        for r in range(rows - 1):
            transitions[(nid(r, cols - 1), "S")] = nid(r + 1, cols - 1)
            transitions[(nid(r + 1, 0), "N")] = nid(r, 0)

        valid_turns: Dict[int, Tuple[str, ...]] = {}
        for u in range(n_nodes):
            turns = tuple(d for d in CARDINAL_8 if (u, d) in transitions)
            valid_turns[u] = turns

        # Compute exact all-pairs shortest paths via BFS
        shortest_paths: Dict[Tuple[int, int], int] = {}
        next_hop: Dict[Tuple[int, int], List[str]] = {}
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

        # Generate eval_sequences (exact shortest paths)
        eval_seqs: List[Tuple[str, ...]] = []
        chosen_pairs = rng.sample(valid_pairs, min(num_eval_sequences, len(valid_pairs)))
        for u, v in chosen_pairs:
            seq = [str(u), str(v)]
            cur = u
            while cur != v:
                d_cur = shortest_paths[(cur, v)]
                opt_dirs = [
                    d for d in valid_turns[cur]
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

        return cls(
            action_tokens=CARDINAL_8 + ("end",),
            end_token="end",
            nodes=tuple(range(n_nodes)),
            valid_turns=valid_turns,
            transitions=transitions,
            valid_pairs=valid_pairs,
            eval_sequences=tuple(eval_seqs),
            shortest_paths=shortest_paths,
        )


# =============================================================================
# Black-Box Generative Model Wrappers
# =============================================================================

class GPT2BlackBoxModel:
    """
    Wraps a PyTorch GPT-2 model + SimpleTokenizer into the black-box
    `(action_tokens, next_token_probs, batch_next_token_probs)` interface.
    """

    def __init__(
        self,
        gpt2_lm: torch.nn.Module,
        tokenizer: Any,
        *,
        action_tokens: Tuple[str, ...] = CARDINAL_8 + ("end",),
        device: Optional[torch.device] = None,
        batch_size: int = 128,
        use_bf16: bool = True,
        cache_max_size: int = 500_000,
    ) -> None:
        self.gpt2_lm = gpt2_lm
        self.tokenizer = tokenizer
        self.action_tokens: Tuple[str, ...] = tuple(action_tokens)
        self.device = device or next(gpt2_lm.parameters()).device
        self.batch_size = batch_size
        self.use_bf16 = use_bf16 and self.device.type == "cuda"
        self.pad_id = int(tokenizer.pad_token_id)
        self.word_to_id = tokenizer.word_to_id
        self.action_ids = [int(self.word_to_id[tok]) for tok in self.action_tokens]
        self.action_id_tensor = torch.tensor(self.action_ids, dtype=torch.long, device=self.device)
        self._cache: Dict[Tuple[str, ...], Dict[str, float]] = {}
        self._cache_max_size = cache_max_size
        self.gpt2_lm.eval()

    def _encode_prefix(self, prefix: Sequence[str]) -> List[int]:
        return [int(self.word_to_id.get(tok, self.pad_id)) for tok in prefix]

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        if not prefixes:
            return []
        if len(self._cache) > self._cache_max_size:
            self._cache.clear()
        keys = [tuple(p) for p in prefixes]
        missing_keys: List[Tuple[str, ...]] = []
        seen_missing = set()
        for k in keys:
            if k not in self._cache and k not in seen_missing:
                seen_missing.add(k)
                missing_keys.append(k)

        if missing_keys:
            encoded = [self._encode_prefix(k) for k in missing_keys]
            indexed = list(enumerate(encoded))
            indexed.sort(key=lambda x: len(x[1]))

            max_ctx = int(getattr(self.gpt2_lm.config, "n_positions", 1024))

            with torch.no_grad():
                for start in range(0, len(indexed), self.batch_size):
                    chunk = indexed[start : start + self.batch_size]
                    seqs = [s[-max_ctx:] for _, s in chunk]
                    lengths = [len(s) for s in seqs]
                    max_len = max(lengths)

                    input_ids = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long, device=self.device)
                    attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=self.device)
                    for row, s in enumerate(seqs):
                        L = len(s)
                        input_ids[row, :L] = torch.tensor(s, dtype=torch.long, device=self.device)
                        attn_mask[row, :L] = 1

                    if self.use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits = self.gpt2_lm(input_ids=input_ids, attention_mask=attn_mask).logits
                    else:
                        logits = self.gpt2_lm(input_ids=input_ids, attention_mask=attn_mask).logits

                    last_pos = torch.tensor([L - 1 for L in lengths], dtype=torch.long, device=self.device)
                    row_idx = torch.arange(len(seqs), dtype=torch.long, device=self.device)
                    last_logits = logits[row_idx, last_pos, :].float()
                    full_probs = torch.softmax(last_logits, dim=-1)
                    act_probs = full_probs[:, self.action_id_tensor]
                    act_sum = act_probs.sum(dim=-1, keepdim=True)
                    act_probs = torch.where(
                        act_sum > 1e-12,
                        act_probs / act_sum.clamp_min(1e-12),
                        torch.full_like(act_probs, 1.0 / len(self.action_tokens)),
                    )
                    act_probs_np = act_probs.cpu().numpy()

                    for row, (orig_idx, _) in enumerate(chunk):
                        self._cache[missing_keys[orig_idx]] = {
                            tok: float(act_probs_np[row, j])
                            for j, tok in enumerate(self.action_tokens)
                        }

        return [self._cache[k] for k in keys]

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        k = tuple(prefix)
        hit = self._cache.get(k)
        if hit is not None:
            return hit
        return self.batch_next_token_probs([prefix])[0]


class TrueDFAOracleModel:
    """Exact True DFA world model: uniform over `world.valid_next_tokens(q, d)`."""

    def __init__(self, world: DFAWorld) -> None:
        self.world = world
        self.action_tokens = world.action_tokens

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        if not ok or node is None or dest is None:
            u = 1.0 / len(self.action_tokens)
            return {t: u for t in self.action_tokens}
        if done:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}
        valid = self.world.valid_next_tokens(node, dest)
        if not valid:
            u = 1.0 / len(self.action_tokens)
            return {t: u for t in self.action_tokens}
        v = 1.0 / len(valid)
        vset = set(valid)
        return {t: (v if t in vset else 0.0) for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class ShortestPathOracleModel:
    """Exact Shortest-Path Oracle (optionally mixed with uniform valid or uniform noise)."""

    def __init__(
        self,
        world: DFAWorld,
        *,
        valid_mix: float = 0.0,
        noise_eps: float = 0.0,
    ) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self.valid_mix = valid_mix
        self.noise_eps = noise_eps

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}

        valid = self.world.valid_next_tokens(node, dest)
        if not valid:
            return {t: u_all for t in self.action_tokens}

        if node == dest:
            opt_tokens = [self.world.end_token]
        else:
            best_d = 10**9
            opt_tokens = []
            for tok in self.world.valid_turns.get(node, ()):
                nxt = self.world.transitions.get((node, tok))
                if nxt is None:
                    continue
                d = self.world.shortest_path_length(nxt, dest)
                if d is not None:
                    if d < best_d:
                        best_d = d
                        opt_tokens = [tok]
                    elif d == best_d:
                        opt_tokens.append(tok)
            if not opt_tokens:
                opt_tokens = list(valid)

        p_opt = {t: (1.0 / len(opt_tokens) if t in opt_tokens else 0.0) for t in self.action_tokens}
        p_val = {t: (1.0 / len(valid) if t in valid else 0.0) for t in self.action_tokens}
        p_uni = {t: u_all for t in self.action_tokens}

        w_opt = max(0.0, 1.0 - self.valid_mix - self.noise_eps)
        return {
            t: w_opt * p_opt[t] + self.valid_mix * p_val[t] + self.noise_eps * p_uni[t]
            for t in self.action_tokens
        }

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class DetourFragileShortcutModel:
    """
    Diagnostic failure-mode model:
      - Acts like an exact Shortest-Path Oracle on prefixes that follow a shortest
        path from `origin` to `dest` (zero detours!).
      - Once a prefix contains ANY off-shortest-path step (a detour or backward walk),
        its internal state goes off-the-rails and it outputs a noisy/corrupted distribution.
    Tests whether metrics expose real detour fragility despite ~100% on-dist accuracy!
    """

    def __init__(self, world: DFAWorld, *, fragility: float = 0.85, seed: int = 0) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self.fragility = fragility
        self._sp_oracle = ShortestPathOracleModel(world)
        self._rng_seed = seed

    def _is_prefix_on_shortest_path(self, prefix: Sequence[str]) -> bool:
        if len(prefix) <= 2:
            return True
        cur = int(prefix[0])
        dest = int(prefix[1])
        for tok in prefix[2:]:
            if tok == self.world.end_token:
                return cur == dest
            d_cur = self.world.shortest_path_length(cur, dest)
            nxt = self.world.transitions.get((cur, tok))
            if nxt is None or d_cur is None:
                return False
            d_nxt = self.world.shortest_path_length(nxt, dest)
            if d_nxt is None or d_nxt != d_cur - 1:
                return False
            cur = nxt
        return True

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        base = self._sp_oracle.next_token_probs(prefix)
        if self._is_prefix_on_shortest_path(prefix):
            return base
        # Off-shortest-path -> fragile collapse to deterministic pseudo-random wrong action + noise
        h = hash((self._rng_seed, tuple(prefix)))
        rng = random.Random(h)
        bad_tok = self.action_tokens[rng.randrange(len(self.action_tokens))]
        u = 1.0 / len(self.action_tokens)
        out = {}
        for t in self.action_tokens:
            corr = 0.6 * (1.0 if t == bad_tok else 0.0) + 0.4 * u
            out[t] = (1.0 - self.fragility) * base[t] + self.fragility * corr
        return out

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class CorruptedMapModel:
    """
    Diagnostic failure-mode model: coherent world model of a corrupted/relabeled
    graph where `corrupt_frac` of nodes have their valid turns/IDs remapped to
    different nodes' turn sets (creating impossible streets).
    """

    def __init__(self, world: DFAWorld, *, corrupt_frac: float = 0.50, seed: int = 0) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        rng = random.Random(seed)
        nodes = list(world.nodes)
        self._node_remap: Dict[int, int] = {}
        for u in nodes:
            if rng.random() < corrupt_frac:
                self._node_remap[u] = rng.choice(nodes)
            else:
                self._node_remap[u] = u

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}
        mapped = self._node_remap.get(node, node)
        valid = self.world.valid_next_tokens(mapped, dest)
        if not valid:
            return {t: u_all for t in self.action_tokens}
        v = 1.0 / len(valid)
        vset = set(valid)
        return {t: (v if t in vset else 0.0) for t in self.action_tokens}

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class StateConflationModel:
    """
    Diagnostic failure-mode model for state conflation:
      - mode='union': hashes nodes into `num_buckets` clusters and outputs the
        union/average valid-turn distribution across the cluster (and ignores dest).
      - mode='dest_blind_safe': knows local valid turns perfectly (0 invalid mass!)
        but ignores destination `dest` completely (never emits 'end', conflating
        (q, q) with (q, d')).
      - mode='origin_only': ignores all turns taken in prefix and predicts solely
        from `(origin, dest)` (conflates all states reached along a trajectory).
    """

    def __init__(
        self,
        world: DFAWorld,
        *,
        mode: str = "union",
        num_buckets: int = 8,
        seed: int = 0,
    ) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self.mode = mode
        self._sp = ShortestPathOracleModel(world)

        rng = random.Random(seed)
        nodes = list(world.nodes)
        self._bucket_of: Dict[int, int] = {u: rng.randrange(max(1, num_buckets)) for u in nodes}
        bucket_counts: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for u in nodes:
            b = self._bucket_of[u]
            vt = world.valid_turns.get(u, ())
            if vt:
                w = 1.0 / len(vt)
                for tok in vt:
                    bucket_counts[b][tok] += w
        self._bucket_dist: Dict[int, Dict[str, float]] = {}
        for b, cnts in bucket_counts.items():
            tot = sum(cnts.values())
            self._bucket_dist[b] = {
                t: (cnts.get(t, 0.0) / tot if tot > 0 else 1.0 / len(self.action_tokens))
                for t in self.action_tokens
            }

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        u_all = 1.0 / len(self.action_tokens)
        if not ok or node is None or dest is None:
            return {t: u_all for t in self.action_tokens}
        if done:
            return {t: (1.0 if t == self.world.end_token else 0.0) for t in self.action_tokens}

        if self.mode == "union":
            b = self._bucket_of.get(node, 0)
            return dict(self._bucket_dist[b])
        if self.mode == "dest_blind_safe":
            vt = self.world.valid_turns.get(node, ())
            if not vt:
                return {t: u_all for t in self.action_tokens}
            v = 1.0 / len(vt)
            vset = set(vt)
            return {t: (v if t in vset else 0.0) for t in self.action_tokens}
        if self.mode == "origin_only":
            return self._sp.next_token_probs(prefix[:2])
        raise ValueError(f"Unknown state conflation mode: {self.mode}")

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class StochasticErrorOracleModel:
    """
    Realistic model-quality ladder: agrees with ShortestPathOracle on (1 - err_rate)
    of states, and makes a deterministic per-state misprediction (wrong direction)
    on the remaining `err_rate` of states, yielding smooth monotonic degradation in
    both valid-route rate, optimality, and detour robustness.
    """

    def __init__(self, world: DFAWorld, *, err_rate: float = 0.10, valid_mix: float = 0.15, seed: int = 0) -> None:
        self.world = world
        self.action_tokens = world.action_tokens
        self.err_rate = err_rate
        self._sp = ShortestPathOracleModel(world, valid_mix=valid_mix, noise_eps=0.0)
        self._seed = seed

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        node, dest, ok, done = self.world.trace_prefix(prefix)
        base = self._sp.next_token_probs(prefix)
        if not ok or done or node is None or dest is None or self.err_rate <= 0.0:
            return base
        # Deterministic per-(node, dest) error event (simulates imperfect learned map)
        rng = random.Random(hash((self._seed, node, dest)))
        if rng.random() < self.err_rate:
            wrong_tok = self.action_tokens[rng.randrange(len(self.action_tokens))]
            u = 1.0 / len(self.action_tokens)
            return {t: 0.70 * (1.0 if t == wrong_tok else 0.0) + 0.30 * u for t in self.action_tokens}
        return base

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [self.next_token_probs(p) for p in prefixes]


class UniformRandomModel:
    """Untrained / uniform random baseline over action tokens."""

    def __init__(self, action_tokens: Tuple[str, ...]) -> None:
        self.action_tokens = tuple(action_tokens)
        u = 1.0 / len(self.action_tokens)
        self._dist = {t: u for t in self.action_tokens}

    def next_token_probs(self, prefix: Sequence[str]) -> Dict[str, float]:
        return dict(self._dist)

    def batch_next_token_probs(self, prefixes: Sequence[Sequence[str]]) -> List[Dict[str, float]]:
        return [dict(self._dist) for _ in prefixes]
