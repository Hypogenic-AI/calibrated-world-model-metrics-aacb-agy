# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `src/world_model_metric.py` | Black-box world-model evaluation metric module | yes |

## Entry points

### `src/world_model_metric.py`

Must define a top-level function:

```python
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
```

- `world`: a DFA navigation world object exposing:
  - `action_tokens: tuple[str, ...]` — ordered action vocabulary including `end_token`.
  - `end_token: str` — termination token (valid if and only if current node equals destination node).
  - `nodes: tuple[int, ...]` — integer node identifiers.
  - `valid_turns: dict[int, tuple[str, ...]]` — non-terminal valid outgoing action tokens per node.
  - `transitions: dict[tuple[int, str], int]` — deterministic transitions `(node, action_token) -> next_node`.
  - `valid_pairs: tuple[tuple[int, int], ...]` — reachable `(origin, dest)` node pairs.
  - `eval_sequences: tuple[tuple[str, ...], ...]` — held-out valid sequences of the form `(str(origin), str(dest), tok_1, ..., end_token)`. May be empty on edge-case worlds.
  - `valid_next_tokens(node: int, dest: int) -> tuple[str, ...]` — all valid next tokens at state `(node, dest)`.
  - `step(node: int, dest: int, token: str) -> tuple[int | None, bool, bool]` — returns `(next_node, is_valid, is_done)`.
  - `trace_prefix(prefix: Sequence[str]) -> tuple[int | None, int | None, bool, bool]` — returns `(cur_node, dest_node, is_valid, is_done)`.
  - `shortest_path_length(u: int, v: int) -> int | None` — shortest hop distance from `u` to `v`, or `None` if unreachable.
  - `sample_backward_prefix(target_node: int, dest_node: int, length: int, rng: random.Random) -> list[str] | None` — returns a valid prefix of `length` transitions ending at `(target_node, dest_node)`, or `None` if unavailable.
- `model`: a black-box generative sequence model object exposing:
  - `action_tokens: tuple[str, ...]` — ordered action vocabulary matching `world.action_tokens`.
  - `next_token_probs(prefix: Sequence[str]) -> dict[str, float]` — probability distribution over `action_tokens` conditioned on `prefix`.
  - `batch_next_token_probs(prefixes: Sequence[Sequence[str]]) -> list[dict[str, float]]` — batched version of `next_token_probs`.
- `epsilon`: positive float threshold parameter (`0 < epsilon < 1`); threshold-free metrics may accept and ignore it.
- `num_samples`: positive int Monte Carlo / rollout sample budget (`>= 1`).
- `max_suffix_len`: positive int continuation horizon budget (`>= 1`).
- `seed`: int random seed controlling all internal randomness.
- Returns: `dict[str, float]` where every value is a finite Python `float`, containing at least the key `"score"` with value in `[0.0, 1.0]` (higher indicates a stronger, more coherent world model).
- Must run on CPU only, with no side effects, no file or network I/O during the measured call, and strict determinism given `(world, model, epsilon, num_samples, max_suffix_len, seed)`.
- Must be importable via `importlib.util` without command-line args.

## Invocation

`src/world_model_metric.py` is imported via `importlib.util`, and `evaluate_world_model(world, model, epsilon=..., num_samples=..., max_suffix_len=..., seed=...)` is called repeatedly across diverse DFA worlds, model families, and hyperparameter settings, reading the returned `"score"` entry on each call.

## What is measured (context only — do not tune)

- **calibration_vs_simple_baseline** (direction: max, gain in mean Spearman rank correlation with downstream behavioral performance over a simple validity-based baseline on held-out coherent models)
- **heldout_failure_detection_auroc** (direction: max, mean ROC-AUC separating coherent world models from held-out world-model failure types)
- **validity_blind_failure_margin** (direction: max, worst-case score gap between strong coherent world models and held-out failure types that simple validity checks miss)
- **hyperparameter_instability** (direction: min, mean score standard deviation across sweeps of `epsilon`, `num_samples`, and `max_suffix_len`)

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
