# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `src/world_model_metric.py` | Module exposing the proposed calibrated world-model metric | yes |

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

- `world`: A black-box DFA navigation environment object exposing:
  - `action_tokens: tuple[str, ...]` — ordered action tokens including `end_token` (e.g., cardinal directions and `'end'`).
  - `end_token: str` — terminal token string (`'end'`).
  - `nodes: tuple[int, ...]` — valid state/intersection IDs.
  - `valid_turns: dict[int, tuple[str, ...]]` — maps each node ID to its valid outgoing non-terminal action tokens.
  - `transitions: dict[tuple[int, str], int]` — deterministic transitions `(node, action_token) -> next_node` for non-terminal turns.
  - `valid_pairs: tuple[tuple[int, int], ...]` — valid `(origin, destination)` state pairs in the world.
  - `eval_sequences: tuple[tuple[str, ...], ...]` — sample valid trajectories of the form `(str(origin), str(dest), dir_1, ..., 'end')` illustrating on-distribution paths.
  - `valid_next_tokens(node: int, dest: int) -> tuple[str, ...]` — all DFA-valid next tokens from `(node, dest)` (includes `end_token` iff `node == dest`).
  - `step(node: int, dest: int, token: str) -> tuple[int | None, bool, bool]` — deterministic transition returning `(next_node, is_valid, is_done)`.
  - `trace_prefix(prefix: Sequence[str]) -> tuple[int | None, int | None, bool, bool]` — traces `[str(origin), str(dest), dir_1, ...]` and returns `(current_node, dest_node, is_valid, is_done)`.
  - `shortest_path_length(u: int, v: int) -> int | None` — exact hop-count shortest-path distance from `u` to `v` (or `None` if unreachable).
  - `sample_backward_prefix(target_node: int, dest_node: int, length: int, rng: random.Random) -> list[str] | None` — samples a valid prefix of `length` moves ending at `target_node` for destination `dest_node` (or `None` if no backward step exists).
- `model`: A black-box generative sequence model object exposing:
  - `action_tokens: tuple[str, ...]` — ordered action tokens matching `world.action_tokens`.
  - `next_token_probs(prefix: Sequence[str]) -> dict[str, float]` — returns a normalized next-token probability distribution over `action_tokens` conditioned on `prefix`.
  - `batch_next_token_probs(prefixes: Sequence[Sequence[str]]) -> list[dict[str, float]]` — batched equivalent of `next_token_probs`.
- `epsilon`: positive `float` acceptance-threshold hyperparameter (threshold-free metrics may accept and ignore it).
- `num_samples`: positive `int` Monte Carlo sample budget per evaluated state/prefix pair.
- `max_suffix_len`: positive `int` maximum suffix / rollout horizon.
- `seed`: `int` random seed controlling any stochastic sampling inside the metric.
- Returns: `dict[str, float]` containing the required key `"score"` with a finite float in `[0.0, 1.0]`, where higher indicates a better world model and `1.0` denotes a perfect world model (the true DFA). Optional diagnostic keys (e.g., `"on_dist_score"`, `"off_dist_score"`, `"compression"`, `"distinction"`, `"invalid_mass"`) may also be included.
- No side effects. No file, network, or external checkpoint I/O during the measured call. Must run on CPU using only `world` and `model` queries. Deterministic given `(world, model, epsilon, num_samples, max_suffix_len, seed)`.
- Must be importable via `importlib.util` without command-line args.

## Invocation

The scorer will import `src/world_model_metric.py` via `importlib.util` and call
`evaluate_world_model(world, model, epsilon=..., num_samples=..., max_suffix_len=..., seed=...)`
across a suite of generative sequence models and evaluation hyperparameter settings.

## What is measured (context only — do not tune)

- **oracle_true_dfa_score** (direction: max, metric score assigned to the exact true DFA world model).
- **downstream_calibration_spearman** (direction: max, mean Spearman rank correlation between metric scores and downstream valid-route rate, shortest-path optimality, random detour robustness, and adversarial detour robustness across models).
- **incoherence_discrimination_gap** (direction: max, worst-case separation between coherent world models and distinct incoherent failure modes including detour-fragile shortcuts, corrupted/relabeled maps, state conflation, and untrained models).
- **hyperparam_instability** (direction: min, mean standard deviation of metric scores across sweeps of `epsilon`, `num_samples`, and `max_suffix_len`).

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
