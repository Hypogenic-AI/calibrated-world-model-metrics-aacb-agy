# Cloned Code Repositories

This directory contains code repositories cloned for the research project **Calibrated World-Model Metrics: Reconciling High Task Accuracy with Myhill-Nerode Compression and Distinction Scores**.

## 1. `world-model-evaluation` (User-Specified Official Baseline)

- **URL**: https://github.com/keyonvafa/world-model-evaluation
- **Location**: `code/world-model-evaluation/`
- **Paper**: Vafa et al. (NeurIPS 2024), *"Evaluating the World Model Implicit in a Generative Model"* (`papers/2406.03689_vafa2024_evaluating_world_model.pdf`)
- **Purpose**: Official implementation of the NYC Manhattan taxi graph environment, data preprocessing/tokenization, GPT-2 training, baseline diagnostics (next-token test, linear current-state probe), Myhill-Nerode sequence compression and sequence distinction metrics, detour robustness evaluation, map reconstruction, Othello-GPT evaluation, and LLM logic puzzles.

### Key Files & Entry Points

| File | Description |
|------|-------------|
| `model.py` | Defines `SimpleTokenizer` (holds `valid_turns`, `node_and_direction_to_neighbor`, `word_to_id`), `TextDataset`, `GPT2Model` (`LightningModule` wrapping HuggingFace `GPT2LMHeadModel`), and `collate_fn`. |
| `utils.py` | Core helper utilities: `load_model`, `load_train_data`, `load_heldout_data`, `create_reverse_maps`, `sample_length_k_prefix_from_state`, `sample_model_suffixes_from_prefix`, `get_conditional_probability_of_suffixes_after_prefix`, `get_all_suffixes_from_state`, `get_true_mn_boundary`, `is_suffix_valid`, `is_valid_sequence`, `weighted_distance`. |
| `compression_test.py` | Baseline Myhill-Nerode **sequence compression** metric. Samples `(start_node, end_node)` states and two length-$k$ prefixes via random backward walks, draws $M=30$ suffixes from `prefix1` with `epsilon_cutoff=0.01`, and scores `1.0` iff `all(all(p > epsilon) for all M samples)` under `prefix2` (binary per prefix pair). |
| `distinction_test.py` | Baseline Myhill-Nerode **sequence distinction** precision and recall. Approximates the true MN boundary via DFS up to `--max-suffix-length 5` and the model's boundary via `--num-suffix-samples 5` (30 in paper) with hard threshold `--epsilon 0.01`. |
| `evaluate_traversal_capabilities.py` | Downstream route evaluation: greedy decoding from `(origin, destination)` pairs on heldout data, reporting valid-route rate and shortest-path optimality (exact shortest, within 1%/5%/10%/50% distance using OSMnx Manhattan graph). |
| `detour_analysis.py` | Downstream detour robustness evaluation: injects `random_valid`, `least_likely` (adversarial), or `second_most_likely` detours with probability `--detour-prob` while ensuring a valid path within 100 steps remains, reporting valid traversal rate. |
| `next_token_test.py` | Existing baseline diagnostic: top-1 next-token legality accuracy on heldout sequences. |
| `probe_test.py` | Existing baseline diagnostic: multinomial logistic regression linear probe trained on last-layer hidden states to predict the current intersection. |
| `train.py` | PyTorch Lightning training script for GPT-2 models on `shortest-paths` (12L/768d/12h, 89.3M params), `noisy-shortest-paths` (48L/1600d/25h, 1.5B params), and `random-walks` (48L/1600d/25h, 1.5B params). |
| `get_all_possible_pairs.py` | Computes `all_pairs.pkl` and `shortest_paths.pkl` over the Manhattan graph using NetworkX Dijkstra. |
| `generate_sequences_for_map.py` | Samples 6,400 trajectories from a trained model for map reconstruction. |
| `mapping/` | Graph reconstruction (`reconstruction.py`, `make_graphs.py`, `make_maps.py`) and pre-generated sample sequences in `mapping/sequences/{shortest,traffic,random}/`. |
| `othello_world/` | Bundled Othello-GPT codebase (Li et al., 2023) plus `test_world_model.py` implementing Vafa et al.'s compression and distinction metrics on Othello. |
| `logic_puzzles.py` | Prompt-based compression/distinction evaluation on seating-arrangement puzzles for API LLMs. |

### Compatibility Notes & Dependencies for Experiment Runner

1. **PyTorch 2.6+ `weights_only` default**: The repo's `utils.py` calls `torch.load(f"{data_dir}/tokenizer.pt")` and `torch.load(checkpoint_path, map_location=device)` without `weights_only=False`. In modern PyTorch (`.venv` has PyTorch 2.15), `torch.load` defaults to `weights_only=True` and will raise an `UnpicklingError` on `SimpleTokenizer` and Lightning checkpoints. Always pass `weights_only=False` (or monkeypatch/wrap `load_model` in our experiment scripts without breaking the original repo).
2. **Data and checkpoint paths**: Original scripts expect `data/{shortest-paths,noisy-shortest-paths,random-walks}/` and `ckpts/{...}/model.ckpt` relative to working directory. In this workspace, downloaded data and checkpoints are stored under `datasets/nyc-taxi/` and `datasets/nyc-taxi-ckpts/` (excluded from git via `datasets/.gitignore`). Experiment scripts can point directly to `datasets/nyc-taxi/` or create local symlinks.
3. **Graph distance optimality (`osmnx`)**: `evaluate_traversal_capabilities.py` queries Overpass via `osmnx` to get physical street lengths (`G[u][v][0]['length']`). Hop-count shortest paths are already precomputed locally in `shortest_paths.pkl` (20.38M pairs) without needing external API calls; if physical-length optimality is also desired, `osmnx` can be installed or cached locally once.
4. **Core dependencies already installed in `.venv`**: `torch`, `transformers`, `pytorch-lightning`, `numpy`, `scipy`, `scikit-learn`, `networkx`, `matplotlib`, `seaborn`, `tqdm`, `gdown`.
5. **Known baseline metric quirks observed in code inspection**:
   - In `compression_test.py` (line 63): `precision = all([all(suffix1_probs_prefix2[i] > epsilon) for i in range(num_suffix_samples)])` is a hard binary AND across all $M$ suffixes and all tokens up to length 100.
   - In `compression_test.py` (lines 58–59): prefixes are sampled via uniform random backward walks of uniform length $k \in [1, 100 - d_{\text{sp}} - 3]$, placing shortest-path models off-distribution before suffix rollout even begins.
   - In `distinction_test.py` (line 84): `get_true_mn_boundary` enumerates all suffixes of length `max_suffix_length` (default 5) via DFS; `get_distinction_precision` defaults to `--num-suffix-samples 5` (whereas paper uses 30).
   - `utils.py` `sample_model_suffixes_from_prefix` passes `epsilon_cutoff=epsilon` to `model.model.generate`—verify compatibility with `transformers` v5 `generate()` kwargs (in `transformers >= 4.40+`, `epsilon_cutoff` is supported via `GenerationConfig` or `epsilon_cutoff` kwarg; verify or implement custom nucleus/epsilon sampling in our own evaluation harness).
