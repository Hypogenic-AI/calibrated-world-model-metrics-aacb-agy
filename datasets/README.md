# Downloaded Datasets & Official Checkpoints

This directory contains datasets and pretrained model checkpoints for **Calibrated World-Model Metrics**. Data and checkpoint files are excluded from git via `datasets/.gitignore`; follow the download instructions below to reproduce them.

## Dataset 1: NYC Taxi Manhattan Navigation Graph & Traversal Sequences (Vafa et al., 2024)

### Overview
- **Source**: Official Google Drive release from [`keyonvafa/world-model-evaluation`](https://github.com/keyonvafa/world-model-evaluation)
  - Data folder: `https://drive.google.com/drive/folders/1crGsllw1Ha_6dYkswSQW9kddxmel0D4a?usp=share_link`
  - Checkpoints folder: `https://drive.google.com/drive/folders/14Vn1jwi5tZ3K6193-brCZnRBp6SUAcWu?usp=share_link`
- **Underlying World Model (DFA)**: Manhattan road network graph represented by `valid_turns.pkl` (4,562 intersection nodes, 9,705 directed street edges labeled with 8 cardinal directions `{N, NE, E, SE, S, SW, W, NW}` plus terminal `'end'`), `all_nodes.pkl` (4,479 active nodes), `all_pairs.pkl` (19,749,310 valid origin–destination pairs reachable in $<100$ steps), and `shortest_paths.pkl` (20,375,441 hop-count shortest path lengths).
- **Format**: Space-separated text sequences `<origin_node> <destination_node> <dir_1> <dir_2> ... end`, pickled graph adjacency dicts (`.pkl`), and PyTorch `SimpleTokenizer` (`tokenizer.pt`).
- **Splits & Locally Available Files**:
  - `datasets/nyc-taxi/shortest-paths/`: Complete dataset including `train_sequences.txt` (2,932,675 sequences, 383 MB), `heldout_sequences.txt` (29,646 sequences, 3.86 MB), `all_pairs.pkl` (248 MB), `shortest_paths.pkl` (296 MB), `tokenizer.pt` (440 KB), and all graph dicts.
  - `datasets/nyc-taxi/noisy-shortest-paths/`: Graph dicts, `tokenizer.pt` (440 KB), and `heldout_sequences.txt` (307,917 sequences, 52.5 MB). *(Note: full `train_sequences.txt` is 4.9 GB on Google Drive, file ID `1ag9nwn3jeLtj9tmHm6uF60JbV1UBlSZj`, and can also be generated directly from the Manhattan graph via Gamma-perturbed edge weights as specified in Appendix F of Vafa et al. 2024.)*
  - `datasets/nyc-taxi/random-walks/`: Graph dicts, `tokenizer.pt` (440 KB), and `heldout_sequences.txt` (908,110 sequences, 146.7 MB). *(Note: full `train_sequences.txt` is 14 GB on Google Drive, file ID `1uybMXRRynvzm-B1hoveEWHGEs2rrMRIV`, and arbitrary-scale random-walk training sequences can be sampled on the fly from `valid_turns.pkl` and `node_and_direction_to_neighbor.pkl`.)*
- **Official Pretrained Model Checkpoints** (`datasets/nyc-taxi-ckpts/`):
  - `shortest-paths/model.ckpt` (1.07 GB, **downloaded locally & verified**): GPT-2 Small (12L, 768d, 12h, 89.3M params)
  - `random-walks/model.ckpt` (17.82 GB, **downloaded locally**): GPT-2 XL (48L, 1600d, 25h, 1.5B params)
  - `noisy-shortest-paths/model.ckpt` (17 GB, *not downloaded*: hit Google Drive public-link download quota during resource gathering; file ID `1A18bwcfi6o2bnPFqbbNHVJ_FX1N2hlCO` is included in `download.sh` for retry, and noisy-shortest-paths models can also be trained directly from the Manhattan graph)
- **Bundled Map-Reconstruction Sequences**: Also available directly in `code/world-model-evaluation/mapping/sequences/{shortest,traffic,random}/` (`samples.txt`, `invalid_samples.txt`, `valid_turns.pkl`, `node_and_direction_to_neighbor.pkl`).

### Download Instructions

Run the provided reproducible script using `.venv`:
```bash
bash datasets/nyc-taxi/download.sh
```
Or download individual folders via `gdown`:
```bash
.venv/bin/python -c 'import gdown; gdown.download_folder("https://drive.google.com/drive/folders/1crGsllw1Ha_6dYkswSQW9kddxmel0D4a?usp=share_link", output="datasets/nyc-taxi")'
.venv/bin/python -c 'import gdown; gdown.download_folder("https://drive.google.com/drive/folders/14Vn1jwi5tZ3K6193-brCZnRBp6SUAcWu?usp=share_link", output="datasets/nyc-taxi-ckpts")'
```

### Loading the Dataset & Checkpoints

```python
import sys, pickle, torch
sys.path.insert(0, "code/world-model-evaluation")
from model import SimpleTokenizer, GPT2Model

# Load tokenizer and graph (note weights_only=False for PyTorch >= 2.6)
tokenizer = torch.load("datasets/nyc-taxi/shortest-paths/tokenizer.pt", weights_only=False)
valid_turns = tokenizer.valid_turns
node_and_direction_to_neighbor = tokenizer.node_and_direction_to_neighbor

with open("datasets/nyc-taxi/shortest-paths/heldout_sequences.txt") as f:
    heldout = [line.strip() for line in f if line.strip()]

# Load pretrained GPT-2 Small (shortest-paths)
ckpt = torch.load("datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt", map_location="cpu", weights_only=False)
model = GPT2Model(tokenizer, vocab_size=len(tokenizer.word_to_id), n_embd=768, n_layer=12, n_head=12)
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

### Sample Data

Saved in [`datasets/nyc-taxi/samples/samples.json`](nyc-taxi/samples/samples.json):
```json
{
  "num_nodes": 4479,
  "num_edges": 9705,
  "num_valid_pairs": 19749310,
  "shortest_paths_train_count": 2932675,
  "shortest_paths_heldout_count": 29646,
  "sample_shortest_path_sequences": [
    "42430324 42434894 SE SE NE NE NE NE NE NE NE NE SE SE ... end",
    "42436516 42449938 SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SW SE end"
  ]
}
```

### Important Data & Experimental Notes
- **PyTorch 2.6+ compatibility**: Always pass `weights_only=False` to `torch.load(...)` for `tokenizer.pt` and `model.ckpt`.
- **Graph consistency across splits**: Verify whether using split-specific `tokenizer.pt` and `valid_turns.pkl` when evaluating `noisy-shortest-paths` vs. `shortest-paths` checkpoints (the token ID mappings in `tokenizer.pt` are split-specific because `SimpleTokenizer` builds `word_to_id` from nodes present in each split).
- **Constructing diverse model/checkpoint suites for rank-correlation calibration**: Using the Manhattan graph (`valid_turns.pkl`, `node_and_direction_to_neighbor.pkl`, `shortest_paths.pkl`) and `shortest-paths/train_sequences.txt`, the experiment runner can cleanly construct:
  1. Official pretrained Vafa et al. checkpoints (`shortest-paths`, `noisy-shortest-paths`, `random-walks`) + untrained controls;
  2. Training trajectories (multiple intermediate checkpoints across epochs/steps) of compact GPT-2 models trained on shortest paths, noisy shortest paths, random walks, and mixtures;
  3. **Random-relabeling / incoherent controls** (e.g., training on randomly relabeled node IDs or direction-corrupted/edge-swapped sequences, or shuffling/corrupting transitions) to verify that proposed calibrated metrics preserve Vafa et al.'s key discriminative separation between coherent and incoherent world models.
- **Secondary Domain (Othello — Optional Generalization Check)**: `code/world-model-evaluation/othello_world/` contains the full Othello board engine (`data/othello.py`) and `test_world_model.py`. Note that the original Google Drive link for Othello-GPT checkpoints in `othello_world/README.md` returned HTTP 404; if Othello validation is desired later, Othello-GPT models can be loaded from HuggingFace (`Baidicoot/Othello-GPT-Transformer-Lens`) or trained directly via the synthetic Othello generator in `othello_world/data/othello.py`.
