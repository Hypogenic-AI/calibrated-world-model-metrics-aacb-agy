#!/usr/bin/env bash
# Reproducible download script for Vafa et al. (2024) NYC Taxi Manhattan datasets & checkpoints
set -euo pipefail

mkdir -p datasets/nyc-taxi/shortest-paths \
         datasets/nyc-taxi/noisy-shortest-paths \
         datasets/nyc-taxi/random-walks \
         datasets/nyc-taxi-ckpts/shortest-paths \
         datasets/nyc-taxi-ckpts/noisy-shortest-paths \
         datasets/nyc-taxi-ckpts/random-walks

.venv/bin/python - << 'EOF'
import gdown, os

files = [
    # Shortest-paths (full dataset + graph files)
    ("1caGuC8Xx5QBwxhTerc6FAsWjpXGxK1Fb", "datasets/nyc-taxi/shortest-paths/all_nodes.pkl"),
    ("1PYShGLmRhXB9jK1JAjDaav3CEo9c-7wA", "datasets/nyc-taxi/shortest-paths/node_and_direction_to_neighbor.pkl"),
    ("1Fu7qlJcIJjfaUGgBzCFlkQbfSh712XcE", "datasets/nyc-taxi/shortest-paths/node_and_neighbor_to_direction.pkl"),
    ("1bAcaSua9jp4d9qfIliprDhCe_2ZFa_Mf", "datasets/nyc-taxi/shortest-paths/valid_turns.pkl"),
    ("1bM8RD7pbf5-3HZBbFbeFMnrOE0ivVMNl", "datasets/nyc-taxi/shortest-paths/tokenizer.pt"),
    ("1QXzsF0Zn-cZ6SERX57HPLe6DTWETRod6", "datasets/nyc-taxi/shortest-paths/heldout_sequences.txt"),
    ("1rTEszk_BaUAg97yW9EXmB5M_3sIt3QYr", "datasets/nyc-taxi/shortest-paths/all_pairs.pkl"),
    ("1GNQiCStd6ujJfWuKRD_FNyaJHfrW4xyH", "datasets/nyc-taxi/shortest-paths/shortest_paths.pkl"),
    ("13e2qaabV2ix_fOFVVYjQB2OHDtZEmeLr", "datasets/nyc-taxi/shortest-paths/train_sequences.txt"),
    # Noisy-shortest-paths (graph metadata, tokenizer, heldout)
    ("1a1Fd27Rp8FCEK9Cty1EuKbjTohHR6bzX", "datasets/nyc-taxi/noisy-shortest-paths/all_nodes.pkl"),
    ("1-lxDfMDjquvg6veekmTF08j44v5T0g4K", "datasets/nyc-taxi/noisy-shortest-paths/node_and_direction_to_neighbor.pkl"),
    ("1EYLnUYvIJP_ZFFkS3RssB6ukWPitZsML", "datasets/nyc-taxi/noisy-shortest-paths/node_and_neighbor_to_direction.pkl"),
    ("11OMv9rkt4DUt0_AVEpQZKu8uXy8HyTpW", "datasets/nyc-taxi/noisy-shortest-paths/valid_turns.pkl"),
    ("1G2NorD8MqyS-Y_wiAbW35T8ZXdTSy6EC", "datasets/nyc-taxi/noisy-shortest-paths/tokenizer.pt"),
    ("1JN2_qJBSMeyETvLCPNLtkiwGWLvDFZeJ", "datasets/nyc-taxi/noisy-shortest-paths/heldout_sequences.txt"),
    # Random-walks (graph metadata, tokenizer, heldout)
    ("1c1Ei9VFYGlJt4v0SZ0495EuvzdigNDvz", "datasets/nyc-taxi/random-walks/all_nodes.pkl"),
    ("1yUuc_RFKAQpVVny2oGKvU3eMqPAZ8fpr", "datasets/nyc-taxi/random-walks/node_and_direction_to_neighbor.pkl"),
    ("1LX3tt-m339KX-bnKRCgc2HDA8ENmcP4h", "datasets/nyc-taxi/random-walks/node_and_neighbor_to_direction.pkl"),
    ("1ViB6H0YtuicVFOLN3MSkqcnkMPWq6JXX", "datasets/nyc-taxi/random-walks/valid_turns.pkl"),
    ("1i1wY5VJ2tMnslLL7QfwvdSAqU31kt6Yh", "datasets/nyc-taxi/random-walks/tokenizer.pt"),
    ("19ehdLHSLvtSiw2ZgnMB6CeQkTEAc_ZSB", "datasets/nyc-taxi/random-walks/heldout_sequences.txt"),
    # Official Pretrained Checkpoints
    ("1KBHwqCh7nl9VphMPpZMBvBLEJ6Cb3_Dj", "datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt"),
    ("1A18bwcfi6o2bnPFqbbNHVJ_FX1N2hlCO", "datasets/nyc-taxi-ckpts/noisy-shortest-paths/model.ckpt"),
    ("1RkR6PbUGW5aSheJpKFzk-kEdVa6O9P9X", "datasets/nyc-taxi-ckpts/random-walks/model.ckpt"),
]

for fid, dst in files:
    if not os.path.exists(dst):
        gdown.download(id=fid, output=dst, quiet=False)
EOF
