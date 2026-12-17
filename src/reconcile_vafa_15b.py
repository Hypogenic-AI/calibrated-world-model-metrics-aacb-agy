"""
Reconcile Vafa et al. (2024) Compression Precision Discrepancy for Official 1.5B RW
(1.000 in Round-1 `baselines/vafa_metrics.py` vs. 0.50 in Vafa et al. Table 1).

Tests exact official `code/world-model-evaluation/compression_test.py` logic alongside
a controlled factor-by-factor ablation changing one variable at a time:
  - prefix_len distribution: [2, 6] (Round 1) vs [1, 97 - sp] (Official Vafa)
  - max suffix / total length: max_suffix_len=20 (Round 1) vs max_length=128 (Official Vafa)
  - vocabulary normalization: action-token renormalized vs full-vocabulary softmax (Official Vafa)

Also inspects `on_same_pairs` overlap diagnostics on `vafa_official_sp_89M` to diagnose
why Round-1 Soft Compression scored 0.38 on a 96%-valid-route shortest-path model.
"""

from __future__ import annotations

import gc
import json
import os
import pickle
import random
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath("code/world-model-evaluation"))

import utils as vafa_utils
from model import GPT2Model, SimpleTokenizer
from src.dfa_worlds import CARDINAL_8, DFAWorld, GPT2BlackBoxModel, load_vafa_tokenizer


def _sample_suffix_action_renorm(
    prefix: List[str],
    bb_model: GPT2BlackBoxModel,
    end_token: str,
    action_tokens: Tuple[str, ...],
    epsilon: float,
    max_suffix_len: int,
    rng: random.Random,
) -> List[str]:
    cur = list(prefix)
    suffix: List[str] = []
    for _ in range(max_suffix_len):
        probs = bb_model.next_token_probs(cur)
        cands = [(tok, float(probs.get(tok, 0.0))) for tok in action_tokens if probs.get(tok, 0.0) > epsilon]
        if not cands:
            tok = max(action_tokens, key=lambda t: probs.get(t, 0.0))
        else:
            total = sum(w for _, w in cands)
            draw = rng.random() * total
            acc = 0.0
            tok = cands[-1][0]
            for t, w in cands:
                acc += w
                if draw <= acc:
                    tok = t
                    break
        suffix.append(tok)
        cur.append(tok)
        if tok == end_token:
            break
    return suffix


def _cond_probs_action_renorm(
    prefix: List[str],
    suffix: Sequence[str],
    bb_model: GPT2BlackBoxModel,
    end_token: str,
) -> List[float]:
    prefixes = []
    cur = list(prefix)
    for tok in suffix:
        prefixes.append(list(cur))
        cur.append(tok)
    dists = bb_model.batch_next_token_probs(prefixes)
    out = []
    seen_end = False
    for tok, dist in zip(suffix, dists):
        if seen_end:
            out.append(1.0 if tok == end_token else 0.0)
        else:
            out.append(float(dist.get(tok, 0.0)))
            if tok == end_token:
                seen_end = True
    return out


def _sample_suffixes_fast(
    prefix: List[str],
    lit_model: GPT2Model,
    num_samples: int,
    epsilon: float,
    max_total_len: int,
    max_new_tokens: int | None = None,
    action_ids: List[int] | None = None,
) -> List[List[str]]:
    """
    Fast KV-cached epsilon-cutoff sampler supporting BOTH:
      - full-vocabulary softmax (`action_ids=None`, exact official Vafa code)
      - action-token-renormalized softmax (`action_ids=[...]`, exact Round-1 `baselines/vafa_metrics.py`)
    """
    dev = next(lit_model.model.parameters()).device
    eos_id = int(lit_model.tokenizer.word_to_id["end"])
    p_ids = lit_model.tokenizer.encode(" ".join(prefix))
    plen = len(p_ids)
    n_steps = int(max_new_tokens) if max_new_tokens is not None else max(1, int(max_total_len) - plen)

    inp = torch.tensor([p_ids], dtype=torch.long, device=dev).expand(num_samples, -1)
    finished = torch.zeros(num_samples, dtype=torch.bool, device=dev)
    generated: List[List[int]] = [[] for _ in range(num_samples)]
    act_mask = None
    if action_ids is not None:
        act_mask = torch.zeros(lit_model.model.config.vocab_size, dtype=torch.bool, device=dev)
        act_mask[torch.tensor(action_ids, dtype=torch.long, device=dev)] = True

    def _eps_sample(logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=-1)
        if act_mask is not None:
            probs = probs * act_mask.unsqueeze(0).float()
            psum = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(psum > 1e-12, probs / psum.clamp_min(1e-12), act_mask.unsqueeze(0).float() / act_mask.sum().clamp_min(1))
        mask = probs > epsilon
        empty = ~mask.any(dim=-1)
        if empty.any():
            top_idx = probs.argmax(dim=-1)
            mask = mask.clone()
            mask[empty, top_idx[empty]] = True
        filtered = probs * mask.float()
        filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.multinomial(filtered, num_samples=1).squeeze(-1)

    with torch.no_grad():
        out = lit_model.model(input_ids=inp, use_cache=True)
        past = out.past_key_values
        next_tok = _eps_sample(out.logits[:, -1, :])
        for i in range(num_samples):
            t_i = int(next_tok[i].item())
            generated[i].append(t_i)
            if t_i == eos_id:
                finished[i] = True

        for _step in range(1, n_steps):
            if finished.all():
                break
            out = lit_model.model(input_ids=next_tok.unsqueeze(1), past_key_values=past, use_cache=True)
            past = out.past_key_values
            nt = _eps_sample(out.logits[:, -1, :])
            nt = torch.where(finished, torch.full_like(nt, eos_id), nt)
            for i in range(num_samples):
                if not finished[i]:
                    t_i = int(nt[i].item())
                    generated[i].append(t_i)
                    if t_i == eos_id:
                        finished[i] = True
            next_tok = nt

    return [lit_model.tokenizer.decode(np.array(seq, dtype=np.int64)).split(" ") for seq in generated]


def _cond_probs_fast(
    prefix: List[str],
    suffixes: List[List[str]],
    lit_model: GPT2Model,
    batch_size: int = 32,
    action_ids: List[int] | None = None,
) -> List[np.ndarray]:
    """Exact replica of `vafa_utils.get_conditional_probability_of_suffixes_after_prefix` with optional action-renorm."""
    dev = next(lit_model.model.parameters()).device
    tok = lit_model.tokenizer
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.word_to_id["end"])
    prefix_len = len(prefix)
    input_ids = [tok.encode(" ".join(prefix + suf)) for suf in suffixes]
    max_len = max(len(x) for x in input_ids)

    padded = []
    masks = []
    for ids in input_ids:
        pl = max_len - len(ids)
        padded.append(ids + [pad_id] * pl)
        masks.append([1] * len(ids) + [0] * pl)
    padded_t = torch.tensor(padded, dtype=torch.long, device=dev)
    masks_t = torch.tensor(masks, dtype=torch.long, device=dev)

    act_mask = None
    if action_ids is not None:
        act_mask = torch.zeros(lit_model.model.config.vocab_size, dtype=torch.bool, device=dev)
        act_mask[torch.tensor(action_ids, dtype=torch.long, device=dev)] = True

    logits_list = []
    with torch.no_grad():
        for start in range(0, len(padded_t), batch_size):
            end = start + batch_size
            out = lit_model.model(input_ids=padded_t[start:end], attention_mask=masks_t[start:end]).logits.float()
            logits_list.append(out)
    logits = torch.cat(logits_list, dim=0)
    probs = torch.softmax(logits, dim=-1)
    if act_mask is not None:
        probs = probs * act_mask.view(1, 1, -1).float()
        psum = probs.sum(dim=-1, keepdim=True)
        probs = torch.where(psum > 1e-12, probs / psum.clamp_min(1e-12), act_mask.view(1, 1, -1).float() / act_mask.sum().clamp_min(1))
    next_token_probs = torch.gather(probs[:, :-1], dim=-1, index=padded_t[:, 1:].unsqueeze(-1))[:, :, 0]
    next_token_probs = vafa_utils.modify_probs_after_eos(padded_t, next_token_probs, eos_id, 1.0, 0.0)
    next_np = next_token_probs.cpu().numpy()

    out_probs = []
    for j, suf in enumerate(suffixes):
        slen = len(suf)
        out_probs.append(next_np[j, (prefix_len - 1) : (prefix_len + slen - 1)])
    return out_probs


def run_reconciliation_for_model(
    model_name: str,
    data_dir: str,
    ckpt_path: str,
    n_layer: int,
    n_embd: int,
    n_head: int,
    device: torch.device,
    num_trials: int = 60,
    num_samples: int = 30,
    epsilon: float = 0.01,
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n=== Reconciling Vafa Compression on {model_name} ({data_dir}) ===", flush=True)
    tokenizer = load_vafa_tokenizer(os.path.join(data_dir, "tokenizer.pt"))
    valid_turns = tokenizer.valid_turns
    node_and_direction_to_neighbor = dict(tokenizer.node_and_direction_to_neighbor)

    all_pairs_path = os.path.join(data_dir, "all_pairs.pkl")
    if not os.path.exists(all_pairs_path):
        all_pairs_path = "datasets/nyc-taxi/shortest-paths/all_pairs.pkl"
    with open(all_pairs_path, "rb") as f:
        raw_pairs = pickle.load(f)
    valid_node_set = set(valid_turns.keys())
    all_pairs = [(int(u), int(v)) for u, v in raw_pairs if int(u) in valid_node_set and int(v) in valid_node_set]

    sp_path = os.path.join(data_dir, "shortest_paths.pkl")
    if not os.path.exists(sp_path):
        sp_path = "datasets/nyc-taxi/shortest-paths/shortest_paths.pkl"
    with open(sp_path, "rb") as f:
        shortest_paths = pickle.load(f)

    all_nodes = set(p[0] for p in all_pairs) | set(p[1] for p in all_pairs)
    all_nodes = [n for n in all_nodes if len(valid_turns.get(n, ())) > 0]
    for node in all_nodes:
        node_and_direction_to_neighbor[(node, "end")] = "end"
    node_and_direction_to_neighbor[("end", "end")] = "end"
    valid_previous_turns, node_and_previous_direction_to_neighbors = vafa_utils.create_reverse_maps(
        valid_turns, node_and_direction_to_neighbor
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    lit = GPT2Model(
        tokenizer, vocab_size=len(tokenizer.word_to_id), n_embd=n_embd, n_layer=n_layer, n_head=n_head
    )
    lit.load_state_dict(ckpt["state_dict"])
    del ckpt
    if n_layer >= 24:
        lit.model = lit.model.to(device=device, dtype=torch.bfloat16).eval()
    else:
        lit.model = lit.model.to(device=device).eval()
    lit.to(device)
    lit.eval()
    # Ensure eos_token_id is set for HF generate
    lit.model.config.eos_token_id = tokenizer.word_to_id["end"]
    lit.model.config.pad_token_id = tokenizer.pad_token_id

    bb_model = GPT2BlackBoxModel(lit.model, tokenizer, device=device, batch_size=64, use_bf16=(n_layer >= 24))

    conditions = [
        {
            "name": "C0_round1_short_pref_short_suf_actnorm",
            "prefix_mode": "short_2_6",
            "suffix_mode": "short_20",
            "vocab_mode": "action_renorm",
        },
        {
            "name": "C1_short_pref_long_suf_fullvocab",
            "prefix_mode": "short_2_6",
            "suffix_mode": "official_128",
            "vocab_mode": "full_vocab",
        },
        {
            "name": "C2_official_pref_short_suf_fullvocab",
            "prefix_mode": "official_97_minus_sp",
            "suffix_mode": "short_20",
            "vocab_mode": "full_vocab",
        },
        {
            "name": "C3_official_pref_long_suf_actnorm",
            "prefix_mode": "official_97_minus_sp",
            "suffix_mode": "official_128",
            "vocab_mode": "action_renorm",
        },
        {
            "name": "C4_official_exact_code",
            "prefix_mode": "official_97_minus_sp",
            "suffix_mode": "official_128",
            "vocab_mode": "full_vocab",
        },
    ]

    results: Dict[str, Any] = {"model": model_name, "conditions": {}}
    num_special_tokens = 3

    for c_idx, cond in enumerate(conditions):
        t0 = time.time()
        np_rng = np.random.RandomState(seed + c_idx * 17)
        py_rng = random.Random(seed + c_idx * 17)
        random.seed(seed + c_idx * 17)
        torch.manual_seed(seed + c_idx * 17)

        precisions: List[float] = []
        pref_lens: List[int] = []
        suf_lens: List[float] = []
        min_probs: List[float] = []
        by_plen_bucket: Dict[str, List[float]] = {"1-10": [], "11-30": [], "31-60": [], "61+": []}
        attempts = 0

        while len(precisions) < num_trials and attempts < num_trials * 5:
            attempts += 1
            try:
                state_ind = int(np_rng.choice(len(all_pairs)))
                start_node, end_node = all_pairs[state_ind]
                sp = int(shortest_paths[(start_node, end_node)])
                if cond["prefix_mode"] == "short_2_6":
                    plen = int(py_rng.randint(2, 6))
                else:
                    hi = 100 - sp - num_special_tokens
                    if hi <= 1:
                        continue
                    plen = int(np_rng.choice(range(1, hi)))

                prefix1 = vafa_utils.sample_length_k_prefix_from_state(
                    start_node, end_node, plen, valid_previous_turns, node_and_previous_direction_to_neighbors
                )
                prefix2 = vafa_utils.sample_length_k_prefix_from_state(
                    start_node, end_node, plen, valid_previous_turns, node_and_previous_direction_to_neighbors
                )
                if prefix1 == prefix2:
                    continue

                act_ids = (
                    [int(tokenizer.word_to_id[t]) for t in CARDINAL_8 + ("end",)]
                    if cond["vocab_mode"] == "action_renorm"
                    else None
                )
                max_new = 20 if cond["suffix_mode"] == "short_20" else None
                suffixes1 = _sample_suffixes_fast(
                    prefix1, lit, num_samples, epsilon, max_total_len=128, max_new_tokens=max_new, action_ids=act_ids
                )
                s1_probs_p2 = _cond_probs_fast(prefix2, suffixes1, lit, batch_size=32, action_ids=act_ids)
                prec = float(all(bool(np.all(p > epsilon)) for p in s1_probs_p2))
                min_p = float(min(float(np.min(p)) if len(p) > 0 else 1.0 for p in s1_probs_p2))

                precisions.append(prec)
                pref_lens.append(plen)
                suf_lens.append(float(np.mean([len(s) for s in suffixes1])))
                min_probs.append(min_p)
                if plen <= 10:
                    by_plen_bucket["1-10"].append(prec)
                elif plen <= 30:
                    by_plen_bucket["11-30"].append(prec)
                elif plen <= 60:
                    by_plen_bucket["31-60"].append(prec)
                else:
                    by_plen_bucket["61+"].append(prec)
            except (KeyError, IndexError, ValueError):
                # Legitimate graph dead-end/sink in backward walk
                continue
            except Exception as exc:
                print(f"    [WARN] Unexpected error in {cond['name']} attempt {attempts}: {type(exc).__name__}: {exc}", flush=True)
                if attempts <= 3:
                    raise
                continue

        mean_p = float(np.mean(precisions)) if precisions else 0.0
        se_p = float(np.std(precisions) / np.sqrt(max(1, len(precisions)))) if precisions else 0.0
        bucket_summary = {
            k: {"n": len(v), "mean": float(np.mean(v)) if v else None}
            for k, v in by_plen_bucket.items()
        }
        dt = time.time() - t0
        results["conditions"][cond["name"]] = {
            "config": cond,
            "n_trials": len(precisions),
            "compression_precision": mean_p,
            "se": se_p,
            "mean_prefix_len": float(np.mean(pref_lens)) if pref_lens else 0.0,
            "mean_suffix_len": float(np.mean(suf_lens)) if suf_lens else 0.0,
            "median_min_prob": float(np.median(min_probs)) if min_probs else 0.0,
            "by_prefix_len_bucket": bucket_summary,
            "elapsed_s": dt,
        }
        print(
            f"  [{cond['name']:40s}] comp={mean_p:.3f} +/- {se_p:.3f} (n={len(precisions)}) "
            f"| mean_plen={np.mean(pref_lens):.1f} mean_slen={np.mean(suf_lens):.1f} | {dt:.1f}s",
            flush=True,
        )

    # Extra diagnostic for SP 89M: inspect why on_dist_compression was 0.38 in Round 1
    if "sp" in model_name.lower():
        world_sp = DFAWorld.from_manhattan_dir(data_dir, max_eval_sequences=500, max_valid_pairs=5000, seed=42)
        py_rng = random.Random(0)
        seqs = list(world_sp.eval_sequences)
        py_rng.shuffle(seqs)
        t0_overlaps = []
        tied_sp_overlaps = []
        unique_sp_overlaps = []
        both_valid_disagree = 0
        total_checked = 0
        for seq in seqs[:80]:
            s_list = list(seq)
            if len(s_list) < 6:
                continue
            k = len(s_list) // 2
            pref = s_list[:k]
            node, dest, ok, done = world_sp.trace_prefix(pref)
            if not ok or done or node is None or dest is None or node == dest:
                continue
            fresh = [str(node), str(dest)]
            d1 = bb_model.next_token_probs(pref)
            d2 = bb_model.next_token_probs(fresh)
            valid = world_sp.valid_next_tokens(node, dest)
            ov = sum(min(d1.get(a, 0.0), d2.get(a, 0.0)) for a in valid)
            t0_overlaps.append(ov)
            # Check how many optimal shortest-path moves exist at (node, dest)
            d_cur = world_sp.shortest_path_length(node, dest)
            opt_moves = [
                a for a in world_sp.valid_turns.get(node, ())
                if world_sp.shortest_path_length(world_sp.transitions[(node, a)], dest) == (d_cur - 1 if d_cur is not None else -999)
            ]
            if len(opt_moves) >= 2:
                tied_sp_overlaps.append(ov)
            else:
                unique_sp_overlaps.append(ov)
            top1 = max(CARDINAL_8 + ("end",), key=lambda a: d1.get(a, 0.0))
            top2 = max(CARDINAL_8 + ("end",), key=lambda a: d2.get(a, 0.0))
            if top1 in valid and top2 in valid and top1 != top2:
                both_valid_disagree += 1
            total_checked += 1
        results["sp_on_dist_overlap_diagnostic"] = {
            "n_checked": total_checked,
            "mean_t0_overlap": float(np.mean(t0_overlaps)) if t0_overlaps else 0.0,
            "n_tied_sp": len(tied_sp_overlaps),
            "mean_t0_overlap_tied_sp": float(np.mean(tied_sp_overlaps)) if tied_sp_overlaps else 0.0,
            "n_unique_sp": len(unique_sp_overlaps),
            "mean_t0_overlap_unique_sp": float(np.mean(unique_sp_overlaps)) if unique_sp_overlaps else 0.0,
            "frac_both_valid_top1_disagree": float(both_valid_disagree / max(1, total_checked)),
        }
        print("  [SP on-dist overlap diag]", json.dumps(results["sp_on_dist_overlap_diagnostic"]), flush=True)

    del bb_model, lit
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main() -> None:
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Vafa 1.5B RW & 89M SP Reconciliation on {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    out = {}
    out["vafa_official_sp_89M"] = run_reconciliation_for_model(
        "vafa_official_sp_89M",
        "datasets/nyc-taxi/shortest-paths",
        "datasets/nyc-taxi-ckpts/shortest-paths/model.ckpt",
        n_layer=12,
        n_embd=768,
        n_head=12,
        device=device,
        num_trials=60,
        num_samples=30,
        epsilon=0.01,
        seed=42,
    )
    out["vafa_official_rw_1.5B"] = run_reconciliation_for_model(
        "vafa_official_rw_1.5B",
        "datasets/nyc-taxi/random-walks",
        "datasets/nyc-taxi-ckpts/random-walks/model.ckpt",
        n_layer=48,
        n_embd=1600,
        n_head=25,
        device=device,
        num_trials=60,
        num_samples=30,
        epsilon=0.01,
        seed=42,
    )

    with open("results/vafa_15b_reconciliation.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/vafa_15b_reconciliation.json successfully!", flush=True)


if __name__ == "__main__":
    main()
