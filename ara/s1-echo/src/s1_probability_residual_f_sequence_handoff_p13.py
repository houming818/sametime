#!/usr/bin/env python3
"""Direct sequence handoff smoke for the frozen probability-residual F."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch


CLAIM = "S1-F-SEQUENCE-HANDOFF-P13-C01"
EPS = 1e-30


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_english(path: Path, max_lines: int):
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line_index, line in enumerate(handle):
            if line_index >= max_lines:
                break
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) >= 2 and fields[1].strip():
                yield line_index, fields[1]


def collect_events(data: Path, processor, target_map, max_lines: int, test_mod: int,
                   max_tokens: int, max_events: int):
    train_counts = Counter()
    train_target = np.zeros(len(target_map), dtype=np.float64)
    sealed = []
    for line_index, text in iter_english(data, max_lines):
        ids = [token for token in processor.encode(text, out_type=int) if token >= 4][:max_tokens]
        mapped = [target_map.get(token, -1) for token in ids]
        rows = [(mapped[pos], mapped[pos + 1], mapped[pos + 2]) for pos in range(len(mapped) - 2)
                if mapped[pos] >= 0 and mapped[pos + 1] >= 0 and mapped[pos + 2] >= 0]
        if line_index % test_mod == 0:
            if len(sealed) < max_events:
                sealed.extend(rows[: max_events - len(sealed)])
        else:
            for row in rows:
                train_counts[row] += 1
                train_target[row[2]] += 1
    events = np.asarray(sealed, dtype=np.int64)
    unseen = np.asarray([train_counts[tuple(row)] == 0 for row in events], dtype=bool)
    return events, unseen, train_target, len(train_counts)


def target_projection(probability: torch.Tensor, context_columns: torch.Tensor) -> torch.Tensor:
    selected = probability.index_select(-1, context_columns).clamp_min(EPS)
    return selected / selected.sum(dim=-1, keepdim=True).clamp_min(EPS)


def score(probability: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    chosen = probability.gather(1, target[:, None]).squeeze(1).clamp_min(EPS)
    loss = -chosen.log()
    selected = loss[mask]
    prediction = probability.argmax(dim=1)
    return {
        "events": int(mask.sum().item()),
        "nll": float(selected.mean().item()),
        "ppl": float(math.exp(min(50.0, selected.mean().item()))),
        "top1": float((prediction[mask] == target[mask]).float().mean().item()),
    }


def evaluate(probability: torch.Tensor, target: torch.Tensor, unseen: torch.Tensor):
    return {
        "overall": score(probability, target, torch.ones_like(unseen, dtype=torch.bool)),
        "unseen_exact": score(probability, target, unseen),
        "seen_exact": score(probability, target, ~unseen),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="ara/s1-echo/evidence/s1_probability_residual_embedding_checkpoint_a13/formal/depth_5_seed20260928/embedding_checkpoint.pt")
    parser.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-lines", type=int, default=200_000)
    parser.add_argument("--test-mod", type=int, default=10)
    parser.add_argument("--max-sentence-tokens", type=int, default=96)
    parser.add_argument("--max-events", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=20260928)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint)
    data_path = Path(args.data)
    spm_path = Path(args.spm_model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "treeheap_probability_residual_embedding_v1":
        raise RuntimeError("unexpected checkpoint format")
    if checkpoint.get("spm_sha256") != sha256(spm_path):
        raise RuntimeError("SentencePiece hash mismatch")

    target_ids = [int(value) for value in checkpoint["target_ids"]]
    context_ids = [int(value) for value in checkpoint["context_ids"]]
    target_map = {token: index for index, token in enumerate(target_ids)}
    context_map = {token: index for index, token in enumerate(context_ids)}
    if any(token not in context_map for token in target_ids):
        raise RuntimeError("target vocabulary is not contained in context vocabulary")
    context_columns = torch.tensor([context_map[token] for token in target_ids], dtype=torch.long)

    processor = spm.SentencePieceProcessor(model_file=str(spm_path))
    events, unseen_np, train_target, unique_train_trigrams = collect_events(
        data_path, processor, target_map, args.max_lines, args.test_mod,
        args.max_sentence_tokens, args.max_events,
    )
    if len(events) < 1000 or int(unseen_np.sum()) < 500:
        raise RuntimeError(f"insufficient events={len(events)} unseen={int(unseen_np.sum())}")
    a = torch.from_numpy(events[:, 0])
    b = torch.from_numpy(events[:, 1])
    c = torch.from_numpy(events[:, 2])
    unseen = torch.from_numpy(unseen_np)

    depth = int(checkpoint["depth"])
    leaves = 2**depth
    leaf_offset = leaves - 1
    token_leaf = checkpoint["token_leaf"].long()
    node_probability = checkpoint["node_probability"].double()
    node_residual = checkpoint["node_residual"].double()
    path_bits = checkpoint["token_path_bits"].long()

    reconstructed = node_probability[0].repeat(len(target_ids), 1)
    nodes = torch.zeros(len(target_ids), dtype=torch.long)
    for level in range(depth):
        nodes = nodes * 2 + 1 + path_bits[:, level]
        reconstructed += node_residual[nodes]
    leaf_probability = node_probability[leaf_offset + token_leaf]
    closure = float((reconstructed - leaf_probability).abs().max().item())

    f_context = 0.5 * (reconstructed[a] + reconstructed[b])
    f_probability = target_projection(f_context, context_columns)
    exact_context = checkpoint["token_context_sqrt_probability"].double().square()
    exact_probability = target_projection(0.5 * (exact_context[a] + exact_context[b]), context_columns)

    generator = torch.Generator().manual_seed(args.seed + 11)
    permutation = torch.randperm(len(target_ids), generator=generator)
    permuted_probability = target_projection(
        0.5 * (reconstructed[permutation[a]] + reconstructed[permutation[b]]), context_columns
    )
    unigram = torch.from_numpy(train_target + 0.1).double()
    unigram = unigram / unigram.sum()
    unigram_probability = unigram[None, :].expand(len(events), -1)

    shuffled_a = a[torch.randperm(len(a), generator=torch.Generator().manual_seed(args.seed + 17))]
    shuffled_probability = target_projection(
        0.5 * (reconstructed[shuffled_a] + reconstructed[b]), context_columns
    )
    reverse_probability = target_projection(0.5 * (reconstructed[b] + reconstructed[a]), context_columns)

    arms = {
        "f_leaf": evaluate(f_probability, c, unseen),
        "exact_profile": evaluate(exact_probability, c, unseen),
        "permuted_f_leaf": evaluate(permuted_probability, c, unseen),
        "unigram": evaluate(unigram_probability, c, unseen),
        "shuffle_first": evaluate(shuffled_probability, c, unseen),
    }
    f_unseen = arms["f_leaf"]["unseen_exact"]["nll"]
    normalization = float((f_probability.sum(1) - 1.0).abs().max().item())
    reverse_delta = float((f_probability - reverse_probability).abs().max().item())
    gates = {
        "P0_finite": bool(torch.isfinite(f_probability).all().item() and all(
            math.isfinite(block["unseen_exact"]["nll"]) for block in arms.values()
        )),
        "P1_events_ge_1000_unseen_ge_500": len(events) >= 1000 and int(unseen.sum()) >= 500,
        "P2_path_residual_closure_le_1e_6": closure <= 1e-6,
        "P3_fold_normalization_le_1e_6": normalization <= 1e-6,
        "P4_reverse_pair_delta_le_1e_7": reverse_delta <= 1e-7,
        "P5_beats_permuted_by_0_005": arms["permuted_f_leaf"]["unseen_exact"]["nll"] - f_unseen >= 0.005,
        "P6_beats_unigram_by_0_005": arms["unigram"]["unseen_exact"]["nll"] - f_unseen >= 0.005,
        "P7_shuffle_first_damage_ge_0_005": arms["shuffle_first"]["unseen_exact"]["nll"] - f_unseen >= 0.005,
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "boundary": "Authentic frozen A13 probability-residual F direct sequence handoff; no learned READ, Decoder, translation, or free generation.",
        "config": vars(args),
        "material": {
            "checkpoint_sha256": sha256(checkpoint_path),
            "spm_sha256": sha256(spm_path),
            "depth": depth,
            "leaves": leaves,
            "target_tokens": len(target_ids),
            "context_tokens": len(context_ids),
            "sealed_events": len(events),
            "unseen_exact_events": int(unseen.sum().item()),
            "unique_train_trigrams": unique_train_trigrams,
        },
        "audits": {
            "path_residual_closure_max_abs": closure,
            "fold_normalization_max_abs": normalization,
            "reverse_pair_probability_max_abs": reverse_delta,
        },
        "arms": arms,
        "gates": gates,
    }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "command.txt").write_text(json.dumps(vars(args), indent=2) + "\n", encoding="utf-8")
    (out / "SHA256SUMS").write_text(f"{sha256(summary_path)}  summary.json\n", encoding="ascii")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
