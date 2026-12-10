#!/usr/bin/env python3
"""Test root-unfold coordinates as a Bayesian sequence filter."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import sentencepiece as spm
import torch

import s1_real_corpus_annealed_token_space as real
from s1_root_unfold_token_embedding import derive_root_unfold_embedding


EPS = 1e-9


def collect_sequences(
    data: str,
    sp: spm.SentencePieceProcessor,
    max_lines: int,
    max_tokens: int,
    test_mod: int,
    target_vocab: int,
) -> Tuple[List[List[int]], List[List[int]], List[int], Dict[str, int]]:
    frequency: Counter[int] = Counter()
    encoded: List[Tuple[int, List[int]]] = []
    for line_index, _raw, text in real.iter_english(data, max_lines):
        ids = [token for token in sp.encode(text, out_type=int) if token >= 4][:max_tokens]
        frequency.update(ids)
        encoded.append((line_index, ids))
    target_ids = [
        token for token, _count in frequency.most_common()
        if real.WORD_PIECE.fullmatch(sp.id_to_piece(token))
    ][:target_vocab]
    if len(target_ids) != target_vocab:
        raise RuntimeError(f"only {len(target_ids)} readable pieces")
    token_map = {token: index for index, token in enumerate(target_ids)}
    train: List[List[int]] = []
    test: List[List[int]] = []
    for line_index, ids in encoded:
        row = [token_map[token] for token in ids if token in token_map]
        if len(row) < 3:
            continue
        (test if line_index % test_mod == 0 else train).append(row)
    return train, test, target_ids, {
        "scanned_valid_lines": len(encoded),
        "train_sequences": len(train),
        "test_sequences": len(test),
        "train_tokens": sum(map(len, train)),
        "test_tokens": sum(map(len, test)),
    }


def context_counts(sequences: Sequence[Sequence[int]], vocab: int, window: int) -> torch.Tensor:
    counts = torch.zeros((vocab, vocab), dtype=torch.float64)
    for row in sequences:
        for pos, center in enumerate(row):
            lo, hi = max(0, pos - window), min(len(row), pos + window + 1)
            for other in range(lo, hi):
                if other != pos:
                    counts[center, row[other]] += 1.0
    return counts


def build_tables(
    q: torch.Tensor,
    sequences: Sequence[Sequence[int]],
    alpha: float,
) -> Dict[str, torch.Tensor]:
    vocab, leaves = q.shape
    frequency = torch.full((vocab,), alpha, dtype=torch.float64)
    transition = torch.full((leaves, leaves), alpha, dtype=torch.float64)
    for row in sequences:
        frequency.index_add_(0, torch.tensor(row), torch.ones(len(row), dtype=torch.float64))
        for left, right in zip(row, row[1:]):
            transition += torch.outer(q[left], q[right])
    p_token = frequency / frequency.sum()
    rho = (p_token[:, None] * q).sum(dim=0).clamp_min(EPS)
    likelihood = q / rho[None, :]
    emission = (q * p_token[:, None] / rho[None, :]).T
    emission /= emission.sum(dim=1, keepdim=True).clamp_min(EPS)
    transition /= transition.sum(dim=1, keepdim=True).clamp_min(EPS)
    return {
        "p_token": p_token,
        "rho": rho / rho.sum(),
        "likelihood": likelihood,
        "emission": emission,
        "transition": transition,
    }


def normalize(x: torch.Tensor) -> torch.Tensor:
    return x.clamp_min(EPS) / x.clamp_min(EPS).sum()


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> float:
    p, q = normalize(p), normalize(q)
    m = 0.5 * (p + q)
    return float((0.5 * (p * (p / m).log()).sum() + 0.5 * (q * (q / m).log()).sum()).item())


def matrix_contrast(matrix: torch.Tensor, reference: torch.Tensor) -> Dict[str, float]:
    l1 = (matrix - reference[None, :]).abs().sum(dim=1)
    pair_l1 = torch.cdist(matrix, matrix, p=1)
    return {
        "mean_l1_from_reference": float(l1.mean().item()),
        "max_l1_from_reference": float(l1.max().item()),
        "dobrushin_total_variation": float((0.5 * pair_l1.max()).item()),
    }


def final_state(row: Sequence[int], tables: Dict[str, torch.Tensor], mode: str) -> torch.Tensor:
    q = tables["q"]
    if mode == "additive":
        return normalize(q[torch.tensor(row)].sum(dim=0))
    state = tables["rho"].clone()
    for token in row:
        state = normalize(state * tables["likelihood"][token])
        if mode == "filter":
            state = normalize(state @ tables["transition"])
    return state


def evaluate(
    sequences: Sequence[Sequence[int]],
    tables: Dict[str, torch.Tensor],
    mode: str,
) -> Dict[str, float]:
    q = tables["q"]
    total_nll = 0.0
    correct = 0
    count = 0
    entropies: List[float] = []
    peaks: List[float] = []
    for row in sequences:
        additive = torch.zeros_like(tables["rho"])
        state = tables["rho"].clone()
        for token, target in zip(row, row[1:]):
            if mode == "unigram":
                prediction = tables["p_token"]
            elif mode == "last_token":
                next_prior = normalize(q[token] @ tables["transition"])
                prediction = normalize(next_prior @ tables["emission"])
                state = q[token]
            elif mode == "additive":
                additive += q[token]
                state = normalize(additive)
                prediction = normalize((state @ tables["transition"]) @ tables["emission"])
            elif mode == "static_bayes":
                state = normalize(state * tables["likelihood"][token])
                prediction = normalize((state @ tables["transition"]) @ tables["emission"])
            elif mode == "filter":
                posterior = normalize(state * tables["likelihood"][token])
                state = normalize(posterior @ tables["transition"])
                prediction = normalize(state @ tables["emission"])
            else:
                raise ValueError(mode)
            total_nll -= math.log(max(float(prediction[target].item()), EPS))
            correct += int(int(prediction.argmax().item()) == target)
            count += 1
            entropies.append(float((-(state * state.clamp_min(EPS).log()).sum() / math.log(len(state))).item()))
            peaks.append(float(state.max().item()))
    return {
        "next_token_nll": total_nll / count,
        "top1_accuracy": correct / count,
        "normalized_state_entropy": sum(entropies) / len(entropies),
        "mean_state_peak": sum(peaks) / len(peaks),
        "transitions": count,
    }


def order_audit(sequences: Sequence[Sequence[int]], tables: Dict[str, torch.Tensor]) -> Dict[str, float]:
    rows = [row[:-1] for row in sequences[: min(512, len(sequences))] if len(row) >= 3]
    result = {}
    for mode in ("additive", "static_bayes", "filter"):
        values = [js_divergence(final_state(row, tables, mode), final_state(list(reversed(row)), tables, mode)) for row in rows]
        result[f"{mode}_reverse_js"] = sum(values) / len(values)
    return result


def run(args: argparse.Namespace) -> Dict[str, object]:
    started = time.time()
    torch.manual_seed(args.seed)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    train, test, target_ids, corpus = collect_sequences(
        args.data, sp, args.max_scan_lines, args.max_sentence_tokens,
        args.test_mod, args.target_vocab,
    )
    counts = context_counts(train, args.target_vocab, args.window)
    q_sqrt, embedding_audit = derive_root_unfold_embedding(
        counts, args.leaves, steps=args.embedding_steps,
        learning_rate=args.learning_rate, device=args.device,
    )
    q = q_sqrt.to(torch.float64).square()
    q /= q.sum(dim=1, keepdim=True)
    tables = build_tables(q, train, args.alpha)
    tables["q"] = q
    arms = {mode: evaluate(test, tables, mode) for mode in (
        "unigram", "last_token", "additive", "static_bayes", "filter"
    )}
    generator = torch.Generator().manual_seed(args.seed + 1)
    shuffled_q = q[torch.randperm(len(q), generator=generator)]
    shuffled = build_tables(shuffled_q, train, args.alpha)
    shuffled["q"] = shuffled_q
    arms["shuffled_filter"] = evaluate(test, shuffled, "filter")
    order = order_audit(test, tables)
    max_norm_error = max(
        float((tables["transition"].sum(1) - 1).abs().max()),
        float((tables["emission"].sum(1) - 1).abs().max()),
        abs(float(tables["rho"].sum()) - 1.0),
    )
    table_audit = {
        "max_normalization_error": max_norm_error,
        "route_probability": matrix_contrast(q, tables["rho"]),
        "transition": matrix_contrast(tables["transition"], tables["transition"].mean(dim=0)),
        "emission": matrix_contrast(tables["emission"], tables["p_token"]),
        "likelihood_ratio_std": float(tables["likelihood"].std().item()),
    }
    gates = {
        "finite_metrics": all(math.isfinite(value) for arm in arms.values() for value in arm.values()),
        "normalized_within_1e_6": max_norm_error < 1e-6,
        "static_bayes_order_invariant": order["static_bayes_reverse_js"] < 1e-8,
        "filter_order_sensitive": order["filter_reverse_js"] > 1e-4,
        "filter_beats_unigram_by_0_01": arms["filter"]["next_token_nll"] <= arms["unigram"]["next_token_nll"] - 0.01,
        "filter_beats_additive": arms["filter"]["next_token_nll"] < arms["additive"]["next_token_nll"],
        "filter_beats_static_bayes": arms["filter"]["next_token_nll"] < arms["static_bayes"]["next_token_nll"],
        "shuffle_hurts_by_0_005": arms["shuffled_filter"]["next_token_nll"] >= arms["filter"]["next_token_nll"] + 0.005,
    }
    return {
        "claim": "S1-ROOT-UNFOLD-BAYES-C01",
        "experiment": "P-S1-ROOT-UNFOLD-BAYES01",
        "config": vars(args),
        "corpus": corpus,
        "pieces": [sp.id_to_piece(token) for token in target_ids],
        "embedding_audit": embedding_audit,
        "table_audit": table_audit,
        "arms": arms,
        "order_audit": order,
        "gates": gates,
        "smoke_pass": all(gates.values()),
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--max-scan-lines", type=int, default=20_000)
    parser.add_argument("--max-sentence-tokens", type=int, default=32)
    parser.add_argument("--test-mod", type=int, default=10)
    parser.add_argument("--target-vocab", type=int, default=64)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--leaves", type=int, default=8)
    parser.add_argument("--embedding-steps", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=19601)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    summary = run(args)
    (evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (evidence / "command.txt").write_text(" ".join(__import__("sys").argv) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
