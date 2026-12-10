#!/usr/bin/env python3
"""Test ordered-pair background growth with one autoregressive token softmax."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import spacy
import torch
from torch import nn
import torch.nn.functional as F

from s1_frequency_seeded_falling_embedding_a08 import FallingTree
from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_one_shot_pair_measurement_p04 import make_embedding
from s1_pair_relation_background_fall_p03 import (
    build_eval_states,
    build_pair_states,
    build_unigram_fields,
    file_sha256,
    select_vocabulary,
    write_json,
)


CLAIM = "S1-PAIR-AUTOREGRESSIVE-P05-C01"


class SequentialPairRead(nn.Module):
    """One recurrent decoder and one shared vocabulary projection."""

    def __init__(self, feature_dim: int, vocab_size: int, hidden: int, token_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.eos = vocab_size
        self.bos = vocab_size + 1
        self.context = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.Tanh(),
        )
        self.embedding = nn.Embedding(vocab_size + 2, token_dim)
        self.cell = nn.GRUCell(token_dim + hidden, hidden)
        self.output = nn.Linear(hidden, vocab_size + 1)

    def teacher_logits(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        context = self.context(features)
        hidden = context
        previous = torch.full(
            (features.shape[0],), self.bos, dtype=torch.long, device=features.device,
        )
        logits = []
        for step in range(targets.shape[1]):
            hidden = self.cell(torch.cat((self.embedding(previous), context), dim=1), hidden)
            logits.append(self.output(hidden))
            previous = targets[:, step]
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def greedy(self, features: torch.Tensor, max_output: int) -> torch.Tensor:
        context = self.context(features)
        hidden = context
        previous = torch.full(
            (features.shape[0],), self.bos, dtype=torch.long, device=features.device,
        )
        done = torch.zeros(features.shape[0], dtype=torch.bool, device=features.device)
        outputs = []
        for _ in range(max_output):
            hidden = self.cell(torch.cat((self.embedding(previous), context), dim=1), hidden)
            current = self.output(hidden).argmax(1)
            current = torch.where(done, torch.full_like(current, self.eos), current)
            outputs.append(current)
            done |= current.eq(self.eos)
            previous = current
            if bool(done.all()):
                break
        return torch.stack(outputs, dim=1)


def sequence_targets(identities: Sequence[Tuple[str, str]], target_index: Dict[str, int], eos: int):
    return torch.tensor(
        [[target_index[left], target_index[right], eos] for left, right in identities],
        dtype=torch.long,
    )


def train_decoder(features: torch.Tensor, targets: torch.Tensor, args, seed_offset: int = 0):
    device = torch.device(args.device)
    torch.manual_seed(args.seed + seed_offset)
    model = SequentialPairRead(
        features.shape[1], args.target_budget, args.hidden, args.token_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    features = features.to(device)
    targets = targets.to(device)
    batch_generator = torch.Generator().manual_seed(args.seed + 73)
    trace = []
    for step in range(args.steps + 1):
        rows = torch.randint(
            len(features), (min(args.batch_size, len(features)),), generator=batch_generator,
        ).to(device)
        logits = model.teacher_logits(features[rows], targets[rows])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets[rows].reshape(-1))
        if step == 0 or step == args.steps or step % max(1, args.steps // 10) == 0:
            trace.append({"step": step, "teacher_nll": float(loss.detach().cpu())})
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, trace


def clean_sequence(row: Sequence[int], eos: int) -> Tuple[List[int], bool]:
    clean = []
    for token in row:
        token = int(token)
        if token == eos:
            return clean, True
        clean.append(token)
    return clean, False


def metric_block(predictions: torch.Tensor, targets: torch.Tensor, eos: int,
                 max_output: int, mask: torch.Tensor | None = None) -> Dict[str, float]:
    if mask is not None:
        predictions = predictions[mask]
        targets = targets[mask]
    count = len(targets)
    if count == 0:
        return {"count": 0}
    first = predictions[:, 0] if predictions.shape[1] else torch.full((count,), eos)
    second = predictions[:, 1] if predictions.shape[1] > 1 else torch.full((count,), eos)
    first_ok = first.eq(targets[:, 0])
    second_ok = second.eq(targets[:, 1])
    prefix_ok = first_ok & second_ok
    sequences = []
    eos_hits = []
    pair_anywhere = 0
    adjacent_equal = 0
    adjacent_total = 0
    max_shares = []
    for row, target in zip(predictions.tolist(), targets.tolist()):
        sequence, eos_hit = clean_sequence(row, eos)
        sequences.append(sequence)
        eos_hits.append(eos_hit)
        pair_anywhere += int(any(
            left == target[0] and right == target[1]
            for left, right in zip(sequence, sequence[1:])
        ))
        adjacent_equal += sum(left == right for left, right in zip(sequence, sequence[1:]))
        adjacent_total += max(0, len(sequence) - 1)
        counts = Counter(sequence)
        max_shares.append(max(counts.values()) / len(sequence) if sequence else 0.0)
    lengths = [len(row) for row in sequences]
    return {
        "count": count,
        "first_token_accuracy": float(first_ok.float().mean()),
        "second_token_accuracy": float(second_ok.float().mean()),
        "second_given_first_accuracy": float(second_ok[first_ok].float().mean()) if bool(first_ok.any()) else 0.0,
        "prefix_pair_exact": float(prefix_ok.float().mean()),
        "ordered_pair_anywhere": pair_anywhere / count,
        "eos_hit_rate": sum(eos_hits) / count,
        "cap_rate": sum(not value for value in eos_hits) / count,
        "nonempty_rate": sum(value > 0 for value in lengths) / count,
        "mean_length": statistics.fmean(lengths),
        "median_length": statistics.median(lengths),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "adjacent_repetition_rate": adjacent_equal / max(1, adjacent_total),
        "mean_max_token_share": statistics.fmean(max_shares),
        "max_output": max_output,
    }


@torch.no_grad()
def generate_all(model: SequentialPairRead, features: torch.Tensor, args) -> torch.Tensor:
    rows = []
    model.eval()
    for start in range(0, len(features), args.batch_size):
        generated = model.greedy(
            features[start:start + args.batch_size].to(args.device), args.max_output,
        ).cpu()
        if generated.shape[1] < args.max_output:
            padding = torch.full(
                (generated.shape[0], args.max_output - generated.shape[1]),
                model.eos, dtype=torch.long,
            )
            generated = torch.cat((generated, padding), dim=1)
        rows.append(generated)
    return torch.cat(rows)


def evaluate_model(model, features, targets, unseen, args):
    predictions = generate_all(model, features, args)
    return {
        "all": metric_block(predictions, targets, model.eos, args.max_output),
        "seen_pairs": metric_block(predictions, targets, model.eos, args.max_output, ~unseen),
        "unseen_pairs": metric_block(predictions, targets, model.eos, args.max_output, unseen),
    }, predictions


def intervention_features(features: torch.Tensor, seed: int):
    generator = torch.Generator().manual_seed(seed)
    return {
        "zero_state": torch.zeros_like(features),
        "shuffled_state": features[torch.randperm(len(features), generator=generator)],
    }


def frequent_baseline(train_targets: torch.Tensor, eval_count: int, vocab: int, eos: int,
                      max_output: int) -> torch.Tensor:
    left = int(torch.bincount(train_targets[:, 0], minlength=vocab).argmax())
    right = int(torch.bincount(train_targets[:, 1], minlength=vocab).argmax())
    row = [left, right, eos] + [eos] * max(0, max_output - 3)
    return torch.tensor([row[:max_output]] * eval_count, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--build-records", type=int, default=500)
    parser.add_argument("--eval-records", type=int, default=100)
    parser.add_argument("--test-mod", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--target-budget", type=int, default=512)
    parser.add_argument("--context-budget", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=3)
    parser.add_argument("--pair-distance", type=int, default=3)
    parser.add_argument("--max-build-pairs", type=int, default=20000)
    parser.add_argument("--max-eval-pairs", type=int, default=10000)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--residual-clip", type=float, default=8.0)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--token-dim", type=int, default=96)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-output", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.time()
    out = Path(args.evidence_dir)
    out.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load(args.spacy_model)
    targets, contexts, vocabulary_receipt = select_vocabulary(args, nlp)
    target_index, context_index, unigram, global_probability, _frequency = build_unigram_fields(
        args, nlp, targets, contexts,
    )
    train_states, train_masses, train_identities, train_pair_types = build_pair_states(
        args, nlp, target_index, context_index, unigram, global_probability,
    )
    eval_states, eval_identities, _labels, eval_unseen, _distances, parsed_records = build_eval_states(
        args, nlp, target_index, context_index, unigram, global_probability, train_pair_types,
    )
    if len(train_states) < 2 * args.leaves or len(eval_states) < 100:
        raise RuntimeError("insufficient train/eval pair states")

    counts = train_states.double() * train_masses.double()[:, None]
    tree = FallingTree(
        train_states, counts, torch.arange(len(train_states)), args.leaves,
        args.channel_alpha, args.beta, 0.0, "hard", args.seed_tokens, args.split_iters,
    )
    initial_train = make_embedding(train_states, tree, True)
    initial_eval = make_embedding(eval_states, tree, True)
    tree.finish()
    final_train = make_embedding(train_states, tree, True)
    final_eval = make_embedding(eval_states, tree, True)
    route_train = final_train[:, :args.leaves]
    route_eval = final_eval[:, :args.leaves]

    train_targets = sequence_targets(train_identities, target_index, args.target_budget)
    eval_targets = sequence_targets(eval_identities, target_index, args.target_budget)

    initial_model, initial_trace = train_decoder(initial_train, train_targets, args)
    final_model, final_trace = train_decoder(final_train, train_targets, args)
    route_model, route_trace = train_decoder(route_train, train_targets, args)
    shuffled_generator = torch.Generator().manual_seed(args.seed + 404)
    shuffled_train = final_train[torch.randperm(len(final_train), generator=shuffled_generator)]
    shuffled_model, shuffled_trace = train_decoder(shuffled_train, train_targets, args)

    initial_metrics, initial_predictions = evaluate_model(
        initial_model, initial_eval, eval_targets, eval_unseen, args,
    )
    final_metrics, final_predictions = evaluate_model(
        final_model, final_eval, eval_targets, eval_unseen, args,
    )
    route_metrics, _ = evaluate_model(route_model, route_eval, eval_targets, eval_unseen, args)
    shuffled_train_metrics, _ = evaluate_model(
        shuffled_model, final_eval, eval_targets, eval_unseen, args,
    )
    intervention_metrics = {}
    for name, features in intervention_features(final_eval, args.seed + 505).items():
        intervention_metrics[name], _ = evaluate_model(
            final_model, features, eval_targets, eval_unseen, args,
        )
    frequent_prediction = frequent_baseline(
        train_targets, len(eval_targets), args.target_budget, args.target_budget, args.max_output,
    )
    frequent_metrics = {
        "all": metric_block(
            frequent_prediction, eval_targets, args.target_budget, args.max_output,
        )
    }

    final_all = final_metrics["all"]
    initial_all = initial_metrics["all"]
    control_prefix = [
        route_metrics["all"]["prefix_pair_exact"],
        shuffled_train_metrics["all"]["prefix_pair_exact"],
        intervention_metrics["zero_state"]["all"]["prefix_pair_exact"],
        intervention_metrics["shuffled_state"]["all"]["prefix_pair_exact"],
        frequent_metrics["all"]["prefix_pair_exact"],
    ]
    gates = {
        "P0_contract": bool(
            len(eval_targets) >= 100
            and all(math.isfinite(value) for value in final_all.values())
            and initial_train.shape[1] == final_train.shape[1]
        ),
        "P1_prefix_pair_improves": final_all["prefix_pair_exact"] > initial_all["prefix_pair_exact"],
        "P2_conditional_second_improves": (
            final_all["second_given_first_accuracy"] > initial_all["second_given_first_accuracy"]
        ),
        "P3_beats_controls": final_all["prefix_pair_exact"] > max(control_prefix),
        "P4_stopping_healthy": final_all["eos_hit_rate"] >= 0.90 and final_all["cap_rate"] <= 0.10,
        "P5_input_causal": final_all["prefix_pair_exact"] - max(
            intervention_metrics["zero_state"]["all"]["prefix_pair_exact"],
            intervention_metrics["shuffled_state"]["all"]["prefix_pair_exact"],
        ) >= 0.05,
    }
    token_names = targets + ["<eos>"]
    samples = []
    for index in range(min(100, len(eval_targets))):
        def names(row: Iterable[int]):
            return [token_names[int(token)] for token in row if int(token) <= args.target_budget]
        initial_clean, _ = clean_sequence(initial_predictions[index].tolist(), args.target_budget)
        final_clean, _ = clean_sequence(final_predictions[index].tolist(), args.target_budget)
        samples.append({
            "gold": list(eval_identities[index]),
            "unseen_exact_pair": bool(eval_unseen[index]),
            "seed_background_generation": names(initial_clean),
            "final_background_generation": names(final_clean),
            "seed_prefix_exact": initial_clean[:2] == eval_targets[index, :2].tolist(),
            "final_prefix_exact": final_clean[:2] == eval_targets[index, :2].tolist(),
        })

    summary = {
        "claim": CLAIM,
        "status": "supported" if gates["P1_prefix_pair_improves"] and gates["P2_conditional_second_improves"] else "not_supported",
        "boundary": "One shared vocabulary softmax decoded autoregressively; no pair codebook and no simultaneous two-head output.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "vocabulary": vocabulary_receipt,
            "build_pair_occurrences": len(train_states),
            "build_pair_types": len(train_pair_types),
            "heldout_pair_occurrences": len(eval_states),
            "heldout_unseen_exact_pairs": int(eval_unseen.sum()),
            "parsed_records": parsed_records,
            "measurement_dimension": final_train.shape[1],
        },
        "paired_background_effect": {
            "seed_background": initial_metrics,
            "final_background": final_metrics,
            "prefix_pair_exact_delta": final_all["prefix_pair_exact"] - initial_all["prefix_pair_exact"],
            "second_given_first_delta": (
                final_all["second_given_first_accuracy"]
                - initial_all["second_given_first_accuracy"]
            ),
            "ordered_pair_anywhere_delta": (
                final_all["ordered_pair_anywhere"] - initial_all["ordered_pair_anywhere"]
            ),
        },
        "controls": {
            "route_only": route_metrics,
            "shuffled_training_states": shuffled_train_metrics,
            "posthoc_interventions": intervention_metrics,
            "most_frequent_position_tokens": frequent_metrics,
        },
        "training_trace": {
            "seed_background": initial_trace,
            "final_background": final_trace,
            "route_only": route_trace,
            "shuffled_training_states": shuffled_trace,
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "samples.json", samples)
    checkpoint = {
        "format": "s1-autoregressive-pair-read-v1",
        "state_dict": {key: value.detach().cpu() for key, value in final_model.state_dict().items()},
        "tokens": targets,
        "feature_dim": final_train.shape[1],
        "eos": args.target_budget,
        "bos": args.target_budget + 1,
    }
    torch.save(checkpoint, out / "sequential_read.pt")
    files = [out / "summary.json", out / "samples.json", out / "sequential_read.pt"]
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
