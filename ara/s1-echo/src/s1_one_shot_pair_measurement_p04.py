#!/usr/bin/env python3
"""Measure whether one frozen TreeHeap state can emit an ordered token pair."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import spacy
import torch
from torch import nn

from s1_frequency_seeded_falling_embedding_a08 import FallingTree
from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import (
    build_eval_states,
    build_pair_states,
    build_unigram_fields,
    file_sha256,
    select_vocabulary,
    write_json,
)


class JointRead(nn.Module):
    def __init__(self, dimension: int, classes: int):
        super().__init__()
        self.linear = nn.Linear(dimension, classes)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.linear(state)


def make_embedding(states: torch.Tensor, tree: FallingTree, include_residual: bool) -> torch.Tensor:
    routes = tree.route(states.double())
    if not include_residual:
        return routes.float()
    reconstructed = routes @ tree.leaf_prototypes()
    residual = states.double() - reconstructed
    return torch.cat((routes, residual), dim=1).float()


def train_read(features: torch.Tensor, targets: torch.Tensor, classes: int, args,
               shuffle_targets: bool = False) -> Tuple[JointRead, List[dict]]:
    device = torch.device(args.device)
    features = features.to(device)
    targets = targets.to(device)
    if shuffle_targets:
        generator = torch.Generator().manual_seed(args.seed + 17)
        targets = targets[torch.randperm(len(targets), generator=generator).to(device)]
    torch.manual_seed(args.seed + (31 if shuffle_targets else features.shape[1]))
    model = JointRead(features.shape[1], classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    generator = torch.Generator().manual_seed(args.seed + 3)
    trace = []
    for step in range(args.steps + 1):
        rows = torch.randint(len(features), (min(args.batch_size, len(features)),), generator=generator).to(device)
        logits = model(features[rows])
        loss = nn.functional.cross_entropy(logits, targets[rows])
        if step == 0 or step == args.steps or step % max(1, args.steps // 8) == 0:
            trace.append({"step": step, "loss": float(loss.detach().cpu())})
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, trace


def evaluate(model: JointRead, features: torch.Tensor, targets: torch.Tensor,
             pair_classes: Sequence[Tuple[str, str]], batch_size: int, device: str) -> Dict[str, float]:
    model.eval()
    predictions = []
    top5_hits = 0
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            logits = model(features[start:start + batch_size].to(device))
            predictions.append(logits.argmax(1).cpu())
            top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices.cpu()
            top5_hits += int((top5 == targets[start:start + batch_size, None]).any(1).sum())
    prediction = torch.cat(predictions)
    exact = float((prediction == targets).float().mean())
    left = sum(pair_classes[int(p)][0] == pair_classes[int(t)][0] for p, t in zip(prediction, targets)) / len(targets)
    right = sum(pair_classes[int(p)][1] == pair_classes[int(t)][1] for p, t in zip(prediction, targets)) / len(targets)
    return {"exact_top1": exact, "exact_top5": top5_hits / len(targets),
            "left_token_accuracy": left, "right_token_accuracy": right}, prediction


def hard_leaf_codebook(train_features: torch.Tensor, train_targets: torch.Tensor,
                       eval_features: torch.Tensor, leaves: int, classes: int) -> torch.Tensor:
    train_leaf = train_features[:, :leaves].argmax(1)
    eval_leaf = eval_features[:, :leaves].argmax(1)
    table = torch.zeros(leaves, dtype=torch.long)
    global_class = int(torch.bincount(train_targets, minlength=classes).argmax())
    for leaf in range(leaves):
        rows = train_targets[train_leaf == leaf]
        table[leaf] = int(torch.bincount(rows, minlength=classes).argmax()) if len(rows) else global_class
    return table[eval_leaf]


def metrics_from_prediction(prediction, targets, pair_classes):
    exact = float((prediction == targets).float().mean())
    left = sum(pair_classes[int(p)][0] == pair_classes[int(t)][0] for p, t in zip(prediction, targets)) / len(targets)
    right = sum(pair_classes[int(p)][1] == pair_classes[int(t)][1] for p, t in zip(prediction, targets)) / len(targets)
    return {"exact_top1": exact, "left_token_accuracy": left, "right_token_accuracy": right}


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
    parser.add_argument("--pair-classes", type=int, default=256)
    parser.add_argument("--min-pair-count", type=int, default=4)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260926)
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
        args, nlp, targets, contexts
    )
    train_states, train_masses, train_identities, train_pair_types = build_pair_states(
        args, nlp, target_index, context_index, unigram, global_probability
    )
    eval_states, eval_identities, _labels, _unseen, _distances, parsed_records = build_eval_states(
        args, nlp, target_index, context_index, unigram, global_probability, train_pair_types
    )
    counts = train_states.double() * train_masses.double()[:, None]
    tree = FallingTree(train_states, counts, torch.arange(len(train_states)), args.leaves,
                       args.channel_alpha, args.beta, 0.0, "hard", args.seed_tokens, args.split_iters)
    initial_train_all = make_embedding(train_states, tree, True)
    initial_eval_all = make_embedding(eval_states, tree, True)
    tree.finish()

    candidates = [pair for pair, count in train_pair_types.most_common(args.pair_classes)
                  if count >= args.min_pair_count]
    class_index = {pair: index for index, pair in enumerate(candidates)}
    train_rows = [index for index, pair in enumerate(train_identities) if pair in class_index]
    eval_rows = [index for index, pair in enumerate(eval_identities) if pair in class_index]
    if len(eval_rows) < 100 or len(candidates) < 2:
        raise RuntimeError(f"insufficient registered evaluation rows={len(eval_rows)} classes={len(candidates)}")
    train_targets = torch.tensor([class_index[train_identities[index]] for index in train_rows])
    eval_targets = torch.tensor([class_index[eval_identities[index]] for index in eval_rows])
    train_selected = train_states[train_rows]
    eval_selected = eval_states[eval_rows]
    initial_train_full = initial_train_all[train_rows]
    initial_eval_full = initial_eval_all[eval_rows]
    train_full = make_embedding(train_selected, tree, True)
    eval_full = make_embedding(eval_selected, tree, True)
    train_route = train_full[:, :args.leaves]
    eval_route = eval_full[:, :args.leaves]

    initial_model, initial_trace = train_read(initial_train_full, train_targets, len(candidates), args)
    full_model, full_trace = train_read(train_full, train_targets, len(candidates), args)
    route_model, route_trace = train_read(train_route, train_targets, len(candidates), args)
    shuffled_model, shuffled_trace = train_read(train_full, train_targets, len(candidates), args, True)
    initial_metrics, _ = evaluate(initial_model, initial_eval_full, eval_targets, candidates,
                                  args.batch_size, args.device)
    full_metrics, full_prediction = evaluate(full_model, eval_full, eval_targets, candidates,
                                             args.batch_size, args.device)
    route_metrics, _ = evaluate(route_model, eval_route, eval_targets, candidates,
                                args.batch_size, args.device)
    shuffled_metrics, _ = evaluate(shuffled_model, eval_full, eval_targets, candidates,
                                   args.batch_size, args.device)

    majority = int(torch.bincount(train_targets, minlength=len(candidates)).argmax())
    majority_prediction = torch.full_like(eval_targets, majority)
    leaf_prediction = hard_leaf_codebook(train_full, train_targets, eval_full,
                                         args.leaves, len(candidates))
    controls = {
        "seed_background_joint_read": initial_metrics,
        "most_frequent_pair": metrics_from_prediction(majority_prediction, eval_targets, candidates),
        "hard_leaf_codebook": metrics_from_prediction(leaf_prediction, eval_targets, candidates),
        "route_only_linear": route_metrics,
        "shuffled_hidden_linear": shuffled_metrics,
    }
    samples = []
    for local_index, row in enumerate(eval_rows[:100]):
        gold = candidates[int(eval_targets[local_index])]
        predicted = candidates[int(full_prediction[local_index])]
        samples.append({"input_pair": list(eval_identities[row]), "gold": list(gold),
                        "predicted": list(predicted), "exact": gold == predicted})

    strongest_control = max(value["exact_top1"] for value in controls.values())
    gates = {
        "finite": all(math.isfinite(value) for value in full_metrics.values()),
        "eval_rows_ge_100": len(eval_rows) >= 100,
        "final_exact_top1_gt_seed_background": full_metrics["exact_top1"] > initial_metrics["exact_top1"],
        "full_exact_top1_gt_all_controls": full_metrics["exact_top1"] > strongest_control,
    }
    checkpoint = {
        "format": "s1-one-shot-pair-read-v1",
        "state_dict": {key: value.detach().cpu() for key, value in full_model.state_dict().items()},
        "pair_classes": candidates,
        "input_dimension": train_full.shape[1],
        "leaves": args.leaves,
    }
    torch.save(checkpoint, out / "joint_read.pt")
    summary = {
        "claim": "S1-PAIR-ONE-SHOT-P04-C01",
        "boundary": "One categorical measurement over an ordered-pair codebook; no autoregressive second token and no unseen-class claim.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "vocabulary": vocabulary_receipt,
            "build_pair_occurrences": len(train_states),
            "build_pair_types": len(train_pair_types),
            "registered_pair_classes": len(candidates),
            "read_train_occurrences": len(train_rows),
            "heldout_registered_occurrences": len(eval_rows),
            "heldout_total_pair_occurrences": len(eval_states),
            "parsed_records": parsed_records,
            "measurement_dimension": train_full.shape[1],
        },
        "one_shot_joint_read": full_metrics,
        "paired_background_effect": {
            "seed_background": initial_metrics,
            "final_background": full_metrics,
            "exact_top1_delta": full_metrics["exact_top1"] - initial_metrics["exact_top1"],
            "exact_top5_delta": full_metrics["exact_top5"] - initial_metrics["exact_top5"],
            "left_token_accuracy_delta": full_metrics["left_token_accuracy"] - initial_metrics["left_token_accuracy"],
            "right_token_accuracy_delta": full_metrics["right_token_accuracy"] - initial_metrics["right_token_accuracy"],
        },
        "controls": controls,
        "training_trace": {"seed_background": initial_trace, "full": full_trace,
                           "route_only": route_trace, "shuffled": shuffled_trace},
        "gates": gates,
        "claim_supported": all(gates.values()),
        "elapsed_seconds": time.time() - started,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "samples.json", samples)
    write_json(out / "pair_codebook.json", [{"class": index, "tokens": list(pair),
                                              "train_count": train_pair_types[pair]}
                                             for index, pair in enumerate(candidates)])
    files = [out / "summary.json", out / "samples.json", out / "pair_codebook.json", out / "joint_read.pt"]
    (out / "SHA256SUMS").write_text("".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
