#!/usr/bin/env python3
"""Compress two-token history with shared TreeHeap routes and predict token three."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn.functional as F

from s1_frequency_seeded_falling_embedding_a08 import FallingTree
from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, write_json
from s1_single_token_conditional_recursion_p06 import (
    BackoffModel,
    build_counts,
    collect_documents,
    collect_events,
    select_vocabulary,
)


CLAIM = "S1-TREEHEAP-ROUTE-TRIGRAM-P07-C01"


def context_profiles(documents, token_index, context_budget, window, alpha):
    frequency = Counter(token for document in documents for token in document)
    contexts = [token for token, _count in frequency.most_common(context_budget)]
    context_index = {token: index for index, token in enumerate(contexts)}
    counts = np.zeros((len(token_index), len(contexts)), dtype=np.float64)
    token_frequency = np.zeros(len(token_index), dtype=np.float64)
    for document in documents:
        for position, token in enumerate(document):
            row = token_index.get(token)
            if row is None:
                continue
            token_frequency[row] += 1.0
            lo = max(0, position - window)
            hi = min(len(document), position + window + 1)
            for offset in range(lo, hi):
                if offset == position:
                    continue
                column = context_index.get(document[offset])
                if column is not None:
                    counts[row, column] += 1.0
    weighted = counts + alpha
    probabilities = weighted / weighted.sum(1, keepdims=True)
    return torch.from_numpy(probabilities), torch.from_numpy(weighted), token_frequency, contexts


def build_tree(probabilities, weighted_counts, frequency, args):
    order = torch.from_numpy(np.argsort(-frequency).copy()).long()
    tree = FallingTree(
        probabilities, weighted_counts, order, args.leaves, args.channel_alpha,
        args.beta, 0.0, "hard", args.seed_tokens, args.split_iters,
    )
    tree.finish()
    return tree, tree.route(probabilities).float()


def routes_at_depth(leaf_routes: torch.Tensor, depth: int) -> torch.Tensor:
    leaves = leaf_routes.shape[1]
    groups = 2 ** depth
    if leaves % groups:
        raise ValueError(f"leaves={leaves} incompatible with depth={depth}")
    return leaf_routes.reshape(len(leaf_routes), groups, leaves // groups).sum(2)


def event_tensors(events, device):
    value = torch.tensor(events, dtype=torch.long, device=device)
    return value[:, 0], value[:, 1], value[:, 2]


def build_field(routes, events, vocab, device, batch_size):
    routes = routes.to(device)
    width = routes.shape[1]
    field_by_token = torch.zeros((vocab, width * width), dtype=torch.float32, device=device)
    a, b, c = event_tensors(events, device)
    for start in range(0, len(events), batch_size):
        stop = min(len(events), start + batch_size)
        pair = torch.einsum(
            "bi,bj->bij", routes[a[start:stop]], routes[b[start:stop]],
        ).reshape(stop - start, -1)
        field_by_token.index_add_(0, c[start:stop], pair)
    return field_by_token.T.contiguous()


def bigram_matrix(model: BackoffModel, tau2: float, device):
    values = np.stack([model.vector2(token, tau2) for token in range(model.vocab)])
    return torch.from_numpy(values).to(device=device, dtype=torch.float32)


def route_gold_components(routes, field, events, bigram, device, batch_size):
    """Compute tau-independent gold probabilities once for development tuning."""
    routes = routes.to(device)
    mass = field.sum(1)
    a, b, c = event_tensors(events, device)
    raw_gold = []
    backoff_gold = []
    effective_mass = []
    for start in range(0, len(events), batch_size):
        stop = min(len(events), start + batch_size)
        pair = torch.einsum(
            "bi,bj->bij", routes[a[start:stop]], routes[b[start:stop]],
        ).reshape(stop - start, -1)
        denominator = (pair @ mass).clamp_min(1e-12)
        gold_columns = field[:, c[start:stop]].T
        raw_gold.append(((pair * gold_columns).sum(1) / denominator).cpu())
        backoff_gold.append(bigram[b[start:stop], c[start:stop]].cpu())
        effective_mass.append(denominator.cpu())
    return tuple(torch.cat(parts).numpy() for parts in (
        raw_gold, backoff_gold, effective_mass,
    ))


def route_losses(routes, field, events, bigram, tau, device, batch_size, return_predictions=False):
    routes = routes.to(device)
    mass = field.sum(1)
    a, b, c = event_tensors(events, device)
    losses = []
    predictions = []
    for start in range(0, len(events), batch_size):
        stop = min(len(events), start + batch_size)
        pair = torch.einsum(
            "bi,bj->bij", routes[a[start:stop]], routes[b[start:stop]],
        ).reshape(stop - start, -1)
        denominator = (pair @ mass).clamp_min(1e-12)
        raw = (pair @ field) / denominator[:, None]
        weight = denominator / (denominator + tau)
        probability = weight[:, None] * raw + (1.0 - weight[:, None]) * bigram[b[start:stop]]
        gold = probability.gather(1, c[start:stop, None]).squeeze(1).clamp_min(1e-30)
        losses.append(-gold.log().cpu())
        if return_predictions:
            predictions.append(probability.argmax(1).cpu())
    loss = torch.cat(losses).numpy()
    prediction = torch.cat(predictions).numpy() if predictions else None
    return loss, prediction


def tune_route(routes, field, dev_events, dev_unseen, bigram, grid, args):
    raw_gold, backoff_gold, effective_mass = route_gold_components(
        routes, field, dev_events, bigram, args.device, args.batch_size,
    )
    rows = []
    for tau in grid:
        weight = effective_mass / (effective_mass + tau)
        gold = weight * raw_gold + (1.0 - weight) * backoff_gold
        losses = -np.log(np.maximum(gold, 1e-30))
        score = float(losses[dev_unseen].mean()) if dev_unseen.any() else float(losses.mean())
        rows.append({"tau": tau, "unseen_nll": score, "overall_nll": float(losses.mean())})
    best = min(rows, key=lambda row: row["unseen_nll"])
    return float(best["tau"]), rows


def metric_block(losses, predictions, events, mask):
    if not mask.any():
        return {"events": 0}
    gold = np.asarray([event[2] for event in events], dtype=np.int64)
    return {
        "events": int(mask.sum()),
        "nll": float(losses[mask].mean()),
        "top1": float((predictions[mask] == gold[mask]).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--train-records", type=int, default=3000)
    parser.add_argument("--dev-records", type=int, default=300)
    parser.add_argument("--test-records", type=int, default=300)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--context-budget", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=3)
    parser.add_argument("--max-train-events", type=int, default=200000)
    parser.add_argument("--max-dev-events", type=int, default=50000)
    parser.add_argument("--max-test-events", type=int, default=50000)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--depths", default="2,3,4,5")
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--profile-alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--ngram-alpha", type=float, default=0.1)
    parser.add_argument("--tau2", type=float, default=100.0)
    parser.add_argument("--tau3", type=float, default=100.0)
    parser.add_argument("--tau-grid", default="0.1,0.3,1,3,10,30,100,300,1000")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    nlp = spacy.load(args.spacy_model)
    documents, split_receipts = collect_documents(args, nlp)
    vocabulary, token_index, frequency = select_vocabulary(documents["train"], args.vocab_size)
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    train_events, _ = collect_events(documents["train"], token_index, args.max_train_events)
    dev_events, _ = collect_events(documents["dev"], token_index, args.max_dev_events)
    test_events, _ = collect_events(documents["test"], token_index, args.max_test_events)
    if len(test_events) < 1000:
        raise RuntimeError(f"insufficient test events={len(test_events)}")
    probabilities, weighted_counts, token_frequency, contexts = context_profiles(
        documents["train"], token_index, args.context_budget, args.context_window,
        args.profile_alpha,
    )
    tree, leaf_routes = build_tree(probabilities, weighted_counts, token_frequency, args)
    backoff = BackoffModel(counts, args.ngram_alpha)
    bigram = bigram_matrix(backoff, args.tau2, args.device)
    dev_unseen = np.asarray([
        counts["trigram"][(a, b, c)] == 0 for a, b, c in dev_events
    ], dtype=bool)
    test_unseen = np.asarray([
        counts["trigram"][(a, b, c)] == 0 for a, b, c in test_events
    ], dtype=bool)
    grid = [float(value) for value in args.tau_grid.split(",")]

    arms = {}
    route_cache = {}
    for depth in [int(value) for value in args.depths.split(",")]:
        name = f"soft_d{depth}"
        routes = routes_at_depth(leaf_routes, depth)
        field = build_field(routes, train_events, len(vocabulary), args.device, args.batch_size)
        tau, tuning = tune_route(routes, field, dev_events, dev_unseen, bigram, grid, args)
        arms[name] = {"tau": tau, "tuning": tuning, "field": field}
        route_cache[name] = routes

    hard_routes = F.one_hot(leaf_routes.argmax(1), args.leaves).float()
    hard_field = build_field(hard_routes, train_events, len(vocabulary), args.device, args.batch_size)
    hard_tau, hard_tuning = tune_route(
        hard_routes, hard_field, dev_events, dev_unseen, bigram, grid, args,
    )
    arms["hard_leaf"] = {"tau": hard_tau, "tuning": hard_tuning, "field": hard_field}
    route_cache["hard_leaf"] = hard_routes

    soft_names = [name for name in arms if name.startswith("soft_")]
    selected = min(
        soft_names,
        key=lambda name: min(row["unseen_nll"] for row in arms[name]["tuning"]),
    )
    generator = torch.Generator().manual_seed(args.seed + 101)
    selected_routes = route_cache[selected]
    random_routes = selected_routes[torch.randperm(len(selected_routes), generator=generator)]
    random_field = build_field(random_routes, train_events, len(vocabulary), args.device, args.batch_size)
    random_tau, random_tuning = tune_route(
        random_routes, random_field, dev_events, dev_unseen, bigram, grid, args,
    )
    arms["random_route"] = {"tau": random_tau, "tuning": random_tuning, "field": random_field}
    route_cache["random_route"] = random_routes
    results = {}
    predictions = {}
    for name, row in arms.items():
        losses, prediction = route_losses(
            route_cache[name], row["field"], test_events, bigram, row["tau"],
            args.device, args.batch_size, True,
        )
        predictions[name] = prediction
        results[name] = {
            "tau": row["tau"],
            "overall": metric_block(losses, prediction, test_events, np.ones(len(test_events), dtype=bool)),
            "unseen_exact": metric_block(losses, prediction, test_events, test_unseen),
            "seen_exact": metric_block(losses, prediction, test_events, ~test_unseen),
            "dev_tuning": row["tuning"],
        }

    bigram_losses = np.asarray([
        -math.log(max(backoff.p2(b, c, args.tau2), 1e-300)) for _a, b, c in test_events
    ])
    trigram_losses = np.asarray([
        -math.log(max(backoff.p3(a, b, c, args.tau2, args.tau3), 1e-300))
        for a, b, c in test_events
    ])
    bigram_predictions = np.asarray([
        int(backoff.vector2(b, args.tau2).argmax()) for _a, b, _c in test_events
    ])
    exact_predictions = np.asarray([
        int(backoff.vector3(a, b, args.tau2, args.tau3).argmax()) for a, b, _c in test_events
    ])
    rulers = {
        "bigram": {
            "overall": metric_block(bigram_losses, bigram_predictions, test_events, np.ones(len(test_events), dtype=bool)),
            "unseen_exact": metric_block(bigram_losses, bigram_predictions, test_events, test_unseen),
        },
        "exact_trigram": {
            "overall": metric_block(trigram_losses, exact_predictions, test_events, np.ones(len(test_events), dtype=bool)),
            "unseen_exact": metric_block(trigram_losses, exact_predictions, test_events, test_unseen),
        },
    }
    chosen = results[selected]
    chosen_unseen = chosen["unseen_exact"]
    bigram_unseen = rulers["bigram"]["unseen_exact"]
    exact_unseen = rulers["exact_trigram"]["unseen_exact"]
    random_unseen = results["random_route"]["unseen_exact"]
    gates = {
        "P0_contract": bool(
            int(test_unseen.sum()) >= 1000
            and all(math.isfinite(row["overall"]["nll"]) for row in results.values())
        ),
        "P1_unseen_beats_bigram_ge_0_01": bigram_unseen["nll"] - chosen_unseen["nll"] >= 0.01,
        "P2_unseen_beats_exact_trigram_ge_0_01": exact_unseen["nll"] - chosen_unseen["nll"] >= 0.01,
        "P3_unseen_beats_random_ge_0_01": random_unseen["nll"] - chosen_unseen["nll"] >= 0.01,
        "P4_overall_within_0_05_of_bigram": chosen["overall"]["nll"] - rulers["bigram"]["overall"]["nll"] <= 0.05,
        "P5_unseen_top1_not_lower": chosen_unseen["top1"] >= bigram_unseen["top1"],
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "boundary": "Shared TreeHeap route compression of sequential token traces; no pair token and no Decoder.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": split_receipts,
            "vocabulary_size": len(vocabulary),
            "context_size": len(contexts),
            "train_events": len(train_events),
            "dev_events": len(dev_events),
            "test_events": len(test_events),
            "test_unseen_exact": int(test_unseen.sum()),
            "tree_root_mass": float(tree.mass[0]),
            "leaf_utilization": float((leaf_routes.argmax(1).bincount(minlength=args.leaves) > 0).float().mean()),
        },
        "selected_soft_arm": selected,
        "results": results,
        "rulers": rulers,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "vocabulary.json", {"tokens": vocabulary, "contexts": contexts})
    files = [output / "summary.json", output / "vocabulary.json"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps({
        "status": summary["status"], "selected": selected, "gates": gates,
        "selected_result": results[selected], "rulers": rulers,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
