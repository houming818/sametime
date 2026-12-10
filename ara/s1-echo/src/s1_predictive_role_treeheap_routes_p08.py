#!/usr/bin/env python3
"""Compare predictive-role and ordinary-context TreeHeap routes on unseen trigrams."""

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

from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, surface_tokens, write_json
from s1_single_token_conditional_recursion_p06 import (
    BackoffModel,
    build_counts,
    collect_events,
    select_vocabulary,
)
from s1_treeheap_route_trigram_generalization_p07 import (
    bigram_matrix,
    build_field,
    build_tree,
    context_profiles,
    metric_block,
    route_losses,
    routes_at_depth,
    tune_route,
)


CLAIM = "S1-PREDICTIVE-ROLE-ROUTES-P08-C01"


def collect_sealed_documents(args, tokenizer):
    limits = {"train": args.train_records, "dev": args.dev_records, "test": args.test_records}
    documents = {name: [] for name in limits}
    identities = {name: [] for name in limits}
    with open(args.corpus, "r", encoding="utf-8", errors="replace") as handle:
        for line_index, line in enumerate(handle):
            if line_index < args.start_line:
                continue
            residue = (line_index + args.split_shift) % args.split_mod
            split = "test" if residue == 0 else "dev" if residue == 1 else "train"
            if len(documents[split]) >= limits[split]:
                if all(len(documents[name]) >= limits[name] for name in limits):
                    break
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            tokens = surface_tokens(tokenizer.make_doc(text[:args.max_chars]))
            if tokens:
                documents[split].append(tokens)
                identities[split].append(line_index)
    if any(len(documents[name]) < limits[name] for name in limits):
        raise RuntimeError({name: len(documents[name]) for name in limits})
    receipts = {}
    for name, rows in identities.items():
        payload = json.dumps(rows, separators=(",", ":")).encode("ascii")
        receipts[name] = {
            "documents": len(rows),
            "first_source_line": min(rows),
            "last_source_line": max(rows),
            "source_line_sha256": hashlib.sha256(payload).hexdigest(),
            "tokens": sum(len(row) for row in documents[name]),
        }
    return documents, receipts


def predictive_role_profiles(events, vocab, alpha):
    role_a = np.full((vocab, vocab), alpha, dtype=np.float64)
    role_b = np.full((vocab, vocab), alpha, dtype=np.float64)
    exposure = np.zeros(vocab, dtype=np.float64)
    for a, b, c in events:
        role_a[a, c] += 1.0
        role_b[b, c] += 1.0
        exposure[a] += 1.0
        exposure[b] += 1.0
    p_a = role_a / role_a.sum(1, keepdims=True)
    p_b = role_b / role_b.sum(1, keepdims=True)
    probabilities = 0.5 * np.concatenate((p_a, p_b), axis=1)
    row_mass = role_a.sum(1) + role_b.sum(1)
    weighted = probabilities * row_mass[:, None]
    return torch.from_numpy(probabilities), torch.from_numpy(weighted), exposure


def fit_family(name, leaf_routes, train_events, dev_events, dev_unseen, bigram, grid, args):
    arms = {}
    for depth in [int(value) for value in args.depths.split(",")]:
        routes = routes_at_depth(leaf_routes, depth)
        field = build_field(routes, train_events, args.vocab_size, args.device, args.batch_size)
        tau, tuning = tune_route(routes, field, dev_events, dev_unseen, bigram, grid, args)
        arms[f"{name}_d{depth}"] = {
            "depth": depth, "routes": routes, "field": field, "tau": tau,
            "tuning": tuning,
        }
    return arms


def select_arm(arms):
    return min(
        arms,
        key=lambda name: min(row["unseen_nll"] for row in arms[name]["tuning"]),
    )


def evaluate_arm(row, test_events, test_unseen, bigram, args):
    losses, predictions = route_losses(
        row["routes"], row["field"], test_events, bigram, row["tau"],
        args.device, args.batch_size, True,
    )
    all_mask = np.ones(len(test_events), dtype=bool)
    return {
        "depth": row["depth"],
        "tau": row["tau"],
        "overall": metric_block(losses, predictions, test_events, all_mask),
        "unseen_exact": metric_block(losses, predictions, test_events, test_unseen),
        "seen_exact": metric_block(losses, predictions, test_events, ~test_unseen),
        "dev_tuning": row["tuning"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--start-line", type=int, default=100000)
    parser.add_argument("--split-shift", type=int, default=7)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=3000)
    parser.add_argument("--dev-records", type=int, default=300)
    parser.add_argument("--test-records", type=int, default=300)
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
    parser.add_argument("--tau-grid", default="1,3,10,30,100,300,1000,3000,10000")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    documents, receipts = collect_sealed_documents(args, spacy.load(args.spacy_model))
    vocabulary, token_index, frequency = select_vocabulary(documents["train"], args.vocab_size)
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    train_events, _ = collect_events(documents["train"], token_index, args.max_train_events)
    dev_events, _ = collect_events(documents["dev"], token_index, args.max_dev_events)
    test_events, _ = collect_events(documents["test"], token_index, args.max_test_events)
    if len(dev_events) < 1000 or len(test_events) < 1000:
        raise RuntimeError(f"insufficient events dev={len(dev_events)} test={len(test_events)}")
    backoff = BackoffModel(counts, args.ngram_alpha)
    bigram = bigram_matrix(backoff, args.tau2, args.device)
    dev_unseen = np.asarray([counts["trigram"][(a, b, c)] == 0 for a, b, c in dev_events])
    test_unseen = np.asarray([counts["trigram"][(a, b, c)] == 0 for a, b, c in test_events])
    grid = [float(value) for value in args.tau_grid.split(",")]

    context_p, context_w, context_frequency, contexts = context_profiles(
        documents["train"], token_index, args.context_budget, args.context_window,
        args.profile_alpha,
    )
    context_tree, context_leaf = build_tree(context_p, context_w, context_frequency, args)
    role_p, role_w, role_frequency = predictive_role_profiles(
        train_events, len(vocabulary), args.profile_alpha,
    )
    role_tree, role_leaf = build_tree(role_p, role_w, role_frequency, args)
    context_arms = fit_family(
        "context", context_leaf, train_events, dev_events, dev_unseen, bigram, grid, args,
    )
    role_arms = fit_family(
        "role", role_leaf, train_events, dev_events, dev_unseen, bigram, grid, args,
    )
    selected_context = select_arm(context_arms)
    selected_role = select_arm(role_arms)

    selected_routes = role_arms[selected_role]["routes"]
    generator = torch.Generator().manual_seed(args.seed + 101)
    random_routes = selected_routes[torch.randperm(len(selected_routes), generator=generator)]
    random_field = build_field(
        random_routes, train_events, len(vocabulary), args.device, args.batch_size,
    )
    random_tau, random_tuning = tune_route(
        random_routes, random_field, dev_events, dev_unseen, bigram, grid, args,
    )
    random_arm = {
        "depth": role_arms[selected_role]["depth"], "routes": random_routes,
        "field": random_field, "tau": random_tau, "tuning": random_tuning,
    }

    results = {
        "predictive_role": evaluate_arm(role_arms[selected_role], test_events, test_unseen, bigram, args),
        "context_profile": evaluate_arm(context_arms[selected_context], test_events, test_unseen, bigram, args),
        "random_route": evaluate_arm(random_arm, test_events, test_unseen, bigram, args),
    }
    bigram_losses = np.asarray([
        -math.log(max(backoff.p2(b, c, args.tau2), 1e-300)) for _a, b, c in test_events
    ])
    bigram_predictions = np.asarray([
        int(backoff.vector2(b, args.tau2).argmax()) for _a, b, _c in test_events
    ])
    bigram_result = {
        "overall": metric_block(
            bigram_losses, bigram_predictions, test_events, np.ones(len(test_events), dtype=bool),
        ),
        "unseen_exact": metric_block(
            bigram_losses, bigram_predictions, test_events, test_unseen,
        ),
    }
    role = results["predictive_role"]
    unseen = role["unseen_exact"]
    gates = {
        "P0_contract": bool(
            int(test_unseen.sum()) >= 1000
            and len({row["source_line_sha256"] for row in receipts.values()}) == 3
            and all(math.isfinite(row["overall"]["nll"]) for row in results.values())
        ),
        "P1_role_beats_bigram_ge_0_01": bigram_result["unseen_exact"]["nll"] - unseen["nll"] >= 0.01,
        "P2_role_beats_random_ge_0_01": results["random_route"]["unseen_exact"]["nll"] - unseen["nll"] >= 0.01,
        "P3_role_beats_context_ge_0_01": results["context_profile"]["unseen_exact"]["nll"] - unseen["nll"] >= 0.01,
        "P4_overall_within_0_05_of_bigram": role["overall"]["nll"] - bigram_result["overall"]["nll"] <= 0.05,
        "P5_unseen_top1_not_lower": unseen["top1"] >= bigram_result["unseen_exact"]["top1"],
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "boundary": "Training-only predictive-role TreeHeap installation; no pair token or Decoder.",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": receipts,
            "vocabulary_size": len(vocabulary),
            "context_size": len(contexts),
            "train_events": len(train_events),
            "dev_events": len(dev_events),
            "test_events": len(test_events),
            "test_unseen_exact": int(test_unseen.sum()),
            "context_leaf_utilization": float((context_leaf.argmax(1).bincount(minlength=args.leaves) > 0).float().mean()),
            "role_leaf_utilization": float((role_leaf.argmax(1).bincount(minlength=args.leaves) > 0).float().mean()),
            "context_root_mass": float(context_tree.mass[0]),
            "role_root_mass": float(role_tree.mass[0]),
        },
        "selected": {"predictive_role": selected_role, "context_profile": selected_context},
        "results": results,
        "bigram_ruler": bigram_result,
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
        "status": summary["status"], "selected": summary["selected"],
        "gates": gates, "results": results, "bigram_ruler": bigram_result,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
