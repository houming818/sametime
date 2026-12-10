#!/usr/bin/env python3
"""Train full, bounded, and activation-scaled READ arms from one baseline."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn.functional as F

from s1_activation_scaled_read_response_p10 import ResidualReadModel
from s1_block_parameter_search_p09 import PredictionModel, evaluate, event_arrays
from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, write_json
from s1_predictive_role_treeheap_routes_p08 import collect_sealed_documents, predictive_role_profiles
from s1_single_token_conditional_recursion_p06 import BackoffModel, build_counts, collect_events, select_vocabulary
from s1_treeheap_route_trigram_generalization_p07 import bigram_matrix, build_field, build_tree, routes_at_depth, tune_route


CLAIM = "S1-ACTIVATION-SCALED-READ-TRAINING-P11-C01"


def make_model(name, routes, field, bigram, tau, activation_count):
    if name == "full_read":
        return PredictionModel(routes, field, bigram, tau, False, False, True)
    if name == "bounded_read":
        return ResidualReadModel(routes, field, bigram, tau, activation_count, 1.0, 1.0, 0.1)
    if name == "activation_scaled_read":
        return ResidualReadModel(routes, field, bigram, tau, activation_count, 1000.0, 0.05, 0.1)
    raise ValueError(name)


def train_arm(name, routes, field, bigram, tau, activation_count, train_events, batches,
              dev_events, dev_unseen, test_events, test_unseen, args):
    torch.manual_seed(args.seed)
    model = make_model(name, routes, field, bigram, tau, activation_count).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    a, b, c = event_arrays(train_events)
    initial = evaluate(model, dev_events, dev_unseen, args.device, args.batch_size)
    best_nll = initial["unseen_exact"]["nll"]
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    trace = [{"step": 0, "dev": initial}]
    finite = True
    for step, rows in enumerate(batches, 1):
        model.train()
        ta = torch.from_numpy(a[rows]).to(args.device)
        tb = torch.from_numpy(b[rows]).to(args.device)
        tc = torch.from_numpy(c[rows]).to(args.device)
        optimizer.zero_grad(set_to_none=True)
        log_probability = model(ta, tb)
        loss = F.nll_loss(log_probability, tc)
        if not torch.isfinite(loss):
            finite = False
            break
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        if not torch.isfinite(gradient_norm):
            finite = False
            break
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            dev = evaluate(model, dev_events, dev_unseen, args.device, args.batch_size)
            trace.append({
                "step": step, "train_nll": float(loss.detach().cpu()),
                "gradient_norm": float(gradient_norm.detach().cpu()), "dev": dev,
            })
            if dev["unseen_exact"]["nll"] < best_nll:
                best_nll = dev["unseen_exact"]["nll"]
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    test = evaluate(model, test_events, test_unseen, args.device, args.batch_size)
    return {
        "finite": finite,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "best_step": best_step,
        "best_dev_unseen_nll": best_nll,
        "test": test,
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--start-line", type=int, default=400000)
    parser.add_argument("--split-shift", type=int, default=9)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=3000)
    parser.add_argument("--dev-records", type=int, default=300)
    parser.add_argument("--test-records", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-train-events", type=int, default=200000)
    parser.add_argument("--max-dev-events", type=int, default=50000)
    parser.add_argument("--max-test-events", type=int, default=50000)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--route-depth", type=int, default=5)
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--profile-alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--ngram-alpha", type=float, default=0.1)
    parser.add_argument("--tau2", type=float, default=100.0)
    parser.add_argument("--tau-grid", default="100,300,1000,3000,10000")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    output = Path(args.evidence_dir); output.mkdir(parents=True, exist_ok=True)
    documents, receipts = collect_sealed_documents(args, spacy.load(args.spacy_model))
    vocabulary, token_index, _ = select_vocabulary(documents["train"], args.vocab_size)
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    train_events, _ = collect_events(documents["train"], token_index, args.max_train_events)
    dev_events, _ = collect_events(documents["dev"], token_index, args.max_dev_events)
    test_events, _ = collect_events(documents["test"], token_index, args.max_test_events)
    dev_unseen = np.asarray([counts["trigram"][(a,b,c)] == 0 for a,b,c in dev_events])
    test_unseen = np.asarray([counts["trigram"][(a,b,c)] == 0 for a,b,c in test_events])
    if int(test_unseen.sum()) < 1000:
        raise RuntimeError(f"insufficient unseen test events={int(test_unseen.sum())}")
    probabilities, weighted, exposure = predictive_role_profiles(train_events, len(vocabulary), args.profile_alpha)
    _tree, leaf_routes = build_tree(probabilities, weighted, exposure, args)
    routes = routes_at_depth(leaf_routes, args.route_depth).to(args.device)
    field = build_field(routes.cpu(), train_events, len(vocabulary), args.device, args.batch_size)
    backoff = BackoffModel(counts, args.ngram_alpha)
    bigram = bigram_matrix(backoff, args.tau2, args.device)
    tau, tau_tuning = tune_route(
        routes.cpu(), field, dev_events, dev_unseen, bigram,
        [float(value) for value in args.tau_grid.split(",")], args,
    )
    activation_count = torch.from_numpy(counts["unigram"].astype(np.float32)).to(args.device)
    baseline_model = PredictionModel(routes, field, bigram, tau, False, False, False).to(args.device)
    baseline_dev = evaluate(baseline_model, dev_events, dev_unseen, args.device, args.batch_size)
    baseline_test = evaluate(baseline_model, test_events, test_unseen, args.device, args.batch_size)
    rng = np.random.default_rng(args.seed + 91)
    batches = rng.integers(0, len(train_events), size=(args.steps, args.train_batch_size))
    results = {}
    for name in ("full_read", "bounded_read", "activation_scaled_read"):
        results[name] = train_arm(
            name, routes, field, bigram, tau, activation_count, train_events, batches,
            dev_events, dev_unseen, test_events, test_unseen, args,
        )
        results[name]["unseen_gain_vs_baseline"] = (
            baseline_test["unseen_exact"]["nll"] - results[name]["test"]["unseen_exact"]["nll"]
        )
        results[name]["overall_delta_vs_baseline"] = (
            results[name]["test"]["overall"]["nll"] - baseline_test["overall"]["nll"]
        )
    scaled = results["activation_scaled_read"]
    bounded = results["bounded_read"]
    gates = {
        "P0_contract": bool(
            all(row["finite"] for row in results.values())
            and all(abs(row["trace"][0]["dev"]["unseen_exact"]["nll"] - baseline_dev["unseen_exact"]["nll"]) <= 1e-6 for row in results.values())
        ),
        "P1_scaled_selects_after_step0": scaled["best_step"] > 0,
        "P2_scaled_unseen_gain_ge_0_01": scaled["unseen_gain_vs_baseline"] >= 0.01,
        "P3_scaled_beats_bounded_ge_0_005": bounded["test"]["unseen_exact"]["nll"] - scaled["test"]["unseen_exact"]["nll"] >= 0.005,
        "P4_scaled_overall_within_0_05": scaled["overall_delta_vs_baseline"] <= 0.05,
    }
    summary = {
        "claim": CLAIM,
        "status": "supported" if all(gates.values()) else "not_supported",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": receipts,
            "vocabulary_size": len(vocabulary),
            "train_events": len(train_events),
            "dev_events": len(dev_events),
            "test_events": len(test_events),
            "test_unseen_exact": int(test_unseen.sum()),
        },
        "selected_tau": tau,
        "tau_tuning": tau_tuning,
        "baseline": {"dev": baseline_dev, "test": baseline_test},
        "results": results,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "vocabulary.json", {"tokens": vocabulary})
    files = [output / "summary.json", output / "vocabulary.json"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps({
        "status": summary["status"], "baseline_test": baseline_test,
        "results": {name: {
            "best_step": row["best_step"], "gain": row["unseen_gain_vs_baseline"],
            "overall_delta": row["overall_delta_vs_baseline"], "test": row["test"],
        } for name, row in results.items()},
        "gates": gates, "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
