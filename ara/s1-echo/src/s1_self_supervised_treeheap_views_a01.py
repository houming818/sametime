#!/usr/bin/env python3
"""Test independent corpus views as an unlabeled TreeHeap optimization signal."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import sentencepiece as spm
import torch

from s1_progressive_bpe_treeheap_fall_b01 import SharedTreeHeap, js_rows
from s1_nio_progressive_bpe_treeheap_fall_b02 import (
    SOURCES,
    STAGE_NAMES,
    PairAccumulator,
    build_expansions,
    expand,
    iter_source,
    scan_frequency,
    select_targets,
    sha256_file,
    tensor_sha256,
    write_json,
)


EPS = 1e-9
VIEW_NAMES = ("A", "B", "C")


def scan_views(args, sp, stages, expansions, target_ids) -> Tuple[List[torch.Tensor], dict]:
    size = len(target_ids)
    row_map = np.full(sp.vocab_size(), -1, dtype=np.int32)
    row_map[np.asarray(target_ids)] = np.arange(size, dtype=np.int32)
    row_stage = stages[np.asarray(target_ids)]
    accumulators = [PairAccumulator(size) for _ in VIEW_NAMES]
    records = [0, 0, 0]
    texts = [0, 0, 0]
    source_rows: Dict[str, int] = {}
    stage_pairs = np.zeros((3, 5), dtype=np.uint64)
    started = time.time()

    for source_index, (name, path) in enumerate(SOURCES.items()):
        row_count = 0
        for line_index, record_texts in iter_source(name, path, args.max_rows_per_source):
            row_count += 1
            view = (line_index * 17 + source_index * 37) % 3
            records[view] += 1
            texts[view] += len(record_texts)
            for text in record_texts:
                full_ids = sp.encode(text, out_type=int)
                for stage in range(5):
                    sequence = expand(full_ids, expansions[stage])
                    if len(sequence) < 2:
                        continue
                    mapped = row_map[np.asarray(sequence, dtype=np.int32)]
                    for distance in range(1, args.window + 1):
                        if distance >= len(mapped):
                            break
                        for centers, contexts in ((mapped[:-distance], mapped[distance:]),
                                                  (mapped[distance:], mapped[:-distance])):
                            valid = (centers >= 0) & (contexts >= 0)
                            if not np.any(valid):
                                continue
                            center_rows = centers[valid]
                            context_rows = contexts[valid]
                            valid_stage = row_stage[center_rows] == stage
                            if np.any(valid_stage):
                                center_rows = center_rows[valid_stage]
                                context_rows = context_rows[valid_stage]
                                flat = center_rows.astype(np.int64) * size + context_rows
                                accumulators[view].add(flat, False)
                                stage_pairs[view, stage] += len(flat)
        source_rows[name] = row_count

    counts = []
    for accumulator in accumulators:
        train, _unused = accumulator.finish()
        counts.append(torch.from_numpy(train.astype(np.int64, copy=False)))
    receipt = {
        "source_rows": source_rows,
        "view_records": dict(zip(VIEW_NAMES, records)),
        "view_texts": dict(zip(VIEW_NAMES, texts)),
        "view_pairs": {name: int(count.sum()) for name, count in zip(VIEW_NAMES, counts)},
        "stage_pairs": {
            name: {stage: int(stage_pairs[v, s]) for s, stage in enumerate(STAGE_NAMES)}
            for v, name in enumerate(VIEW_NAMES)
        },
        "elapsed_seconds": time.time() - started,
    }
    return counts, receipt


def distributions(counts: torch.Tensor, alpha: float, device: str):
    mass = counts.sum(1).to(device=device, dtype=torch.float32)
    data = counts.to(device=device, dtype=torch.float32) + alpha
    probability = data / data.sum(1, keepdim=True)
    return probability.sqrt(), probability, mass


def tree_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    leaves = a.shape[1]
    depth = int(math.log2(leaves))
    total = torch.zeros(a.shape[0], device=a.device)
    for level in range(1, depth + 1):
        width = 2 ** level
        block = leaves // width
        mass_a = a.reshape(len(a), width, block).sum(2)
        mass_b = b.reshape(len(b), width, block).sum(2)
        total += (mass_a - mass_b).abs().sum(1)
    return total / (2.0 * depth)


def weighted_ce(prediction, target, mass, rows):
    per_row = -(target[rows] * prediction[rows].clamp_min(EPS).log()).sum(1)
    weights = mass[rows]
    return (per_row * weights).sum() / weights.sum().clamp_min(1.0)


def route_stats(route: torch.Tensor) -> dict:
    leaves = route.shape[1]
    hard = route.argmax(1)
    occupancy = torch.bincount(hard, minlength=leaves).float()
    used = occupancy[occupancy > 0]
    p = used / used.sum()
    return {
        "leaf_used": int((occupancy > 0).sum()),
        "leaf_utilization": float((occupancy > 0).float().mean().cpu()),
        "largest_leaf_fraction": float((occupancy.max() / occupancy.sum()).cpu()),
        "occupancy_entropy": float((-(p * p.log()).sum() / math.log(leaves)).cpu()) if len(used) > 1 else 0.0,
    }


def train_arm(name, mode, observations, probabilities, masses, train_active, eval_common, args) -> dict:
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = SharedTreeHeap(observations[0].shape[1], args.leaves, args.temperature).to(args.device)
    initial_hash = hashlib.sha256(torch.cat([p.detach().flatten().cpu() for p in model.parameters()]).numpy().tobytes()).hexdigest()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_rows = train_active.to(args.device)
    eval_rows = eval_common.to(args.device)
    trace, finite = [], True

    for step in range(args.steps + 1):
        routes, conservation = [], torch.zeros((), device=args.device)
        predictions = []
        decoder = model.decoder_logits.softmax(1)
        for observation in observations[:2]:
            route, _levels, error = model.route(observation)
            routes.append(route)
            predictions.append((route @ decoder).clamp_min(EPS))
            conservation = torch.maximum(conservation, error)
        if mode == "own":
            nll = 0.5 * (weighted_ce(predictions[0], probabilities[0], masses[0], train_rows)
                         + weighted_ce(predictions[1], probabilities[1], masses[1], train_rows))
        else:
            nll = 0.5 * (weighted_ce(predictions[0], probabilities[1], masses[1], train_rows)
                         + weighted_ce(predictions[1], probabilities[0], masses[0], train_rows))
        stability = tree_distance(routes[0][train_rows], routes[1][train_rows]).mean()
        mean_route = torch.cat((routes[0][train_rows], routes[1][train_rows]), dim=0).mean(0)
        balance = (mean_route * args.leaves - 1.0).square().mean()
        objective = nll + args.balance_weight * balance
        if mode == "stable":
            objective = objective + args.stability_weight * stability
        if step == 0 or step == args.steps or step % args.trace_every == 0:
            trace.append({"step": step, "objective": float(objective.detach().cpu()),
                          "nll": float(nll.detach().cpu()),
                          "tree_distance": float(stability.detach().cpu()),
                          "balance": float(balance.detach().cpu()),
                          "conservation": float(conservation.detach().cpu())})
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        finite = finite and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        if not finite:
            break
        optimizer.step()

    with torch.no_grad():
        decoder = model.decoder_logits.softmax(1)
        routes = [model.route(observation)[0] for observation in observations]
        predictions = [(route @ decoder).clamp_min(EPS) for route in routes]
        c_nll = 0.5 * (weighted_ce(predictions[0], probabilities[2], masses[2], eval_rows)
                       + weighted_ce(predictions[1], probabilities[2], masses[2], eval_rows))
        c_self_nll = weighted_ce(predictions[2], probabilities[2], masses[2], eval_rows)
        ab_tree = tree_distance(routes[0][eval_rows], routes[1][eval_rows]).mean()
        ac_tree = tree_distance(routes[0][eval_rows], routes[2][eval_rows]).mean()
        bc_tree = tree_distance(routes[1][eval_rows], routes[2][eval_rows]).mean()
        ab_js = js_rows(routes[0][eval_rows], routes[1][eval_rows]).mean()
        ac_js = js_rows(routes[0][eval_rows], routes[2][eval_rows]).mean()
        bc_js = js_rows(routes[1][eval_rows], routes[2][eval_rows]).mean()
        generator = torch.Generator(device=args.device).manual_seed(args.seed + 91)
        permutation = torch.randperm(len(train_rows), generator=generator, device=args.device)
        if mode == "own":
            train_nll = 0.5 * (weighted_ce(predictions[0], probabilities[0], masses[0], train_rows)
                               + weighted_ce(predictions[1], probabilities[1], masses[1], train_rows))
        else:
            train_nll = 0.5 * (weighted_ce(predictions[0], probabilities[1], masses[1], train_rows)
                               + weighted_ce(predictions[1], probabilities[0], masses[0], train_rows))
        shuffled_target = probabilities[1][train_rows][permutation]
        shuffled_mass = masses[1][train_rows][permutation]
        shuffled_per_row = -(shuffled_target * predictions[0][train_rows].log()).sum(1)
        shuffled = (shuffled_per_row * shuffled_mass).sum() / shuffled_mass.sum().clamp_min(1.0)
        stats = route_stats(0.5 * (routes[0][eval_rows] + routes[1][eval_rows]))
        audit = {
            "train_nll": float(train_nll.cpu()),
            "sealed_c_nll": float(c_nll.cpu()),
            "sealed_c_self_route_nll": float(c_self_nll.cpu()),
            "shuffled_cross_nll": float(shuffled.cpu()),
            "ab_tree_distance": float(ab_tree.cpu()),
            "mean_to_c_tree_distance": float((0.5 * (ac_tree + bc_tree)).cpu()),
            "ab_js": float(ab_js.cpu()),
            "mean_to_c_js": float((0.5 * (ac_js + bc_js)).cpu()),
            "conservation_max_abs": max(float(model.route(x)[2].cpu()) for x in observations),
            **stats,
        }
    return {"name": name, "mode": mode, "initial_hash": initial_hash,
            "trace": trace, "final": audit, "finite": bool(finite)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--max-rows-per-source", type=int, default=20_000)
    parser.add_argument("--target-budget", type=int, default=512)
    parser.add_argument("--leaves", type=int, default=16)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--trace-every", type=int, default=40)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--balance-weight", type=float, default=0.10)
    parser.add_argument("--stability-weight", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--progress-every", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, expansion_audit = build_expansions(sp)
    frequency, pass1 = scan_frequency(args, sp, expansions, evidence)
    target_ids, parents, selection = select_targets(frequency, stages, expansions, args.target_budget)
    counts, view_receipt = scan_views(args, sp, stages, expansions, target_ids)
    observations, probabilities, masses = [], [], []
    for count in counts:
        observation, probability, mass = distributions(count, args.alpha, args.device)
        observations.append(observation)
        probabilities.append(probability)
        masses.append(mass)
    train_active = torch.where((masses[0] > 0) & (masses[1] > 0))[0].cpu()
    common = torch.where((masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0))[0].cpu()
    arms = {
        "own_view": train_arm("own_view", "own", observations, probabilities, masses, train_active, common, args),
        "cross_predict": train_arm("cross_predict", "cross", observations, probabilities, masses, train_active, common, args),
        "cross_stable": train_arm("cross_stable", "stable", observations, probabilities, masses, train_active, common, args),
    }
    own, cross, stable = arms["own_view"], arms["cross_predict"], arms["cross_stable"]
    mechanical = {
        "exact_source_rows": all(value == args.max_rows_per_source for value in view_receipt["source_rows"].values()),
        "all_views_nonempty": all(value > 0 for value in view_receipt["view_pairs"].values()),
        "all_stage_views_nonempty": all(value > 0 for values in view_receipt["stage_pairs"].values() for value in values.values()),
        "common_units_ge_300": len(common) >= 300,
        "finite": all(arm["finite"] for arm in arms.values()),
        "conservation_lt_1e_6": max(arm["final"]["conservation_max_abs"] for arm in arms.values()) < 1e-6,
        "each_objective_decreases": all(arm["trace"][-1]["objective"] < arm["trace"][0]["objective"] for arm in arms.values()),
        "same_initialization": len({arm["initial_hash"] for arm in arms.values()}) == 1,
    }
    claims = {
        "cross_c_nll_below_own": cross["final"]["sealed_c_nll"] < own["final"]["sealed_c_nll"],
        "stable_c_nll_within_0_05_cross": stable["final"]["sealed_c_nll"] <= cross["final"]["sealed_c_nll"] + 0.05,
        "stable_tree_distance_beats_cross_by_0_02": stable["final"]["ab_tree_distance"] + 0.02 <= cross["final"]["ab_tree_distance"],
        "stable_unshuffled_beats_shuffled": stable["final"]["train_nll"] < stable["final"]["shuffled_cross_nll"],
        "stable_leaf_utilization_ge_0_75": stable["final"]["leaf_utilization"] >= 0.75,
        "stable_largest_leaf_le_0_20": stable["final"]["largest_leaf_fraction"] <= 0.20,
    }
    summary = {
        "claim": "S1-SELF-VIEW-C01",
        "experiment": "P-S1-SELF-VIEW-A01",
        "config": vars(args),
        "input": {"tokenizer_sha256": sha256_file(args.spm_model), "sources": SOURCES},
        "expansion_audit": expansion_audit,
        "pass1": pass1,
        "selection": selection,
        "view_receipt": view_receipt,
        "train_active_units": len(train_active),
        "common_active_units": len(common),
        "count_sha256": dict(zip(VIEW_NAMES, [tensor_sha256(x) for x in counts])),
        "arms": arms,
        "mechanical_gates": mechanical,
        "claim_gates": claims,
        "operational": all(mechanical.values()),
        "claim_supported": all(claims.values()),
        "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    write_json(evidence / "view_receipt.json", view_receipt)
    write_json(evidence / "selection.json", {**selection, "target_ids": target_ids,
                                               "parent_links": {str(k): v for k, v in parents.items()}})
    print(json.dumps({"operational": summary["operational"],
                      "claim_supported": summary["claim_supported"],
                      "common_active_units": len(common),
                      "claim_gates": claims,
                      "final": {name: arm["final"] for name, arm in arms.items()},
                      "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
