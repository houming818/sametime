#!/usr/bin/env python3
"""Depth-conditioned routing schedule for the A08 online falling field."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import sentencepiece as spm
import torch

from s1_frequency_seeded_falling_embedding_a08 import (
    EPS,
    FallingTree,
    js,
    ordered_indices,
)
from s1_nio_progressive_bpe_treeheap_fall_b02 import build_expansions, write_json
from s1_recursive_nonlinear_read_a04_r1 import sha256_file
from s1_self_supervised_treeheap_views_a01 import distributions, scan_views


SCHEDULES = {
    "uniform-u8": {"beta0": 8.0, "beta1": 8.0, "balance0": 0.0, "balance1": 0.0},
    "mild-c4f12": {"beta0": 4.0, "beta1": 12.0, "balance0": 0.5, "balance1": 0.0},
    "strong-c2f16": {"beta0": 2.0, "beta1": 16.0, "balance0": 1.0, "balance1": 0.0},
    "reverse-c16f2": {"beta0": 16.0, "beta1": 2.0, "balance0": 0.0, "balance1": 1.0},
}


class DepthScheduledTree(FallingTree):
    def __init__(self, *args, schedule, **kwargs):
        self.schedule = schedule
        super().__init__(*args, **kwargs)

    def depth_parameters(self, node):
        depth = int(math.floor(math.log2(node + 1)))
        internal_levels = max(1, int(math.log2(self.leaves)))
        t = depth / max(1, internal_levels - 1)
        beta0, beta1 = self.schedule["beta0"], self.schedule["beta1"]
        beta = beta0 * ((beta1 / beta0) ** t)
        balance = (1.0 - t) * self.schedule["balance0"] + t * self.schedule["balance1"]
        return beta, balance

    def branch_probability(self, p, node):
        left, right = 2 * node + 1, 2 * node + 2
        dl, dr = js(p, self.prototype(left)), js(p, self.prototype(right))
        beta, balance = self.depth_parameters(node)
        logits = torch.stack((-beta * dl, -beta * dr))
        if balance:
            logits -= balance * torch.log1p(torch.stack((self.mass[left], self.mass[right])))
        return logits.softmax(0)

    def imbalance_by_depth(self):
        output = []
        for depth in range(int(math.log2(self.leaves))):
            values = []
            start, stop = 2**depth - 1, 2 ** (depth + 1) - 1
            for node in range(start, stop):
                left, right = 2 * node + 1, 2 * node + 2
                total = self.mass[left] + self.mass[right]
                if total > 0:
                    values.append(float((self.mass[left] - self.mass[right]).abs() / total))
            output.append(sum(values) / len(values) if values else 0.0)
        return output


def evaluate(p_a, p_b, p_c, counts, frequency, schedule, order_name, leaves, seed, args):
    order = ordered_indices(frequency, order_name, seed)
    tree = DepthScheduledTree(
        p_a,
        counts,
        order,
        leaves,
        args.alpha,
        1.0,
        0.0,
        "hard",
        args.seed_tokens,
        args.split_iters,
        schedule=schedule,
    )
    tree.finish()
    route_a, route_b = tree.route(p_a), tree.route(p_b)
    route = 0.5 * (route_a + route_b)
    prediction = (route @ tree.leaf_prototypes()).clamp_min(EPS)
    prediction /= prediction.sum(1, keepdim=True)
    occupancy = torch.bincount(route.argmax(1), minlength=leaves).double()
    used = occupancy[occupancy > 0]
    entropy = -(used / used.sum() * (used / used.sum()).log()).sum() / math.log(leaves)
    final_seed_routes = tree.route(p_a[tree.seed])
    return {
        "sealed_c_nll": float(-(p_c * prediction.log()).sum(1).mean()),
        "ab_route_js": float(js(route_a, route_b).mean()),
        "seed_route_drift": float(js(tree.initial_seed_routes, final_seed_routes).mean()),
        "leaf_used": int((occupancy > 0).sum()),
        "leaf_utilization": float((occupancy > 0).double().mean()),
        "occupancy_entropy": float(entropy),
        "imbalance_by_depth": tree.imbalance_by_depth(),
        "finite": bool(torch.isfinite(prediction).all()),
    }


def run(args):
    with open(args.target_ids_json, "r", encoding="utf-8") as handle:
        target_ids = [int(x) for x in json.load(handle)["target_ids"]]
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, _ = build_expansions(sp)
    counts_raw, receipt = scan_views(
        SimpleNamespace(max_rows_per_source=args.max_rows_per_source, window=args.window),
        sp,
        stages,
        expansions,
        target_ids,
    )
    probabilities, masses = [], []
    for value in counts_raw:
        _, probability, mass = distributions(value, args.alpha, "cpu")
        probabilities.append(probability.double())
        masses.append(mass.double())
    active = (masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0)
    rows = torch.where(active)[0]
    p_a, p_b, p_c = [value[rows][:, rows] for value in probabilities]
    for value in (p_a, p_b, p_c):
        value /= value.sum(1, keepdim=True)
    count_a = counts_raw[0][rows][:, rows].double() + args.alpha
    frequency = masses[0][rows]
    results = {}
    seeds = [int(x) for x in args.seeds.split(",")]
    for leaves in [int(x) for x in args.leaves.split(",")]:
        for name, schedule in SCHEDULES.items():
            for order_name in ("descending", "random"):
                arm_seeds = seeds if order_name == "random" else seeds[:1]
                for seed in arm_seeds:
                    key = f"l{leaves}_{name}_{order_name}_s{seed}"
                    results[key] = evaluate(
                        p_a, p_b, p_c, count_a, frequency, schedule, order_name, leaves, seed, args
                    )
                    print(json.dumps({"arm": key, **results[key]}), flush=True)
    return {
        "rows": len(rows),
        "view_receipt": receipt,
        "target_ids_sha256": hashlib.sha256(
            json.dumps([target_ids[int(i)] for i in rows], separators=(",", ":")).encode()
        ).hexdigest(),
        "results": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--target-ids-json", required=True)
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-rows-per-source", type=int, default=20_000)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed-tokens", type=int, default=64)
    ap.add_argument("--split-iters", type=int, default=4)
    ap.add_argument("--leaves", default="16")
    ap.add_argument("--seeds", default="21001")
    args = ap.parse_args()
    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    result = run(args)
    result.update({
        "config": vars(args),
        "schedules": SCHEDULES,
        "elapsed_seconds": time.time() - started,
        "source_sha256": sha256_file(Path(__file__).resolve()),
    })
    result["operational"] = all(value["finite"] for value in result["results"].values())
    write_json(evidence / "summary.json", result)
    print(json.dumps({
        "operational": result["operational"],
        "arms": len(result["results"]),
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
