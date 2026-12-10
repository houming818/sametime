#!/usr/bin/env python3
"""Frequency-seeded online TreeHeap embedding night build."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sentencepiece as spm
import torch

from s1_nio_progressive_bpe_treeheap_fall_b02 import SOURCES, build_expansions, write_json
from s1_recursive_nonlinear_read_a04_r1 import sha256_file, tensor_hash
from s1_self_supervised_treeheap_views_a01 import distributions, scan_views


EPS = 1e-12
CANDIDATES = {
    "hard-u8": {"update": "hard", "beta": 8.0, "balance": 0.0},
    "soft-u8": {"update": "soft", "beta": 8.0, "balance": 0.0},
    "soft-b25": {"update": "soft", "beta": 8.0, "balance": 0.25},
    "soft-b50-t16": {"update": "soft", "beta": 16.0, "balance": 0.50},
}
ORDERS = ("descending", "random", "ascending")


def js(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.clamp_min(EPS)
    b = b.clamp_min(EPS)
    m = 0.5 * (a + b)
    return 0.5 * (a * (a.log() - m.log())).sum(-1) + 0.5 * (b * (b.log() - m.log())).sum(-1)


class FallingTree:
    def __init__(self, probabilities, counts, order, leaves, alpha, beta, balance,
                 update, seed_tokens, split_iters):
        self.p = probabilities.double()
        self.counts = counts.double()
        self.order = order.long()
        self.leaves = leaves
        self.nodes = 2 * leaves - 1
        self.first_leaf = leaves - 1
        self.alpha = alpha
        self.beta = beta
        self.balance = balance
        self.update_mode = update
        self.stats = torch.full((self.nodes, self.p.shape[1]), alpha, dtype=torch.float64)
        self.mass = torch.zeros(self.nodes, dtype=torch.float64)
        self.seed_count = min(max(seed_tokens, 2 * leaves), len(order))
        self.seed = order[:self.seed_count]
        self._initialize(0, self.seed, split_iters)
        self.initial_seed_routes = self.route(self.p[self.seed])
        self.initial_root = self.prototype(0).clone()

    def prototype(self, node):
        return self.stats[node] / self.stats[node].sum().clamp_min(EPS)

    def _initialize(self, node, members, split_iters):
        self.stats[node] += self.counts[members].sum(0)
        self.mass[node] += len(members)
        if node >= self.first_leaf:
            return
        if len(members) < 2:
            left_members = right_members = members
        else:
            pa = self.p[members[0]]
            far = js(self.p[members], pa.expand_as(self.p[members])).argmax()
            qa, qb = pa.clone(), self.p[members[far]].clone()
            assignment = torch.zeros(len(members), dtype=torch.bool)
            for _ in range(split_iters):
                da, db = js(self.p[members], qa.expand_as(self.p[members])), js(
                    self.p[members], qb.expand_as(self.p[members]))
                assignment = db < da
                if assignment.all() or (~assignment).all():
                    assignment = torch.arange(len(members)) % 2 == 1
                left_members, right_members = members[~assignment], members[assignment]
                qa = self.counts[left_members].sum(0)
                qb = self.counts[right_members].sum(0)
                qa = qa / qa.sum().clamp_min(EPS)
                qb = qb / qb.sum().clamp_min(EPS)
        self._initialize(2 * node + 1, left_members, split_iters)
        self._initialize(2 * node + 2, right_members, split_iters)

    def branch_probability(self, p, node):
        left, right = 2 * node + 1, 2 * node + 2
        dl, dr = js(p, self.prototype(left)), js(p, self.prototype(right))
        logits = torch.stack((-self.beta * dl, -self.beta * dr))
        if self.balance:
            logits -= self.balance * torch.log1p(torch.stack((self.mass[left], self.mass[right])))
        return logits.softmax(0)

    def insert(self, token):
        p, c = self.p[token], self.counts[token]
        self.stats[0] += c
        self.mass[0] += 1.0
        frontier = [(0, 1.0)]
        while frontier:
            node, route_mass = frontier.pop()
            if node >= self.first_leaf:
                continue
            probs = self.branch_probability(p, node)
            if self.update_mode == "hard":
                choice = int(probs.argmax())
                probs = torch.nn.functional.one_hot(torch.tensor(choice), 2).double()
            for child_index in range(2):
                child_mass = route_mass * float(probs[child_index])
                if child_mass <= 1e-10:
                    continue
                child = 2 * node + 1 + child_index
                self.stats[child] += child_mass * c
                self.mass[child] += child_mass
                frontier.append((child, child_mass))

    def finish(self):
        for token in self.order[self.seed_count:]:
            self.insert(int(token))

    def route(self, probabilities):
        output = torch.zeros((len(probabilities), self.leaves), dtype=torch.float64)
        for row, p in enumerate(probabilities):
            frontier = [(0, 1.0)]
            while frontier:
                node, mass = frontier.pop()
                if node >= self.first_leaf:
                    output[row, node - self.first_leaf] += mass
                    continue
                probs = self.branch_probability(p, node)
                frontier.append((2 * node + 1, mass * float(probs[0])))
                frontier.append((2 * node + 2, mass * float(probs[1])))
        return output

    def leaf_prototypes(self):
        return torch.stack([self.prototype(i) for i in range(self.first_leaf, self.nodes)])


def ordered_indices(frequency, mode, seed):
    if mode == "descending":
        return frequency.argsort(descending=True)
    if mode == "ascending":
        return frequency.argsort(descending=False)
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(len(frequency), generator=generator)


def evaluate_arm(p_a, p_b, p_c, counts, frequency, config, order_name, leaves, seed, args):
    order = ordered_indices(frequency, order_name, seed)
    tree = FallingTree(p_a, counts, order, leaves, args.alpha, config["beta"],
                       config["balance"], config["update"], args.seed_tokens,
                       args.split_iters)
    tree.finish()
    route_a, route_b = tree.route(p_a), tree.route(p_b)
    route = 0.5 * (route_a + route_b)
    prediction = (route @ tree.leaf_prototypes()).clamp_min(EPS)
    prediction /= prediction.sum(1, keepdim=True)
    nll_c = -(p_c * prediction.log()).sum(1).mean()
    route_js = js(route_a, route_b).mean()
    hard = route.argmax(1)
    occupancy = torch.bincount(hard, minlength=leaves).double()
    used = occupancy[occupancy > 0]
    entropy = -(used / used.sum() * (used / used.sum()).log()).sum() / math.log(leaves)
    final_seed_routes = tree.route(p_a[tree.seed])
    seed_drift = js(tree.initial_seed_routes, final_seed_routes).mean()
    root_drift = js(tree.initial_root, tree.prototype(0))
    return {
        "sealed_c_nll": float(nll_c), "ab_route_js": float(route_js),
        "seed_route_drift": float(seed_drift), "root_js_drift": float(root_drift),
        "leaf_used": int((occupancy > 0).sum()), "leaf_utilization": float((occupancy > 0).double().mean()),
        "occupancy_entropy": float(entropy), "seed_count": tree.seed_count,
        "root_mass": float(tree.mass[0]), "finite": bool(torch.isfinite(prediction).all()),
    }


def toy_data(seed, tokens=256, vocab=48, classes=8):
    g = torch.Generator().manual_seed(seed)
    base = torch.full((classes, vocab), 0.05, dtype=torch.float64)
    block = vocab // classes
    for k in range(classes):
        base[k, k * block:(k + 1) * block] += 1.0
    base /= base.sum(1, keepdim=True)
    labels = torch.arange(tokens) % classes
    frequency = (20000 / (torch.arange(tokens).double() + 1.0) ** 0.9).clamp_min(20).round()
    p = base[labels]
    noise = torch.rand((tokens, vocab), generator=g, dtype=torch.float64) * 0.02
    p = (p + noise); p /= p.sum(1, keepdim=True)
    counts = p * frequency[:, None]
    return p, counts, frequency, labels


def run_toy(args):
    p, counts, frequency, labels = toy_data(args.seed)
    results = {}
    for leaves in (16, 32):
        for name, config in CANDIDATES.items():
            for order in ORDERS:
                metrics = evaluate_arm(p, p, p, counts, frequency, config, order, leaves, args.seed, args)
                tree_order = ordered_indices(frequency, order, args.seed)
                tree = FallingTree(p, counts, tree_order, leaves, args.alpha, config["beta"],
                                   config["balance"], config["update"], args.seed_tokens, args.split_iters)
                tree.finish(); hard = tree.route(p).argmax(1)
                correct = 0
                for leaf in range(leaves):
                    rows = torch.where(hard == leaf)[0]
                    if len(rows): correct += int(torch.bincount(labels[rows], minlength=8).max())
                metrics["cluster_purity"] = correct / len(labels)
                results[f"l{leaves}_{name}_{order}"] = metrics
    return {"mode": "toy", "results": results}


def run_real(args):
    with open(args.target_ids_json, "r", encoding="utf-8") as handle:
        target_ids = [int(x) for x in json.load(handle)["target_ids"]]
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, _audit = build_expansions(sp)
    counts_raw, receipt = scan_views(SimpleNamespace(
        max_rows_per_source=args.max_rows_per_source, window=args.window),
        sp, stages, expansions, target_ids)
    observations, probabilities, masses = [], [], []
    for value in counts_raw:
        observation, probability, mass = distributions(value, args.alpha, "cpu")
        observations.append(observation); probabilities.append(probability.double()); masses.append(mass.double())
    active = (masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0)
    rows = torch.where(active)[0]
    p_a, p_b, p_c = [value[rows] for value in probabilities]
    count_a = counts_raw[0][rows][:, rows].double() + args.alpha
    p_a = p_a[:, rows]; p_a /= p_a.sum(1, keepdim=True)
    p_b = p_b[:, rows]; p_b /= p_b.sum(1, keepdim=True)
    p_c = p_c[:, rows]; p_c /= p_c.sum(1, keepdim=True)
    frequency = masses[0][rows]
    results = {}
    leaves_values = [int(x) for x in args.leaves.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    for leaves in leaves_values:
        for name, config in CANDIDATES.items():
            for order in ORDERS:
                arm_seeds = seeds if order == "random" else seeds[:1]
                for seed in arm_seeds:
                    key = f"l{leaves}_{name}_{order}_s{seed}"
                    results[key] = evaluate_arm(p_a, p_b, p_c, count_a, frequency,
                                                config, order, leaves, seed, args)
                    print(json.dumps({"arm": key, **results[key]}), flush=True)
    return {"mode": "real", "rows": len(rows), "view_receipt": receipt,
            "target_ids_sha256": hashlib.sha256(json.dumps(
                [target_ids[int(i)] for i in rows], separators=(",", ":")).encode()).hexdigest(),
            "results": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("toy", "real"), required=True)
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--target-ids-json")
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-rows-per-source", type=int, default=500_000)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed-tokens", type=int, default=64)
    ap.add_argument("--split-iters", type=int, default=4)
    ap.add_argument("--leaves", default="16,32,64")
    ap.add_argument("--seeds", default="21001,21002,21003")
    ap.add_argument("--seed", type=int, default=21001)
    args = ap.parse_args()
    started = time.time()
    evidence = Path(args.evidence_dir); evidence.mkdir(parents=True, exist_ok=True)
    result = run_toy(args) if args.mode == "toy" else run_real(args)
    result.update({"config": vars(args), "candidates": CANDIDATES,
                   "orders": ORDERS, "elapsed_seconds": time.time() - started,
                   "source_sha256": sha256_file(Path(__file__).resolve())})
    result["operational"] = all(x["finite"] for x in result["results"].values())
    write_json(evidence / "summary.json", result)
    print(json.dumps({"operational": result["operational"], "arms": len(result["results"]),
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
