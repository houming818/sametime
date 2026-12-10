#!/usr/bin/env python3
"""Evaluate unlabeled TreeHeap neighbors by sealed-view substitution loss."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import sentencepiece as spm
import torch

from s1_nio_progressive_bpe_treeheap_fall_b02 import (
    SOURCES, build_expansions, scan_frequency, select_targets, write_json,
)
from s1_self_supervised_treeheap_views_a01 import distributions, route_stats, scan_views
from s1_same_language_hash_echo_a01 import fit_background


EPS = 1e-9


def pairwise_js(x: torch.Tensor) -> torch.Tensor:
    a = x[:, None, :].clamp_min(EPS)
    b = x[None, :, :].clamp_min(EPS)
    m = 0.5 * (a + b)
    return 0.5 * (a * (a.log() - m.log())).sum(2) + 0.5 * (b * (b.log() - m.log())).sum(2)


def pairwise_sq_l2(x: torch.Tensor) -> torch.Tensor:
    square = (x * x).sum(1, keepdim=True)
    return (square + square.T - 2.0 * (x @ x.T)).clamp_min(0.0)


def top_indices(distance: torch.Tensor, k: int) -> torch.Tensor:
    value = distance.clone()
    value.fill_diagonal_(float("inf"))
    return value.topk(k, largest=False).indices


def substitution_metrics(candidates, target_c, candidate_ab, mass_c):
    selected = candidate_ab[candidates].clamp_min(EPS)
    losses = -(target_c[:, None, :] * selected.log()).sum(2)
    weights = mass_c / mass_c.sum().clamp_min(1.0)
    top1 = float((losses[:, 0] * weights).sum().cpu())
    best5 = float((losses[:, :5].min(1).values * weights).sum().cpu())
    best10 = float((losses[:, :10].min(1).values * weights).sum().cpu())
    first = candidates[:, 0]
    occupancy = torch.bincount(first, minlength=len(first)).float()
    return {
        "top1_nll": top1,
        "best5_nll": best5,
        "best10_nll": best10,
        "top1_hub_fraction": float((occupancy.max() / len(first)).cpu()),
        "top1_unique_fraction": float((occupancy > 0).float().mean().cpu()),
    }, losses


def neighbor_jaccard(distance_a, distance_b, k=10):
    a, b = top_indices(distance_a, k), top_indices(distance_b, k)
    values = []
    for row in range(len(a)):
        sa = set(a[row].detach().cpu().tolist())
        sb = set(b[row].detach().cpu().tolist())
        values.append(len(sa & sb) / len(sa | sb))
    return sum(values) / len(values)


def readable(surface: str) -> bool:
    value = surface.lstrip("▁")
    if len(value) < 2:
        return False
    return value.isalpha() or all("\u4e00" <= ch <= "\u9fff" for ch in value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-rows-per-source", type=int, default=20_000)
    ap.add_argument("--target-budget", type=int, default=512)
    ap.add_argument("--leaves", type=int, default=16)
    ap.add_argument("--background-steps", type=int, default=240)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--background-lr", type=float, default=0.02)
    ap.add_argument("--balance-weight", type=float, default=0.10)
    ap.add_argument("--stability-weight", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--progress-every", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=20001)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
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
    train_rows = torch.where((masses[0] > 0) & (masses[1] > 0))[0].cpu()
    eval_rows = torch.where((masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0))[0].to(args.device)
    model, background_trace, finite, conservation = fit_background(
        observations, probabilities, masses, train_rows, args)
    with torch.no_grad():
        routes = [model.route(x)[0].detach()[eval_rows] for x in observations]
        context_ab = 0.5 * (probabilities[0][eval_rows] + probabilities[1][eval_rows])
        context_ab = context_ab / context_ab.sum(1, keepdim=True)
        target_c = probabilities[2][eval_rows]
        mass_c = masses[2][eval_rows]
        route_centroid = 0.5 * (routes[0] + routes[1])

        distance_tree = pairwise_js(route_centroid)
        distance_raw = pairwise_sq_l2(context_ab.sqrt())

        centered = context_ab.sqrt() - context_ab.sqrt().mean(0, keepdim=True)
        _u, _s, v = torch.pca_lowrank(centered, q=16, center=False)
        pca16 = centered @ v[:, :16]
        distance_pca = pairwise_sq_l2(pca16)

        generator = torch.Generator(device=args.device).manual_seed(args.seed + 301)
        projection = torch.randn((context_ab.shape[1], 16), generator=generator, device=args.device) / 4.0
        random16 = context_ab.sqrt() @ projection
        distance_random = pairwise_sq_l2(random16)

        k = min(10, len(eval_rows) - 1)
        candidate_sets = {
            "treeheap16": top_indices(distance_tree, k),
            "raw_context": top_indices(distance_raw, k),
            "pca16": top_indices(distance_pca, k),
            "random_projection16": top_indices(distance_random, k),
        }
        frequency = (masses[0][eval_rows] + masses[1][eval_rows]).detach()
        order = frequency.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=args.device)
        offsets = torch.arange(1, k + 1, device=args.device)
        frequency_candidates = order[(rank[:, None] + offsets[None, :]) % len(order)]
        candidate_sets["frequency_neighbor"] = frequency_candidates
        global_order = frequency.argsort(descending=True)
        global_candidates = []
        for row in range(len(eval_rows)):
            values = global_order[global_order != row][:k]
            global_candidates.append(values)
        candidate_sets["global_frequency"] = torch.stack(global_candidates)

        results, loss_tables = {}, {}
        for name, candidates in candidate_sets.items():
            result, losses = substitution_metrics(candidates, target_c, context_ab, mass_c)
            results[name] = result
            loss_tables[name] = losses

        distance_a = pairwise_js(routes[0])
        distance_b = pairwise_js(routes[1])
        results["treeheap16"]["ab_neighbor_jaccard_at10"] = neighbor_jaccard(distance_a, distance_b, k)
        self_nll = float(((-(target_c * context_ab.clamp_min(EPS).log()).sum(1))
                          * (mass_c / mass_c.sum().clamp_min(1.0))).sum().cpu())

        pieces = [sp.id_to_piece(target_ids[int(i)]) for i in eval_rows.detach().cpu().tolist()]
        readable_rows = [i for i, piece in enumerate(pieces) if readable(piece)]
        readable_rows.sort(key=lambda i: float(mass_c[i].cpu()), reverse=True)
        samples = []
        for row in readable_rows[:12]:
            candidates = candidate_sets["treeheap16"][row, :5].detach().cpu().tolist()
            losses = loss_tables["treeheap16"][row, :5].detach().cpu().tolist()
            samples.append({"query": pieces[row],
                            "neighbors": [{"piece": pieces[j], "c_nll": loss}
                                          for j, loss in zip(candidates, losses)]})

    mechanical = {
        "exact_input_rows": bool(pass1["exact_rows"]),
        "eval_units_ge_300": len(eval_rows) >= 300,
        "finite": bool(finite and all(math.isfinite(v) for result in results.values() for v in result.values())),
        "conservation_lt_1e_6": conservation < 1e-6,
    }
    tree = results["treeheap16"]
    claims = {
        "tree_beats_frequency_by_0_05": tree["top1_nll"] + 0.05 <= results["frequency_neighbor"]["top1_nll"],
        "tree_beats_global_by_0_05": tree["top1_nll"] + 0.05 <= results["global_frequency"]["top1_nll"],
        "tree_beats_random16_by_0_02": tree["top1_nll"] + 0.02 <= results["random_projection16"]["top1_nll"],
        "tree_within_0_10_raw": tree["top1_nll"] <= results["raw_context"]["top1_nll"] + 0.10,
        "tree_best10_gain_ge_0_05": tree["best10_nll"] + 0.05 <= tree["top1_nll"],
        "tree_hub_fraction_lt_0_10": tree["top1_hub_fraction"] < 0.10,
        "tree_unique_fraction_ge_0_25": tree["top1_unique_fraction"] >= 0.25,
    }
    summary = {
        "claim": "S1-SEM-NEIGHBOR-C01", "experiment": "P-S1-SEM-NEIGHBOR-A01",
        "config": vars(args), "input": {"sources": SOURCES},
        "expansion_audit": expansion_audit, "pass1": pass1,
        "selection": selection, "view_receipt": view_receipt,
        "train_units": len(train_rows), "eval_units": len(eval_rows),
        "background_trace": background_trace, "route_stats": route_stats(route_centroid),
        "self_context_nll": self_nll, "methods": results, "samples": samples,
        "mechanical_gates": mechanical, "claim_gates": claims,
        "operational": all(mechanical.values()), "claim_supported": all(claims.values()),
        "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in (
        "operational", "claim_supported", "eval_units", "self_context_nll",
        "methods", "samples", "mechanical_gates", "claim_gates",
        "elapsed_seconds")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
