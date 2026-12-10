#!/usr/bin/env python3
"""Read token identity back from a frozen self-supervised TreeHeap route."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn

from s1_progressive_bpe_treeheap_fall_b01 import SharedTreeHeap, js_rows
from s1_nio_progressive_bpe_treeheap_fall_b02 import (
    SOURCES, build_expansions, scan_frequency, select_targets, write_json,
)
from s1_self_supervised_treeheap_views_a01 import (
    distributions, route_stats, scan_views, tree_distance, weighted_ce,
)


EPS = 1e-9


def fit_background(observations, probabilities, masses, train_rows, args):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = SharedTreeHeap(observations[0].shape[1], args.leaves, args.temperature).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.background_lr)
    rows = train_rows.to(args.device)
    trace, finite = [], True
    for step in range(args.background_steps + 1):
        decoder = model.decoder_logits.softmax(1)
        route_a, _, error_a = model.route(observations[0])
        route_b, _, error_b = model.route(observations[1])
        pred_a = (route_a @ decoder).clamp_min(EPS)
        pred_b = (route_b @ decoder).clamp_min(EPS)
        nll = 0.5 * (weighted_ce(pred_a, probabilities[1], masses[1], rows)
                     + weighted_ce(pred_b, probabilities[0], masses[0], rows))
        stability = tree_distance(route_a[rows], route_b[rows]).mean()
        mean_route = torch.cat((route_a[rows], route_b[rows]), dim=0).mean(0)
        balance = (mean_route * args.leaves - 1.0).square().mean()
        objective = nll + args.balance_weight * balance + args.stability_weight * stability
        if step in (0, args.background_steps):
            trace.append({"step": step, "objective": float(objective.detach().cpu()),
                          "nll": float(nll.detach().cpu()),
                          "tree_distance": float(stability.detach().cpu()),
                          "balance": float(balance.detach().cpu())})
        if step == args.background_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        finite = finite and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        if not finite:
            break
        optimizer.step()
    conservation = max(float(error_a.detach().cpu()), float(error_b.detach().cpu()))
    return model, trace, finite, conservation


def rank_metrics(logits, targets):
    order = logits.argsort(1, descending=True)
    matches = order.eq(targets[:, None])
    rank = matches.float().argmax(1) + 1
    return {
        "top1": float((rank <= 1).float().mean().cpu()),
        "top5": float((rank <= 5).float().mean().cpu()),
        "top10": float((rank <= 10).float().mean().cpu()),
        "mrr": float((1.0 / rank.float()).mean().cpu()),
        "mean_rank": float(rank.float().mean().cpu()),
    }


def centroid_logits(query, centroid):
    q = query[:, None, :].clamp_min(EPS)
    c = centroid[None, :, :].clamp_min(EPS)
    middle = 0.5 * (q + c)
    js = 0.5 * (q * (q.log() - middle.log())).sum(2) + 0.5 * (c * (c.log() - middle.log())).sum(2)
    return -js


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-rows-per-source", type=int, default=20_000)
    ap.add_argument("--target-budget", type=int, default=512)
    ap.add_argument("--leaves", type=int, default=16)
    ap.add_argument("--background-steps", type=int, default=240)
    ap.add_argument("--read-steps", type=int, default=600)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--background-lr", type=float, default=0.02)
    ap.add_argument("--read-lr", type=float, default=0.03)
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

    background, background_trace, background_finite, conservation = fit_background(
        observations, probabilities, masses, train_rows, args)
    with torch.no_grad():
        routes = [background.route(x)[0].detach() for x in observations]
    background_hash_before = hashlib.sha256(torch.cat(
        [p.detach().flatten().cpu() for p in background.parameters()]).numpy().tobytes()).hexdigest()
    for parameter in background.parameters():
        parameter.requires_grad_(False)

    torch.manual_seed(args.seed + 1)
    read = nn.Linear(args.leaves, len(target_ids), bias=True).to(args.device)
    optimizer = torch.optim.Adam(read.parameters(), lr=args.read_lr)
    train_targets = torch.arange(len(target_ids), device=args.device)[train_rows.to(args.device)]
    read_trace, read_finite = [], True
    for step in range(args.read_steps + 1):
        logits_a = read(routes[0][train_rows.to(args.device)])
        logits_b = read(routes[1][train_rows.to(args.device)])
        loss = 0.5 * (nn.functional.cross_entropy(logits_a, train_targets)
                      + nn.functional.cross_entropy(logits_b, train_targets))
        if step in (0, args.read_steps) or step % 100 == 0:
            read_trace.append({"step": step, "cross_entropy": float(loss.detach().cpu())})
        if step == args.read_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        read_finite = read_finite and all(p.grad is None or torch.isfinite(p.grad).all() for p in read.parameters())
        if not read_finite:
            break
        optimizer.step()

    background_hash_after = hashlib.sha256(torch.cat(
        [p.detach().flatten().cpu() for p in background.parameters()]).numpy().tobytes()).hexdigest()
    targets = eval_rows
    with torch.no_grad():
        linear_logits = read(routes[2][eval_rows])
        linear = rank_metrics(linear_logits, targets)
        centroid = 0.5 * (routes[0] + routes[1])
        codebook_logits = centroid_logits(routes[2][eval_rows], centroid)
        codebook = rank_metrics(codebook_logits, targets)
        generator = torch.Generator(device=args.device).manual_seed(args.seed + 2)
        shuffled_rows = eval_rows[torch.randperm(len(eval_rows), generator=generator, device=args.device)]
        shuffled = rank_metrics(read(routes[2][shuffled_rows]), targets)
        hard_train = centroid.argmax(1)
        hard_eval = routes[2][eval_rows].argmax(1)
        hard_match = float((hard_train[eval_rows] == hard_eval).float().mean().cpu())
        hard_ceiling = float(hard_train[eval_rows].unique().numel() / len(eval_rows))
        stats = route_stats(centroid[eval_rows])
        pieces = [sp.id_to_piece(i) for i in target_ids]
        examples = []
        wanted = ("bank", "push", "pull", "apple", "make")
        for wanted_piece in wanted:
            candidates = [i for i, piece in enumerate(pieces) if piece.lstrip("▁").lower() == wanted_piece]
            if not candidates or candidates[0] not in set(eval_rows.detach().cpu().tolist()):
                continue
            row = candidates[0]
            top = read(routes[2][row:row + 1]).topk(5).indices[0].detach().cpu().tolist()
            examples.append({"input": pieces[row], "top5": [pieces[i] for i in top],
                             "exact": top[0] == row})

    mechanical = {
        "exact_input_rows": bool(pass1["exact_rows"]),
        "eval_units_ge_300": len(eval_rows) >= 300,
        "background_conservation_lt_1e_6": conservation < 1e-6,
        "finite": bool(background_finite and read_finite),
        "read_ce_decreases": read_trace[-1]["cross_entropy"] < read_trace[0]["cross_entropy"],
        "background_frozen": background_hash_before == background_hash_after,
    }
    claims = {
        "linear_top1_ge_0_80": linear["top1"] >= 0.80,
        "linear_top5_ge_0_95": linear["top5"] >= 0.95,
        "codebook_top1_ge_0_50": codebook["top1"] >= 0.50,
        "codebook_top10_ge_0_90": codebook["top10"] >= 0.90,
        "shuffled_linear_top1_le_0_05": shuffled["top1"] <= 0.05,
        "hard_leaf_ceiling_le_0_05": hard_ceiling <= 0.05,
    }
    summary = {
        "claim": "S1-HASH-ECHO-APP-C01", "experiment": "P-S1-HASH-ECHO-APP-A01",
        "config": vars(args), "input": {"sources": SOURCES},
        "expansion_audit": expansion_audit, "pass1": pass1,
        "selection": selection, "view_receipt": view_receipt,
        "train_units": len(train_rows), "eval_units": len(eval_rows),
        "background_trace": background_trace, "read_trace": read_trace,
        "linear_read": linear, "centroid_codebook": codebook,
        "shuffled_control": shuffled,
        "hard_leaf": {"same_leaf_rate": hard_match, "identity_ceiling": hard_ceiling},
        "route_stats": stats, "examples": examples,
        "mechanical_gates": mechanical, "claim_gates": claims,
        "operational": all(mechanical.values()), "claim_supported": all(claims.values()),
        "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in (
        "operational", "claim_supported", "eval_units", "linear_read",
        "centroid_codebook", "shuffled_control", "hard_leaf", "route_stats",
        "examples", "mechanical_gates", "claim_gates", "elapsed_seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
