#!/usr/bin/env python3
"""A18 Bayesian READ loss backpropagated into a soft TreeHeap router."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import torch

from s1_multiresolution_bayesian_read_a16 import extract_examples
from s1_probability_residual_tree_mc_a11 import (
    export_embedding_checkpoint,
    nll_for_assignment,
    route,
    utilization_entropy,
)
from s1_trainable_router_gate_a17 import normalize_rows, sha256, soft_leaf_mass


EPS = 1e-12


def soft_field(
    x: torch.Tensor,
    token_probability: torch.Tensor,
    token_weight: torch.Tensor,
    axes: torch.Tensor,
    thresholds: torch.Tensor,
    depth: int,
    temperature: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    membership = soft_leaf_mass(x, axes, thresholds, depth, temperature)
    weighted = membership * token_weight[:, None]
    prototype = weighted.T @ token_probability
    prototype = normalize_rows(prototype / weighted.sum(dim=0)[:, None].clamp_min(EPS))
    probability = normalize_rows(membership @ prototype)
    leaf_mass = weighted.sum(dim=0)
    leaf_prior = leaf_mass / leaf_mass.sum().clamp_min(EPS)
    balance = (leaf_prior * (leaf_prior.clamp_min(EPS) * leaf_prior.numel()).log()).sum()
    return probability, {
        "membership": membership,
        "leaf_prior": leaf_prior,
        "balance": balance,
    }


def bayesian_read_nll(
    probability: torch.Tensor,
    log_prior: torch.Tensor,
    targets: torch.Tensor,
    contexts: torch.Tensor,
) -> torch.Tensor:
    valid = contexts >= 0
    safe = contexts.clamp_min(0)
    selected = probability.clamp_min(EPS).log()[:, safe]
    selected = selected * valid.unsqueeze(0)
    score = log_prior.unsqueeze(0) + selected.sum(dim=2).transpose(0, 1)
    return torch.nn.functional.cross_entropy(score, targets)


@torch.no_grad()
def evaluate_soft(
    probability: torch.Tensor,
    log_prior: torch.Tensor,
    targets: torch.Tensor,
    contexts: torch.Tensor,
    batch: int,
) -> float:
    total = 0.0
    count = 0
    for start in range(0, len(targets), batch):
        end = min(start + batch, len(targets))
        loss = bayesian_read_nll(
            probability, log_prior, targets[start:end], contexts[start:end]
        )
        total += float(loss) * (end - start)
        count += end - start
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--counts", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--spm-model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start-train-line", type=int, default=1200000)
    parser.add_argument("--scan-train-lines", type=int, default=50000)
    parser.add_argument("--examples", type=int, default=20000)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--balance-weight", type=float, default=0.001)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(args.checkpoint)
    counts_path = Path(args.counts)
    source = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    counts = torch.load(counts_path, map_location="cpu", weights_only=False)
    target_ids = [int(v) for v in source["target_ids"]]
    context_ids = [int(v) for v in source["context_ids"]]
    train_targets, train_contexts, data_meta = extract_examples(
        Path(args.data), Path(args.spm_model), target_ids, context_ids,
        args.start_train_line, args.scan_train_lines, args.examples, args.window,
    )
    train_targets = train_targets.to(device)
    train_contexts = train_contexts.to(device)

    fit_counts = counts["train"].to(device=device, dtype=torch.float64)
    sealed_counts = counts["test"].to(device=device, dtype=torch.float64)
    x = source["token_context_sqrt_probability"].to(device=device, dtype=torch.float64)
    token_probability = normalize_rows(x.square())
    token_weight = fit_counts.sum(dim=1).clamp_min(1.0)
    prior = token_weight + 1.0
    log_prior = (prior / prior.sum()).log()
    depth = int(source["depth"])
    axes = torch.nn.Parameter(source["axes"].to(device=device, dtype=torch.float64).clone())
    thresholds = torch.nn.Parameter(source["thresholds"].to(device=device, dtype=torch.float64).clone())
    initial_axes = axes.detach().clone()
    initial_thresholds = thresholds.detach().clone()
    initial_assignment, _ = route(x, initial_axes, initial_thresholds, depth)

    with torch.no_grad():
        initial_probability, initial_detail = soft_field(
            x, token_probability, token_weight, axes, thresholds, depth, args.temperature
        )
        initial_read_nll = evaluate_soft(
            initial_probability, log_prior, train_targets, train_contexts, args.batch
        )

    optimizer = torch.optim.AdamW([axes, thresholds], lr=args.lr, weight_decay=0.0)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    permutation = torch.randperm(len(train_targets), generator=generator).to(device)
    cursor = 0
    trace = []
    first_gradient_norm = None
    all_finite = True
    for step in range(args.steps):
        if cursor + args.batch > len(permutation):
            permutation = torch.randperm(len(train_targets), generator=generator).to(device)
            cursor = 0
        ids = permutation[cursor : cursor + args.batch]
        cursor += args.batch
        optimizer.zero_grad(set_to_none=True)
        probability, detail = soft_field(
            x, token_probability, token_weight, axes, thresholds, depth, args.temperature
        )
        read_loss = bayesian_read_nll(
            probability, log_prior, train_targets[ids], train_contexts[ids]
        )
        loss = read_loss + args.balance_weight * detail["balance"]
        loss.backward()
        gradient_norm = math.sqrt(
            sum(float(p.grad.square().sum().detach().cpu()) for p in (axes, thresholds))
        )
        if first_gradient_norm is None:
            first_gradient_norm = gradient_norm
        optimizer.step()
        with torch.no_grad():
            axes[:] = axes / axes.norm(dim=1, keepdim=True).clamp_min(EPS)
        all_finite = all_finite and math.isfinite(float(loss)) and math.isfinite(gradient_norm)
        if step == 0 or (step + 1) % 20 == 0:
            row = {
                "step": step + 1,
                "loss": float(loss.detach().cpu()),
                "read_nll": float(read_loss.detach().cpu()),
                "balance": float(detail["balance"].detach().cpu()),
                "max_leaf_mass": float(detail["leaf_prior"].max().detach().cpu()),
                "gradient_norm": gradient_norm,
            }
            trace.append(row)
            print(json.dumps(row), flush=True)

    with torch.no_grad():
        final_probability, final_detail = soft_field(
            x, token_probability, token_weight, axes, thresholds, depth, args.temperature
        )
        final_read_nll = evaluate_soft(
            final_probability, log_prior, train_targets, train_contexts, args.batch
        )
    final_assignment, final_visited = route(x, axes.detach(), thresholds.detach(), depth)
    changed = int((final_assignment != initial_assignment).sum().item())
    utilization, occupancy_entropy = utilization_entropy(
        final_assignment, token_weight, 2**depth
    )
    final_count_nll = nll_for_assignment(
        fit_counts, sealed_counts, final_assignment, 2**depth, args.alpha
    )

    vocab_metadata = {
        "target_pieces": source.get("target_pieces"),
        "context_pieces": source.get("context_pieces"),
        "spm_sha256": source.get("spm_sha256"),
    }
    exported_path = out / "embedding_checkpoint.pt"
    exported = export_embedding_checkpoint(
        exported_path, fit_counts, x, final_assignment, final_visited,
        axes.detach(), thresholds.detach(), depth, args.alpha, counts,
        vocab_metadata, "S1-READ-COUPLED-ROUTER-A18-C01",
    )
    reloaded = torch.load(exported_path, map_location=device, weights_only=False)
    reload_assignment, _ = route(
        x, reloaded["axes"].to(device), reloaded["thresholds"].to(device), depth
    )
    reload_nll = nll_for_assignment(
        fit_counts, sealed_counts, reload_assignment, 2**depth, args.alpha
    )
    reload_exact = bool(torch.equal(reload_assignment, final_assignment))
    reload_delta = abs(reload_nll - final_count_nll)

    gates = {
        "finite": all_finite and all(torch.isfinite(p).all().item() for p in (axes, thresholds)),
        "positive_first_gradient": first_gradient_norm is not None and first_gradient_norm > 0,
        "train_read_nll_decreased": final_read_nll < initial_read_nll,
        "hard_path_changed": changed > 0,
        "hard_leaf_utilization_ge_0_50": utilization >= 0.50,
        "hard_occupancy_entropy_ge_0_50": occupancy_entropy >= 0.50,
        "checkpoint_reload_exact": reload_exact and reload_delta <= 1e-12,
    }
    summary = {
        "claim": "S1-READ-COUPLED-ROUTER-A18-C01",
        "format": "read_coupled_router_gate_a18_v1",
        "boundary": "Bayesian READ-to-router serial gradient gate; no Decoder or optimum claim.",
        "contract": vars(args),
        "source": {
            "checkpoint_sha256": sha256(checkpoint_path),
            "counts_sha256": sha256(counts_path),
            "depth": depth,
            "tokens": int(x.shape[0]),
            "contexts": int(x.shape[1]),
        },
        "data": data_meta,
        "optimization": {
            "trainable_parameters": int(axes.numel() + thresholds.numel()),
            "initial_train_read_nll": initial_read_nll,
            "final_train_read_nll": final_read_nll,
            "read_nll_delta": final_read_nll - initial_read_nll,
            "first_gradient_norm": first_gradient_norm,
            "fixed_steps_completed": args.steps,
        },
        "hard_route": {
            "changed_tokens": changed,
            "changed_fraction": changed / len(final_assignment),
            "leaf_utilization": utilization,
            "occupancy_entropy": occupancy_entropy,
            "heldout_count_nll": final_count_nll,
        },
        "checkpoint": {
            **exported,
            "reload_assignment_exact": reload_exact,
            "reload_test_nll_abs_delta": reload_delta,
        },
        "gates": gates,
        "mechanical_gate_pass": all(gates.values()),
    }
    (out / "trace.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8"
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

