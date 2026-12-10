#!/usr/bin/env python3
"""A17 fixed-budget trainable TreeHeap router usability gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Dict, Tuple

import torch

from s1_probability_residual_tree_mc_a11 import (
    export_embedding_checkpoint,
    nll_for_assignment,
    route,
    utilization_entropy,
)


EPS = 1e-12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_rows(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp_min(EPS)
    return value / value.sum(dim=1, keepdim=True)


def soft_leaf_mass(
    x: torch.Tensor,
    axes: torch.Tensor,
    thresholds: torch.Tensor,
    depth: int,
    temperature: float,
) -> torch.Tensor:
    mass = torch.ones((x.shape[0], 1), dtype=x.dtype, device=x.device)
    offset = 0
    for level in range(depth):
        width = 2**level
        local_axes = axes[offset : offset + width]
        local_thresholds = thresholds[offset : offset + width]
        logits = (x @ local_axes.T - local_thresholds[None, :]) / temperature
        right = torch.sigmoid(logits)
        mass = torch.stack((mass * (1.0 - right), mass * right), dim=2).reshape(x.shape[0], -1)
        offset += width
    return mass


def objective(
    x: torch.Tensor,
    target_probability: torch.Tensor,
    token_weight: torch.Tensor,
    axes: torch.Tensor,
    thresholds: torch.Tensor,
    depth: int,
    temperature: float,
    balance_weight: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    membership = soft_leaf_mass(x, axes, thresholds, depth, temperature)
    weighted_membership = membership * token_weight[:, None]
    prototype = weighted_membership.T @ target_probability
    prototype = prototype / weighted_membership.sum(dim=0, keepdim=False)[:, None].clamp_min(EPS)
    prototype = normalize_rows(prototype)
    reconstructed = normalize_rows(membership @ prototype)
    per_token_kl = (
        target_probability
        * (target_probability.clamp_min(EPS).log() - reconstructed.clamp_min(EPS).log())
    ).sum(dim=1)
    normalized_weight = token_weight / token_weight.sum().clamp_min(EPS)
    reconstruction = (normalized_weight * per_token_kl).sum()
    leaf_mass = weighted_membership.sum(dim=0)
    leaf_prior = leaf_mass / leaf_mass.sum().clamp_min(EPS)
    balance = (leaf_prior * (leaf_prior.clamp_min(EPS) * leaf_prior.numel()).log()).sum()
    return reconstruction + balance_weight * balance, {
        "reconstruction": reconstruction,
        "balance": balance,
        "membership": membership,
        "leaf_prior": leaf_prior,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--counts", required=True)
    parser.add_argument("--vocab-json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--balance-weight", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261004)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    source_path = Path(args.checkpoint)
    counts_path = Path(args.counts)
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    counts = torch.load(counts_path, map_location="cpu", weights_only=False)
    depth = int(source["depth"])
    fit_counts = counts["train"].to(device=device, dtype=torch.float64)
    sealed_counts = counts["test"].to(device=device, dtype=torch.float64)
    x = source["token_context_sqrt_probability"].to(device=device, dtype=torch.float64)
    target_probability = normalize_rows(x.square())
    token_weight = fit_counts.sum(dim=1).clamp_min(1.0)
    axes = torch.nn.Parameter(source["axes"].to(device=device, dtype=torch.float64).clone())
    thresholds = torch.nn.Parameter(source["thresholds"].to(device=device, dtype=torch.float64).clone())

    initial_assignment, _ = route(x, axes.detach(), thresholds.detach(), depth)
    initial_test_nll = nll_for_assignment(
        fit_counts, sealed_counts, initial_assignment, 2**depth, args.alpha
    )
    optimizer = torch.optim.AdamW([axes, thresholds], lr=args.lr, weight_decay=0.0)
    trace = []
    first_gradient_norm = None
    initial_loss = None
    all_finite = True
    for step in range(args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, detail = objective(
            x, target_probability, token_weight, axes, thresholds, depth,
            args.temperature, args.balance_weight,
        )
        if initial_loss is None:
            initial_loss = float(loss.detach().cpu())
        if step < args.steps:
            loss.backward()
            gradient_norm = math.sqrt(
                sum(float(parameter.grad.square().sum().detach().cpu()) for parameter in (axes, thresholds))
            )
            if first_gradient_norm is None:
                first_gradient_norm = gradient_norm
            all_finite = all_finite and math.isfinite(gradient_norm)
            optimizer.step()
            with torch.no_grad():
                axes[:] = axes / axes.norm(dim=1, keepdim=True).clamp_min(EPS)
        else:
            gradient_norm = None
        if step == 0 or step == args.steps or step % 20 == 0:
            row = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "reconstruction": float(detail["reconstruction"].detach().cpu()),
                "balance": float(detail["balance"].detach().cpu()),
                "max_leaf_mass": float(detail["leaf_prior"].max().detach().cpu()),
                "gradient_norm": gradient_norm,
            }
            trace.append(row)
            print(json.dumps(row), flush=True)
        all_finite = all_finite and bool(torch.isfinite(loss).item())

    final_loss, final_detail = objective(
        x, target_probability, token_weight, axes, thresholds, depth,
        args.temperature, args.balance_weight,
    )
    final_assignment, final_visited = route(x, axes.detach(), thresholds.detach(), depth)
    final_test_nll = nll_for_assignment(
        fit_counts, sealed_counts, final_assignment, 2**depth, args.alpha
    )
    changed = int((final_assignment != initial_assignment).sum().item())
    utilization, occupancy_entropy = utilization_entropy(
        final_assignment, token_weight, 2**depth
    )

    if args.vocab_json:
        vocab_metadata = json.loads(Path(args.vocab_json).read_text(encoding="utf-8"))
    else:
        vocab_metadata = {
            "target_pieces": source.get("target_pieces"),
            "context_pieces": source.get("context_pieces"),
            "spm_sha256": source.get("spm_sha256"),
        }
    exported_path = out / "embedding_checkpoint.pt"
    exported = export_embedding_checkpoint(
        exported_path,
        fit_counts,
        x,
        final_assignment,
        final_visited,
        axes.detach(),
        thresholds.detach(),
        depth,
        args.alpha,
        counts,
        vocab_metadata,
        "S1-TRAINABLE-ROUTER-A17-C01",
    )
    reloaded = torch.load(exported_path, map_location=device, weights_only=False)
    reload_assignment, _ = route(
        x, reloaded["axes"].to(device), reloaded["thresholds"].to(device), depth
    )
    reload_test_nll = nll_for_assignment(
        fit_counts, sealed_counts, reload_assignment, 2**depth, args.alpha
    )
    reload_exact = bool(torch.equal(reload_assignment, final_assignment))
    reload_delta = abs(reload_test_nll - final_test_nll)

    final_loss_value = float(final_loss.detach().cpu())
    gates = {
        "finite": all_finite and all(torch.isfinite(p).all().item() for p in (axes, thresholds)),
        "positive_first_gradient": first_gradient_norm is not None and first_gradient_norm > 0.0,
        "soft_loss_decreased": final_loss_value < float(initial_loss),
        "hard_path_changed": changed > 0,
        "hard_leaf_utilization_ge_0_50": utilization >= 0.50,
        "hard_occupancy_entropy_ge_0_50": occupancy_entropy >= 0.50,
        "heldout_count_nll_not_worse_gt_0_02": final_test_nll <= initial_test_nll + 0.02,
        "checkpoint_reload_exact": reload_exact and reload_delta <= 1e-12,
    }
    summary = {
        "claim": "S1-TRAINABLE-ROUTER-A17-C01",
        "format": "trainable_router_usability_gate_a17_v1",
        "boundary": "Fixed-budget trainability and frozen handoff gate; no optimum claim.",
        "contract": vars(args),
        "source": {
            "checkpoint_sha256": sha256(source_path),
            "counts_sha256": sha256(counts_path),
            "depth": depth,
            "tokens": int(x.shape[0]),
            "contexts": int(x.shape[1]),
        },
        "optimization": {
            "trainable_parameters": int(axes.numel() + thresholds.numel()),
            "initial_loss": initial_loss,
            "final_loss": final_loss_value,
            "loss_delta": final_loss_value - float(initial_loss),
            "first_gradient_norm": first_gradient_norm,
            "fixed_steps_completed": args.steps,
        },
        "hard_route": {
            "changed_tokens": changed,
            "changed_fraction": changed / len(final_assignment),
            "leaf_utilization": utilization,
            "occupancy_entropy": occupancy_entropy,
            "initial_heldout_count_nll": initial_test_nll,
            "final_heldout_count_nll": final_test_nll,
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
