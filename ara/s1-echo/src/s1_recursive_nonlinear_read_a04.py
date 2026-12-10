#!/usr/bin/env python3
"""Compare linear, flat nonlinear and recursive multiplicative TreeHeap READ."""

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
import torch.nn as nn
import torch.nn.functional as F

from s1_nio_progressive_bpe_treeheap_fall_b02 import (
    SOURCES, build_expansions, write_json,
)
from s1_self_supervised_treeheap_views_a01 import distributions, scan_views
from s1_same_language_hash_echo_a01 import fit_background


EPS = 1e-9


class LinearRead(nn.Module):
    def __init__(self, leaves: int, outputs: int):
        super().__init__()
        self.read = nn.Linear(leaves, outputs)

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        return self.read(route)


class MLPRead(nn.Module):
    def __init__(self, leaves: int, hidden: int, outputs: int):
        super().__init__()
        self.read = nn.Sequential(
            nn.Linear(leaves, hidden), nn.GELU(), nn.Linear(hidden, outputs),
        )

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        return self.read(route)


class RecursiveMultiplyRead(nn.Module):
    """Ordered binary reduction with explicit child-product interactions."""

    def __init__(self, leaves: int, width: int, outputs: int):
        super().__init__()
        if leaves < 2 or leaves & (leaves - 1):
            raise ValueError("leaves must be a power of two")
        self.leaves = leaves
        self.width = width
        self.depth = int(math.log2(leaves))
        self.leaf_scale = nn.Parameter(torch.empty(leaves, width))
        self.leaf_bias = nn.Parameter(torch.empty(leaves, width))
        self.sum_maps = nn.ModuleList(nn.Linear(width, width) for _ in range(self.depth))
        self.diff_maps = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(self.depth))
        self.product_maps = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(self.depth))
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(self.depth))
        self.output = nn.Linear(width, outputs)
        nn.init.normal_(self.leaf_scale, std=0.10)
        nn.init.normal_(self.leaf_bias, std=0.02)

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        state = route.unsqueeze(-1) * self.leaf_scale + self.leaf_bias
        for sum_map, diff_map, product_map, norm in zip(
                self.sum_maps, self.diff_maps, self.product_maps, self.norms):
            left, right = state[:, 0::2], state[:, 1::2]
            summed = left + right
            merged = sum_map(summed) + diff_map(left - right) + product_map(left * right)
            state = norm(torch.tanh(merged) + 0.5 * summed)
        return self.output(state[:, 0])


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def soft_nll(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def metrics(model: nn.Module, code: torch.Tensor, target: torch.Tensor) -> dict:
    with torch.no_grad():
        logits = model(code)
        prediction = F.softmax(logits, dim=-1).clamp_min(EPS)
        target = target.clamp_min(EPS)
        nll_rows = -(target * prediction.log()).sum(-1)
        entropy_rows = -(target * target.log()).sum(-1)
        middle = 0.5 * (prediction + target)
        js_rows = 0.5 * (target * (target.log() - middle.log())).sum(-1)
        js_rows += 0.5 * (prediction * (prediction.log() - middle.log())).sum(-1)
        return {
            "nll": float(nll_rows.mean().cpu()),
            "target_entropy": float(entropy_rows.mean().cpu()),
            "kl_above_entropy": float((nll_rows - entropy_rows).mean().cpu()),
            "js": float(js_rows.mean().cpu()),
            "finite": bool(torch.isfinite(logits).all() and torch.isfinite(prediction).all()),
        }


def train_read(model, code, target, steps, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    trace, finite = [], True
    for step in range(steps + 1):
        loss = soft_nll(model(code), target)
        if step == 0 or step == steps or step % 100 == 0:
            trace.append({"step": step, "nll": float(loss.detach().cpu())})
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = finite and all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        if not finite:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return trace, finite


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--target-ids-json", required=True)
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--max-rows-per-source", type=int, default=20_000)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--leaves", type=int, default=16)
    parser.add_argument("--background-steps", type=int, default=240)
    parser.add_argument("--background-lr", type=float, default=0.02)
    parser.add_argument("--balance-weight", type=float, default=0.10)
    parser.add_argument("--stability-weight", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--read-steps", type=int, default=1000)
    parser.add_argument("--read-lr", type=float, default=0.01)
    parser.add_argument("--recursive-width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)

    with open(args.target_ids_json, "r", encoding="utf-8") as handle:
        target_payload = json.load(handle)
    target_ids = [int(value) for value in target_payload["target_ids"]]
    target_sha256 = hashlib.sha256(
        json.dumps(target_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, expansion_audit = build_expansions(sp)
    scan_args = SimpleNamespace(max_rows_per_source=args.max_rows_per_source, window=args.window)
    counts, view_receipt = scan_views(scan_args, sp, stages, expansions, target_ids)
    observations, probabilities, masses = [], [], []
    for count in counts:
        observation, probability, mass = distributions(count, args.alpha, args.device)
        observations.append(observation)
        probabilities.append(probability)
        masses.append(mass)

    active = (masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0)
    active_rows = torch.where(active)[0]
    background_rows = torch.where((masses[0] > 0) & (masses[1] > 0))[0].cpu()
    background, background_trace, background_finite, conservation = fit_background(
        observations, probabilities, masses, background_rows, args)
    with torch.no_grad():
        routes = [background.route(value)[0].detach() for value in observations]
        code = 0.5 * (routes[0] + routes[1])
        target_ab = 0.5 * (probabilities[0] + probabilities[1])
        target_ab = target_ab / target_ab.sum(-1, keepdim=True)
        target_c = probabilities[2] / probabilities[2].sum(-1, keepdim=True)

    buckets = torch.tensor(
        [((target_ids[int(row)] * 2654435761 + args.seed) & 0xFFFFFFFF) % 10
         for row in active_rows.detach().cpu().tolist()],
        device=args.device,
    )
    read_train_rows = active_rows[buckets < 8]
    read_test_rows = active_rows[buckets >= 8]
    outputs = len(target_ids)

    torch.manual_seed(args.seed + 401)
    torch.cuda.manual_seed_all(args.seed + 401)
    recursive = RecursiveMultiplyRead(args.leaves, args.recursive_width, outputs).to(args.device)
    recursive_parameters = parameter_count(recursive)
    matched_hidden = max(1, round((recursive_parameters - outputs) / (args.leaves + outputs + 1)))
    models = {
        "linear16": LinearRead(args.leaves, outputs).to(args.device),
        "matched_mlp16": MLPRead(args.leaves, matched_hidden, outputs).to(args.device),
        "recursive_multiply16": recursive,
    }

    results, traces, finite = {}, {}, {}
    train_code, train_target = code[read_train_rows], target_ab[read_train_rows]
    for offset, (name, model) in enumerate(models.items()):
        torch.manual_seed(args.seed + 501 + offset)
        torch.cuda.manual_seed_all(args.seed + 501 + offset)
        trace, arm_finite = train_read(
            model, train_code, train_target, args.read_steps, args.read_lr)
        traces[name] = trace
        finite[name] = arm_finite
        results[name] = {
            "parameters": parameter_count(model),
            "train_ab": metrics(model, code[read_train_rows], target_ab[read_train_rows]),
            "train_c": metrics(model, code[read_train_rows], target_c[read_train_rows]),
            "unseen_ab": metrics(model, code[read_test_rows], target_ab[read_test_rows]),
            "unseen_c": metrics(model, code[read_test_rows], target_c[read_test_rows]),
        }

    linear_c = results["linear16"]["unseen_c"]["nll"]
    mlp_c = results["matched_mlp16"]["unseen_c"]["nll"]
    recursive_c = results["recursive_multiply16"]["unseen_c"]["nll"]
    claims = {
        "nonlinear_unseen_c_gain_ge_0_02": min(mlp_c, recursive_c) <= linear_c - 0.02,
        "recursive_beats_matched_mlp_by_0_01": recursive_c <= mlp_c - 0.01,
    }
    mechanical = {
        "fixed_a03_target_ids": len(target_ids) == 945,
        "active_units_ge_300": len(active_rows) >= 300,
        "unseen_units_ge_50": len(read_test_rows) >= 50,
        "background_conservation_lt_1e_6": conservation < 1e-6,
        "finite": bool(background_finite and all(finite.values()) and
                       all(block[split]["finite"] for block in results.values()
                           for split in ("train_ab", "train_c", "unseen_ab", "unseen_c"))),
        "all_train_losses_decrease": all(trace[-1]["nll"] < trace[0]["nll"] for trace in traces.values()),
    }
    summary = {
        "experiment": "P-S1-RECURSIVE-NONLINEAR-READ-A04",
        "claims": ["S1-READ-NONLINEAR-C01", "S1-READ-RECURSIVE-C02"],
        "config": vars(args),
        "sources": SOURCES,
        "target_ids": {"count": len(target_ids), "sha256": target_sha256},
        "expansion_audit": expansion_audit,
        "view_receipt": view_receipt,
        "active_units": len(active_rows),
        "read_train_units": len(read_train_rows),
        "read_unseen_units": len(read_test_rows),
        "matched_mlp_hidden": matched_hidden,
        "background_trace": background_trace,
        "read_traces": traces,
        "arms": results,
        "deltas": {
            "mlp_minus_linear_unseen_c_nll": mlp_c - linear_c,
            "recursive_minus_linear_unseen_c_nll": recursive_c - linear_c,
            "recursive_minus_mlp_unseen_c_nll": recursive_c - mlp_c,
        },
        "mechanical_gates": mechanical,
        "claim_gates": claims,
        "operational": all(mechanical.values()),
        "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    write_json(evidence / "target_ids_receipt.json", {
        "target_ids": target_ids, "sha256": target_sha256,
        "read_train_rows": read_train_rows.detach().cpu().tolist(),
        "read_unseen_rows": read_test_rows.detach().cpu().tolist(),
    })
    print(json.dumps({key: summary[key] for key in (
        "operational", "active_units", "read_train_units", "read_unseen_units",
        "matched_mlp_hidden", "arms", "deltas", "mechanical_gates",
        "claim_gates", "elapsed_seconds")}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

