#!/usr/bin/env python3
"""No-training A18 soft-versus-hard Bayesian READ audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from s1_multiresolution_bayesian_read_a16 import evaluate, extract_examples, make_fields
from s1_read_coupled_router_a18 import evaluate_soft, soft_field
from s1_trainable_router_gate_a17 import normalize_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="append", required=True, help="NAME=CHECKPOINT")
    parser.add_argument("--counts", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--spm-model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start-valid-line", type=int, default=1250000)
    parser.add_argument("--scan-valid-lines", type=int, default=30000)
    parser.add_argument("--examples", type=int, default=10000)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.08)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    specs = []
    for raw in args.candidate:
        name, path = raw.split("=", 1)
        specs.append((name, Path(path)))
    loaded = [(name, path, torch.load(path, map_location="cpu", weights_only=False)) for name, path in specs]
    first = loaded[0][2]
    target_ids = [int(v) for v in first["target_ids"]]
    context_ids = [int(v) for v in first["context_ids"]]
    targets, contexts, data_meta = extract_examples(
        Path(args.data), Path(args.spm_model), target_ids, context_ids,
        args.start_valid_line, args.scan_valid_lines, args.examples, args.window,
    )
    targets = targets.to(device)
    contexts = contexts.to(device)
    counts = torch.load(args.counts, map_location="cpu", weights_only=False)
    fit_counts = counts["train"].to(device=device, dtype=torch.float64)
    token_weight = fit_counts.sum(dim=1).clamp_min(1.0)
    prior = token_weight + 1.0
    log_prior = (prior / prior.sum()).log()

    summary = {"format": "a18_soft_hard_read_audit_v1", "trainable_parameters": 0, "data": data_meta, "candidates": {}}
    for name, path, checkpoint in loaded:
        x = checkpoint["token_context_sqrt_probability"].to(device=device, dtype=torch.float64)
        token_probability = normalize_rows(x.square())
        axes = checkpoint["axes"].to(device=device, dtype=torch.float64)
        thresholds = checkpoint["thresholds"].to(device=device, dtype=torch.float64)
        soft_probability, detail = soft_field(
            x, token_probability, token_weight, axes, thresholds,
            int(checkpoint["depth"]), args.temperature,
        )
        soft_nll = evaluate_soft(soft_probability, log_prior, targets, contexts, args.batch)
        fields, _ = make_fields(checkpoint, 1e-8)
        hard = evaluate(fields[f"depth_{int(checkpoint['depth'])}"], log_prior.cpu(), targets.cpu(), contexts.cpu(), args.batch, device)
        summary["candidates"][name] = {
            "checkpoint": str(path),
            "soft_nll": soft_nll,
            "hard": hard,
            "soft_minus_hard_nll": soft_nll - hard["nll"],
            "max_soft_leaf_mass": float(detail["leaf_prior"].max().cpu()),
        }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

