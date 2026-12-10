#!/usr/bin/env python3
"""Smoke-test bounded reference-normalized recursive FOLD coordinates."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import sentencepiece as spm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_pretrain_task_posterior_pipeline as c10  # noqa: E402


EPSILON = 1e-8


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reference_fold(leaf, leaf_mask, origin):
    node, node_mask = leaf, leaf_mask
    details, scales, masks = [], [], [leaf_mask]
    parent_rms, scale_stats, coordinate_energy = [], [], []
    while node.shape[1] > 1:
        left, right = node[:, 0::2], node[:, 1::2]
        lm, rm = node_mask[:, 0::2], node_mask[:, 1::2]
        paired = lm & rm
        only_left, only_right = lm & ~rm, rm & ~lm
        a, b = left - origin, right - origin
        scale = torch.sqrt(a.square().sum(-1, keepdim=True) + b.square().sum(-1, keepdim=True) + EPSILON)
        direction = (a + b) / (math.sqrt(2.0) * scale)
        detail = (b - a) / (math.sqrt(2.0) * scale)
        parent = origin + direction

        # A prefix tree can have one unpaired valid child. Carry it exactly;
        # treating PAD as a semantic zero would change the operator by length.
        parent = torch.where(only_left[:, :, None], left, parent)
        parent = torch.where(only_right[:, :, None], right, parent)
        detail = torch.where(paired[:, :, None], detail, torch.zeros_like(detail))
        scale = torch.where(paired[:, :, None], scale, torch.ones_like(scale))
        next_mask = lm | rm
        parent = parent * next_mask[:, :, None]
        detail = detail * next_mask[:, :, None]

        valid_parent = parent[next_mask]
        valid_scale = scale[paired]
        valid_coordinate = (direction.square().sum(-1) + detail.square().sum(-1))[paired]
        parent_rms.append(float((valid_parent - origin).square().mean().sqrt().detach()))
        scale_stats.append({
            "mean": float(valid_scale.mean().detach()) if valid_scale.numel() else 0.0,
            "std": float(valid_scale.std(unbiased=False).detach()) if valid_scale.numel() else 0.0,
            "max": float(valid_scale.max().detach()) if valid_scale.numel() else 0.0,
        })
        coordinate_energy.append(float(valid_coordinate.mean().detach()) if valid_coordinate.numel() else 0.0)
        details.append(detail)
        scales.append(scale)
        masks.append(next_mask)
        node, node_mask = parent, next_mask
    diagnostics = {
        "parent_rms_from_origin_by_fold_depth": parent_rms,
        "pair_scale_by_fold_depth": scale_stats,
        "normalized_pair_coordinate_energy_by_depth": coordinate_energy,
    }
    return node[:, 0], details, scales, masks, diagnostics


def reference_unfold(root, details, scales, masks, origin):
    level = root[:, None]
    levels = [level]
    for depth in range(len(details) - 1, -1, -1):
        detail, scale = details[depth], scales[depth]
        lm, rm = masks[depth][:, 0::2], masks[depth][:, 1::2]
        paired = lm & rm
        only_left, only_right = lm & ~rm, rm & ~lm
        direction = level - origin
        a = scale * (direction - detail) / math.sqrt(2.0)
        b = scale * (direction + detail) / math.sqrt(2.0)
        left, right = origin + a, origin + b
        left = torch.where(only_left[:, :, None], level, left)
        right = torch.where(only_right[:, :, None], level, right)
        left = torch.where((paired | only_left)[:, :, None], left, torch.zeros_like(left))
        right = torch.where((paired | only_right)[:, :, None], right, torch.zeros_like(right))
        expanded = torch.empty(
            left.shape[0], left.shape[1] * 2, left.shape[2],
            device=left.device, dtype=left.dtype,
        )
        expanded[:, 0::2], expanded[:, 1::2] = left, right
        level = expanded
        levels.append(level)
    return levels


def path_gain(leaf, mask, origin, probes, seed):
    working = leaf.detach().clone().requires_grad_(True)
    root, _, _, _, _ = reference_fold(working, mask, origin)
    generator = torch.Generator(device=root.device).manual_seed(seed)
    accumulated = torch.zeros(working.shape[:2], device=working.device)
    for index in range(probes):
        probe = torch.randint(0, 2, root.shape, generator=generator, device=root.device)
        probe = probe.to(root.dtype).mul_(2).sub_(1)
        scalar = (root * probe).sum() / math.sqrt(root.shape[-1])
        gradient = torch.autograd.grad(scalar, working, retain_graph=index + 1 < probes)[0]
        accumulated += gradient.square().sum(-1)
    gain = (accumulated / probes).sqrt()[mask]
    mean = float(gain.mean())
    std = float(gain.std(unbiased=False))
    return {
        "mean": mean,
        "std": std,
        "min": float(gain.min()),
        "max": float(gain.max()),
        "cv": std / max(mean, 1e-12),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--wmt-data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=13101)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--probes", type=int, default=4)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = SimpleNamespace(**payload["config"])
    config.device = args.device
    config.wmt_data = args.wmt_data
    config.task_train_rows = args.rows
    config.task_eval_rows = max(8, args.rows // 4)
    config.max_wmt_scan_lines = 500_000
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    pieces, pad = sp.get_piece_size(), sp.get_piece_size()
    model = c10.build_model(config, pieces + 3, pad)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    directions = {"en2zh": pieces + 1, "zh2en": pieces + 2}
    rows, _, _ = c10.collect_wmt_rows(config, sp, directions, sp.eos_id())
    source, length, _ = c10.collate_rows(rows[:args.rows], pad, args.device)
    raw, mask = model.encoder.raw_leaf(source, length)
    mode = model.encoder.runtime_mode or model.encoder.communication_mode
    leaf = model.encoder.communication(raw, mask, mode).detach()
    embedding_origin = model.encoder.embedding.weight[:pieces].mean(0).detach()
    empirical_origin = leaf[mask].mean(0).detach()
    origins = {
        "zero": torch.zeros_like(embedding_origin),
        "embedding_mean": embedding_origin,
        "empirical_mean": empirical_origin,
    }

    results = {}
    for name, origin in origins.items():
        root, details, scales, masks, diagnostics = reference_fold(leaf, mask, origin)
        levels = reference_unfold(root, details, scales, masks, origin)
        difference = levels[-1] - leaf
        results[name] = {
            "origin_rms": float(origin.square().mean().sqrt()),
            "closure_mse": float(difference.square().mean()),
            "closure_max_abs": float(difference.abs().max()),
            "root_rms_from_origin": float((root - origin).square().mean().sqrt()),
            **diagnostics,
            "leaf_to_root_gain": path_gain(leaf, mask, origin, args.probes, args.seed + 17),
        }

    # Native learned lifting is retained only as a scale reference.
    _, learned_root, learned_details, _ = model.encoder.fold(source, length)
    results["learned_baseline"] = {
        "root_rms": float(learned_root.detach().square().mean().sqrt()),
        "detail_rms_by_depth": [
            float(value.detach().square().mean().sqrt()) for value in learned_details
        ],
    }
    finite = all(
        math.isfinite(result["closure_mse"]) and math.isfinite(result["leaf_to_root_gain"]["mean"])
        for name, result in results.items() if name != "learned_baseline"
    )
    closed = all(
        result["closure_max_abs"] < 1e-4
        for name, result in results.items() if name != "learned_baseline"
    )
    summary = {
        "claim": "S3-BOUNDED-ANNEALING-FOLD-C13",
        "scope": "reference-normalized structural smoke only",
        "rows": args.rows,
        "leaf_width": int(leaf.shape[1]),
        "dim": int(leaf.shape[2]),
        "finite": finite,
        "all_reference_arms_closed": closed,
        "results": results,
    }
    write_json(Path(args.evidence_dir) / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
