#!/usr/bin/env python3
"""Compare reversible FOLD coordinate choices on frozen real-text states."""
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_pretrain_task_posterior_pipeline as c10  # noqa: E402


ARMS = ("learned", "alpha_0_5", "haar", "alpha_depth")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fold(leaf, mask, encoder, arm):
    node, node_mask = leaf, mask
    details, masks, children_by_depth = [], [mask], []
    depth_count = int(math.log2(leaf.shape[1]))
    for depth in range(depth_count):
        left, right = node[:, 0::2], node[:, 1::2]
        left_mask, right_mask = node_mask[:, 0::2], node_mask[:, 1::2]
        children_by_depth.append((left, right))
        if arm == "haar":
            parent = (left + right) / math.sqrt(2.0)
            detail = (right - left) / math.sqrt(2.0)
        else:
            detail = right - encoder.predictor(left)
            if arm == "learned":
                parent = left + encoder.update(detail)
            elif arm == "alpha_0_5":
                parent = left + 0.5 * detail
            elif arm == "alpha_depth":
                alpha = 0.25 + 0.5 * depth / max(1, depth_count - 1)
                parent = left + alpha * detail
            else:
                raise ValueError(arm)
        node_mask = left_mask | right_mask
        node = parent * node_mask[:, :, None]
        details.append(detail * node_mask[:, :, None])
        masks.append(node_mask)
    return node[:, 0], details, masks, children_by_depth


def unfold(root, details, masks, encoder, arm):
    levels = [root[:, None]]
    depth_count = len(details)
    for depth in range(depth_count - 1, -1, -1):
        detail = details[depth]
        if arm == "haar":
            left = (levels[-1] - detail) / math.sqrt(2.0)
            right = (levels[-1] + detail) / math.sqrt(2.0)
        else:
            if arm == "learned":
                update = encoder.update(detail)
            elif arm == "alpha_0_5":
                update = 0.5 * detail
            elif arm == "alpha_depth":
                alpha = 0.25 + 0.5 * depth / max(1, depth_count - 1)
                update = alpha * detail
            else:
                raise ValueError(arm)
            left = levels[-1] - update
            right = detail + encoder.predictor(left)
        expanded = torch.empty(
            left.shape[0], left.shape[1] * 2, left.shape[2],
            dtype=left.dtype, device=left.device,
        )
        expanded[:, 0::2], expanded[:, 1::2] = left, right
        levels.append(expanded * masks[depth][:, :, None])
    return levels


def masked_rms(value, mask):
    selected = value[mask]
    return float(selected.square().mean().sqrt()) if selected.numel() else 0.0


def adjacent_cosines(root, details, masks, encoder, arm):
    levels = unfold(root, details, masks, encoder, arm)
    values = []
    for depth in range(len(levels) - 1):
        parent = levels[depth]
        children = levels[depth + 1].reshape(
            parent.shape[0], parent.shape[1], 2, parent.shape[2],
        )
        child_mean = children.mean(2)
        valid = masks[len(masks) - 1 - depth]
        cosine = F.cosine_similarity(parent, child_mean, dim=-1)
        values.append(float(cosine[valid].mean()) if bool(valid.any()) else 0.0)
    return values


def path_gain(leaf, mask, encoder, arm, probes, seed):
    working = leaf.detach().clone().requires_grad_(True)
    root, _, _, _ = fold(working, mask, encoder, arm)
    generator = torch.Generator(device=root.device).manual_seed(seed)
    accumulated = torch.zeros(working.shape[:2], device=working.device)
    for index in range(probes):
        probe = torch.randint(
            0, 2, root.shape, generator=generator, device=root.device,
            dtype=torch.int64,
        ).to(root.dtype).mul_(2).sub_(1)
        scalar = (root * probe).sum() / math.sqrt(root.shape[-1])
        gradient = torch.autograd.grad(
            scalar, working, retain_graph=index + 1 < probes,
        )[0]
        accumulated += gradient.square().sum(-1)
    gain = (accumulated / probes).sqrt()
    valid = gain[mask]
    mean = float(valid.mean())
    std = float(valid.std(unbiased=False))
    return {
        "mean": mean,
        "std": std,
        "min": float(valid.min()),
        "max": float(valid.max()),
        "gain_cv": std / max(mean, 1e-12),
        "by_leaf": [float(value) for value in gain.mean(0)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--wmt-data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=12101)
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
    pieces = sp.get_piece_size()
    pad = pieces
    vocab = pieces + 3
    model = c10.build_model(config, vocab, pad)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    direction_ids = {"en2zh": pieces + 1, "zh2en": pieces + 2}
    rows, _, _ = c10.collect_wmt_rows(config, sp, direction_ids, sp.eos_id())
    source, length, _ = c10.collate_rows(rows[:args.rows], pad, args.device)
    raw, mask = model.encoder.raw_leaf(source, length)
    mode = model.encoder.runtime_mode or model.encoder.communication_mode
    communicated = model.encoder.communication(raw, mask, mode).detach()
    leaf_energy = float(communicated[mask].square().sum())

    results = {}
    for arm in ARMS:
        root, details, masks, _ = fold(communicated, mask, model.encoder, arm)
        levels = unfold(root, details, masks, model.encoder, arm)
        difference = levels[-1] - communicated
        coordinate_energy = float(root.detach().square().sum()) + sum(
            float(row.detach().square().sum()) for row in details
        )
        results[arm] = {
            "closure_mse": float(difference.square().mean()),
            "closure_max_abs": float(difference.abs().max()),
            "coordinate_energy_ratio": coordinate_energy / max(leaf_energy, 1e-12),
            "root_rms": float(root.square().mean().sqrt()),
            "detail_rms_by_fold_depth": [
                masked_rms(detail, masks[depth + 1])
                for depth, detail in enumerate(details)
            ],
            "parent_child_mean_cosine_root_to_leaf": adjacent_cosines(
                root, details, masks, model.encoder, arm,
            ),
            "leaf_to_root_gain": path_gain(
                communicated, mask, model.encoder, arm, args.probes, args.seed + 91,
            ),
        }

    finite = all(
        math.isfinite(value)
        for result in results.values()
        for key, value in result.items()
        if key in ("closure_mse", "closure_max_abs", "coordinate_energy_ratio", "root_rms")
    )
    closed = all(result["closure_max_abs"] < 1e-4 for result in results.values())
    summary = {
        "claim": "FOLD-RESOLUTION-OPERATOR-SMOKE",
        "scope": "structural diagnostic only; no semantic or translation claim",
        "checkpoint": args.checkpoint,
        "rows": len(rows[:args.rows]),
        "leaf_width": int(communicated.shape[1]),
        "dim": int(communicated.shape[2]),
        "finite": finite,
        "all_arms_closed": closed,
        "results": results,
    }
    write_json(Path(args.evidence_dir) / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
