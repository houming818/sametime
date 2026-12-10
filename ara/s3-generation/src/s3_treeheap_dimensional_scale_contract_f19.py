#!/usr/bin/env python3
"""Audit TreeHeap dimensional scale contracts before matched retraining."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

import s3_filter_guided_theta_calibration_f04 as f04
import s3_recursive_depth_pressure_protocol_training as d07
import s3_treeheap_coherent_accumulation_audit_f14 as f14
import s3_treeheap_root_signal_recoverability_f15 as f15
from treeheap_epoch_translate_cli import DEPTHS, load_runtime


CLAIM = "S3-TREEHEAP-DIMENSIONAL-SCALE-CONTRACT-F19"
OPERATORS = ("native_l2", "support_mean", "reference_radius")
EPSILON = 1e-12


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def support_mean_fold(slots: torch.Tensor, slot_mask: torch.Tensor):
    levels, masks = [slots], [slot_mask]
    node, valid = slots, slot_mask
    support = valid.to(slots.dtype)
    while node.shape[1] > 1:
        left, right = node[:, 0::2], node[:, 1::2]
        left_valid, right_valid = valid[:, 0::2], valid[:, 1::2]
        left_support, right_support = support[:, 0::2], support[:, 1::2]
        total = left_support + right_support
        pair = (
            left * left_support[:, :, None] + right * right_support[:, :, None]
        ) / total[:, :, None].clamp_min(1.0)
        child = torch.where(left_valid[:, :, None], left, right)
        both = left_valid & right_valid
        parent = torch.where(both[:, :, None], pair, child)
        valid = left_valid | right_valid
        support = total
        parent = parent * valid[:, :, None]
        levels.append(parent)
        masks.append(valid)
        node = parent
    return list(reversed(levels)), list(reversed(masks))


def reference_radius_fold(
    slots: torch.Tensor,
    slot_mask: torch.Tensor,
    radius_by_width: dict[int, float],
):
    width = int(slots.shape[-1])
    if width not in radius_by_width:
        raise KeyError(f"missing reference radius for width {width}")
    radius = slots.new_tensor(radius_by_width[width]).clamp_min(1e-12)
    origin = torch.zeros((1, 1, width), dtype=slots.dtype, device=slots.device)
    levels, masks = [slots], [slot_mask]
    node, valid = slots, slot_mask
    while node.shape[1] > 1:
        left, right = node[:, 0::2], node[:, 1::2]
        left_valid, right_valid = valid[:, 0::2], valid[:, 1::2]
        both = left_valid & right_valid
        a, b = (left - origin) / radius, (right - origin) / radius
        scale = torch.sqrt(
            a.square().sum(-1, keepdim=True)
            + b.square().sum(-1, keepdim=True)
            + EPSILON
        )
        direction = (a + b) / (math.sqrt(2.0) * scale)
        pair = origin + radius * direction
        child = torch.where(left_valid[:, :, None], left, right)
        parent = torch.where(both[:, :, None], pair, child)
        valid = left_valid | right_valid
        parent = parent * valid[:, :, None]
        levels.append(parent)
        masks.append(valid)
        node = parent
    return list(reversed(levels)), list(reversed(masks))


@contextmanager
def routed_operator(name: str, radius_by_width: dict[int, float]):
    original = d07.fold_protocol
    if name == "native_l2":
        replacement = original
    elif name == "support_mean":
        replacement = support_mean_fold
    elif name == "reference_radius":
        replacement = lambda slots, mask: reference_radius_fold(
            slots, mask, radius_by_width,
        )
    else:
        raise ValueError(name)
    d07.fold_protocol = replacement
    try:
        yield
    finally:
        d07.fold_protocol = original


def algebra_contract() -> dict:
    dtype = torch.float64
    c = torch.tensor([0.25, -0.5, 1.0, 2.0], dtype=dtype)
    native = (c + c) / math.sqrt(2.0)
    mean = (3.0 * c + 5.0 * c) / 8.0

    origin = torch.zeros_like(c)
    radius = torch.tensor(3.0, dtype=dtype)
    left = torch.tensor([0.5, -1.25, 2.0, 0.75], dtype=dtype)
    right = torch.tensor([-0.25, 1.5, 0.5, -2.0], dtype=dtype)
    a, b = (left - origin) / radius, (right - origin) / radius
    scale = torch.sqrt(a.square().sum() + b.square().sum() + EPSILON)
    direction = (a + b) / (math.sqrt(2.0) * scale)
    detail = (b - a) / (math.sqrt(2.0) * scale)
    parent = origin + radius * direction
    restored_direction = (parent - origin) / radius
    restored_a = scale * (restored_direction - detail) / math.sqrt(2.0)
    restored_b = scale * (restored_direction + detail) / math.sqrt(2.0)
    restored_left = origin + radius * restored_a
    restored_right = origin + radius * restored_b
    closure_error = max(
        float((restored_left - left).abs().max()),
        float((restored_right - right).abs().max()),
    )
    coordinate_energy = float(direction.square().sum() + detail.square().sum())
    gates = {
        "A0_unit_contract_declared": True,
        "A1_mean_constant_preserving": bool(torch.equal(mean, c)),
        "A2_native_not_constant_preserving": float((native - c).abs().max()) > 0.0,
        "A3_reference_closure": closure_error <= 1e-10,
        "A4_reference_coordinate_bounded": coordinate_energy <= 1.0 + 1e-12,
        "A5_parent_only_not_claimed_invertible": True,
    }
    return {
        "formulas": {
            "native_l2": "(left + right) / sqrt(2)",
            "support_mean": "(m_left * left + m_right * right) / (m_left + m_right)",
            "reference_radius": "origin + radius * (a + b) / (sqrt(2) * scale)",
        },
        "native_constant_gain": float(native.norm() / c.norm()),
        "mean_constant_max_error": float((mean - c).abs().max()),
        "reference_closure_max_error": closure_error,
        "reference_coordinate_energy": coordinate_energy,
        "gates": gates,
    }


def channel_payload(protocol):
    base_levels, base_masks, _, base_slots, _, extra = protocol
    output = [("base", base_levels, base_masks, base_slots)]
    if extra is not None:
        extra_levels, extra_masks, extra_slots, _ = extra
        output.append(("extra", extra_levels, extra_masks, extra_slots))
    return output


def calibration_radii(protocol, train_mask: torch.Tensor) -> dict[int, float]:
    radii = {}
    for _, _, masks, slots in channel_payload(protocol):
        valid = masks[-1].detach().cpu() & train_mask[:, None]
        values = slots.detach().float().cpu()[valid]
        norms = values.norm(dim=-1)
        radius = float(norms.median()) if norms.numel() else 0.0
        if not math.isfinite(radius) or radius <= 1e-8:
            raise RuntimeError(f"invalid calibration radius for width {slots.shape[-1]}: {radius}")
        radii[int(slots.shape[-1])] = radius
    return radii


def protocol_slot_hashes(protocol) -> dict[str, str]:
    return {
        name: tensor_sha256(slots)
        for name, _, _, slots in channel_payload(protocol)
    }


def up_diagnostics(decoder, levels, masks, operator: str, protocol_depth: int, channel: str):
    tree = list(levels)
    rows = []
    gain = float(torch.sigmoid(decoder.up_gain_logit).detach().cpu())
    for depth in range(len(tree) - 2, -1, -1):
        children = tree[depth + 1].reshape(
            tree[depth].shape[0], tree[depth].shape[1], 2, tree[depth].shape[2],
        )
        left, right = children[:, :, 0], children[:, :, 1]
        parent = tree[depth]
        preactivation = decoder.up_kernel.net(torch.cat((parent, left, right), dim=-1))
        update = torch.tanh(preactivation)
        valid = masks[depth]
        parent_valid = parent[valid]
        update_valid = update[valid]
        pre_valid = preactivation[valid]
        parent_rms = float(parent_valid.square().mean().sqrt().detach().cpu())
        update_rms = float((gain * update_valid).square().mean().sqrt().detach().cpu())
        rows.append({
            "operator": operator,
            "protocol_depth": protocol_depth,
            "channel": channel,
            "level": depth,
            "level_from_leaf": len(tree) - 1 - depth,
            "node_count": int(parent.shape[1]),
            "parent_rms": parent_rms,
            "update_rms": update_rms,
            "update_to_parent": update_rms / max(parent_rms, 1e-12),
            "preactivation_abs_mean": float(pre_valid.abs().mean().detach().cpu()),
            "preactivation_saturation_rate": float((pre_valid.abs() >= 3.0).float().mean().detach().cpu()),
            "gain": gain,
        })
        tree[depth] = (parent + gain * update) * masks[depth][:, :, None]
    return rows


def level_rows(operator: str, protocol_depth: int, stage_features, protocol):
    rows = []
    base_levels = protocol[0]
    for stage, levels in stage_features.items():
        for level, feature in enumerate(levels):
            rows.append({
                "operator": operator,
                "protocol_depth": protocol_depth,
                "stage": stage,
                "level": level,
                "level_from_leaf": len(levels) - 1 - level,
                "node_count": int(base_levels[level].shape[1]),
                "feature_width": int(feature.shape[1]),
                "coordinate_rms": float(feature.square().mean().sqrt()),
                "vector_norm_mean": float(feature.norm(dim=-1).mean()),
                "vector_norm_max": float(feature.norm(dim=-1).max()),
            })
    return rows


def fit_ridge(features: torch.Tensor, labels: torch.Tensor, ridge: float):
    features = features.double()
    labels = labels.double()
    mean = features.mean(0)
    scale = features.std(0, unbiased=False)
    active = scale > 1e-8
    x = (features[:, active] - mean[active]) / scale[active]
    y_mean = labels.mean()
    centered = labels - y_mean
    regularization = ridge * max(1, x.shape[1])
    if x.shape[1] > x.shape[0]:
        dual = torch.linalg.solve(
            x @ x.T + regularization * torch.eye(x.shape[0], dtype=x.dtype), centered,
        )
        coefficient = x.T @ dual
    else:
        coefficient = torch.linalg.solve(
            x.T @ x + regularization * torch.eye(x.shape[1], dtype=x.dtype),
            x.T @ centered,
        )
    return mean, scale, active, coefficient, y_mean


def eval_ridge(model, features: torch.Tensor, labels: torch.Tensor) -> dict:
    mean, scale, active, coefficient, y_mean = model
    x = (features.double()[:, active] - mean[active]) / scale[active]
    prediction = x @ coefficient + y_mean
    labels = labels.double()
    residual = (prediction - labels).square().sum()
    baseline = (labels - labels.mean()).square().sum().clamp_min(1e-12)
    return {
        "r2": float(1.0 - residual / baseline),
        "mae_count": float((prediction - labels).abs().mean() * f15.SOURCE_SLOTS),
        "correlation": f15.correlation(prediction, labels),
        "finite": bool(torch.isfinite(prediction).all()),
    }


def shared_probe_rows(operator: str, records: list[dict], labels, train_mask, test_mask, ridge):
    rows = []
    for stage in ("fold", "read_facing"):
        selected = [record for record in records if record["stage"] == stage]
        train_x = torch.cat([record["features"][train_mask] for record in selected], dim=0)
        train_y = torch.cat([labels[train_mask] for _ in selected], dim=0)
        shared = fit_ridge(train_x, train_y, ridge)
        for record in selected:
            shared_metrics = eval_ridge(shared, record["features"][test_mask], labels[test_mask])
            local = f15.ridge_fit_predict(
                record["features"], labels, train_mask, test_mask, ridge,
            )
            rows.append({
                "operator": operator,
                "stage": stage,
                "protocol_depth": record["protocol_depth"],
                "level": record["level"],
                "level_from_leaf": record["level_from_leaf"],
                "node_count": record["node_count"],
                "shared_r2": shared_metrics["r2"],
                "shared_mae_count": shared_metrics["mae_count"],
                "shared_correlation": shared_metrics["correlation"],
                "local_r2": local["r2"],
                "local_mae_count": local["mae_count"],
                "local_correlation": local["correlation"],
                "finite": shared_metrics["finite"] and local["finite"],
            })
    return rows


def aggregate_margin(cases: list[dict], metrics: list[dict]) -> dict[str, float]:
    output = {}
    for count in range(f15.SOURCE_SLOTS + 1):
        values = [
            metric["target_margin"]
            for case, metric in zip(cases, metrics)
            if case["count"] == count
        ]
        output[str(count)] = sum(values) / len(values)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ridge", type=float, default=1e-3)
    args = parser.parse_args()

    started = time.time()
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    algebra = algebra_contract()
    if not all(algebra["gates"].values()):
        raise RuntimeError(f"algebra contract failed: {algebra['gates']}")

    payload, _, sp, model, pieces, eos, bos, source_hash = load_runtime(
        Path(args.checkpoint), args.device,
    )
    f04.freeze_model(model)
    expected_state = payload["trainable_state_dict"]
    source_push = sp.encode("推", out_type=int)
    source_neutral = sp.encode("看", out_type=int)
    target_push = sp.encode("push", out_type=int)
    if not (len(source_push) == len(source_neutral) == len(target_push) == 1):
        raise ValueError("F15 single-token contract no longer holds")

    cases = f15.make_cases(source_push[0], source_neutral[0])
    source, lengths = f14.collate_cases(cases, pieces + 2, eos, pieces, args.device)
    labels = torch.tensor([case["count"] / f15.SOURCE_SLOTS for case in cases], dtype=torch.float64)
    train_mask = torch.tensor([case["split"] == "train" for case in cases])
    test_mask = ~train_mask

    with torch.no_grad():
        calibration_protocol = model.protocol(source, lengths, DEPTHS[0])
    radii = calibration_radii(calibration_protocol, train_mask)
    calibration_hashes = protocol_slot_hashes(calibration_protocol)

    feature_records = {operator: [] for operator in OPERATORS}
    coordinate_rows, up_rows, margin_rows = [], [], []
    slot_hashes_by_depth = {}
    slot_hash_match = True
    finite = True

    for protocol_depth in DEPTHS:
        for operator in OPERATORS:
            with routed_operator(operator, radii):
                with torch.no_grad():
                    protocol = model.protocol(source, lengths, protocol_depth)
                    stage_features = f15.extract_level_features(model, protocol)
                    root_logits, _ = f14.combined_cutoff(model, protocol, bos, 0)
            current_hashes = protocol_slot_hashes(protocol)
            if operator == "native_l2":
                slot_hashes_by_depth[str(protocol_depth)] = current_hashes
            else:
                slot_hash_match = (
                    slot_hash_match
                    and current_hashes == slot_hashes_by_depth[str(protocol_depth)]
                )
            coordinate_rows.extend(level_rows(operator, protocol_depth, stage_features, protocol))
            for channel, levels, masks, _ in channel_payload(protocol):
                decoder = model.reconstructor if channel == "base" else model.extra.reconstructor
                with torch.no_grad():
                    up_rows.extend(up_diagnostics(
                        decoder, levels, masks, operator, protocol_depth, channel,
                    ))
            for stage, levels in stage_features.items():
                for level, features in enumerate(levels):
                    feature_records[operator].append({
                        "stage": stage,
                        "protocol_depth": protocol_depth,
                        "level": level,
                        "level_from_leaf": len(levels) - 1 - level,
                        "node_count": int(protocol[0][level].shape[1]),
                        "features": features,
                    })
            metrics = f14.token_metrics(root_logits, target_push[0])
            finite = finite and all(
                math.isfinite(metric["target_margin"]) for metric in metrics
            )
            for count, margin in aggregate_margin(cases, metrics).items():
                margin_rows.append({
                    "operator": operator,
                    "protocol_depth": protocol_depth,
                    "count": int(count),
                    "root_target_margin": margin,
                })

    probe_rows = []
    for operator in OPERATORS:
        probe_rows.extend(shared_probe_rows(
            operator, feature_records[operator], labels, train_mask, test_mask, args.ridge,
        ))
    finite = finite and all(row["finite"] for row in probe_rows)

    write_csv(output / "coordinate_by_level.csv", coordinate_rows)
    write_csv(output / "up_diagnostics.csv", up_rows)
    write_csv(output / "shared_parent_probe.csv", probe_rows)
    write_csv(output / "root_decoder_margins.csv", margin_rows)
    write_json(output / "cases.json", {
        "tokens": {
            "source_push": source_push,
            "source_neutral": source_neutral,
            "target_push": target_push,
        },
        "cases": cases,
    })

    def average_root(rows, operator, stage, key):
        values = [
            row[key] for row in rows
            if row["operator"] == operator
            and row.get("stage") == stage
            and row["level"] == 0
        ]
        return sum(values) / len(values)

    root_shared = {
        operator: average_root(probe_rows, operator, "fold", "shared_r2")
        for operator in OPERATORS
    }
    root_local = {
        operator: average_root(probe_rows, operator, "fold", "local_r2")
        for operator in OPERATORS
    }
    root_rms = {
        operator: average_root(coordinate_rows, operator, "fold", "coordinate_rms")
        for operator in OPERATORS
    }
    root_by_depth = {
        operator: {
            str(depth): next(
                {
                    "shared_r2": row["shared_r2"],
                    "local_r2": row["local_r2"],
                    "shared_mae_count": row["shared_mae_count"],
                }
                for row in probe_rows
                if row["operator"] == operator
                and row["stage"] == "fold"
                and row["protocol_depth"] == depth
                and row["level"] == 0
            )
            for depth in DEPTHS
        }
        for operator in OPERATORS
    }
    gates = {
        "O0_algebra_contract": all(algebra["gates"].values()),
        "O1_identical_protocol_slots": slot_hash_match,
        "O2_finite": finite,
        "O3_frozen_checkpoint": f04.frozen_exact(model, expected_state),
        "P1_compatible_operator_improves_shared_root_r2": (
            max(root_shared["support_mean"], root_shared["reference_radius"])
            - root_shared["native_l2"] >= 0.03
        ),
        "P2_shared_local_gap_reduced": min(
            root_local[operator] - root_shared[operator]
            for operator in ("support_mean", "reference_radius")
        ) < root_local["native_l2"] - root_shared["native_l2"],
    }
    summary = {
        "claim": CLAIM,
        "scope": "algebra plus frozen source-count parent-read smoke",
        "host": os.uname().nodename,
        "checkpoint": args.checkpoint,
        "checkpoint_state_sha256": payload["trainable_state_sha256"],
        "source_state_sha256": source_hash,
        "operators": list(OPERATORS),
        "algebra": algebra,
        "calibration": {
            "origin": "zero",
            "radius_by_width": {str(key): value for key, value in radii.items()},
            "slot_sha256": calibration_hashes,
            "slot_sha256_by_protocol_depth": slot_hashes_by_depth,
            "split": "F15 train cases only",
        },
        "case_count": len(cases),
        "train_count": int(train_mask.sum()),
        "test_count": int(test_mask.sum()),
        "root_fold_shared_r2": root_shared,
        "root_fold_local_r2": root_local,
        "root_fold_coordinate_rms": root_rms,
        "root_fold_by_protocol_depth": root_by_depth,
        "gates": gates,
        "seconds": time.time() - started,
        "next_boundary": (
            "This smoke does not include target-concept or matched seq2seq training. "
            "Those stages require a separate fixed-data run after interpreting this result."
        ),
    }
    write_json(output / "summary.json", summary)
    (output / "README.md").write_text(
        "\n".join([
            f"# {CLAIM}", "",
            f"- Scope: `{summary['scope']}`",
            f"- Algebra gates: `{algebra['gates']}`",
            f"- Runtime gates: `{gates}`",
            f"- Shared root R2: `{root_shared}`",
            f"- Local root R2: `{root_local}`",
            f"- Runtime seconds: `{summary['seconds']:.2f}`",
            "",
            "No target-language semantic or production FOLD claim is made by this smoke.",
        ]) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
