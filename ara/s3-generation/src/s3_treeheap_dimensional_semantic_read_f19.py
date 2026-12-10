#!/usr/bin/env python3
"""Frozen cross-depth semantic readout for the F19 FOLD operator comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

import s3_filter_guided_theta_calibration_f04 as f04
import s3_treeheap_cross_language_semantic_recoverability_f16 as f16
import s3_treeheap_dimensional_scale_contract_f19 as f19
import s3_treeheap_root_signal_recoverability_f15 as f15
from treeheap_epoch_translate_cli import DEPTHS, load_runtime


CLAIM = "S3-TREEHEAP-DIMENSIONAL-SCALE-CONTRACT-F19"
LEVELS = ("root", "leaf")
STAGES = ("fold", "read_facing")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collate(rows: list[dict], pieces: int, eos: int, device: str):
    source = torch.full((len(rows), 32), pieces, dtype=torch.long, device=device)
    lengths = torch.empty(len(rows), dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        ids = [pieces + 2, *row["source_ids"], eos]
        if len(ids) > 32:
            raise ValueError(f"source contract exceeded for {row['id']}: {len(ids)}")
        source[index, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        lengths[index] = len(ids)
    return source, lengths


def tensor_bytes(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().cpu().numpy().tobytes()


def fit_direction(features: list[torch.Tensor], labels: torch.Tensor, ridge: float):
    x = torch.cat(features, dim=0).double()
    y = labels.repeat(len(features)).double()
    mean = x.mean(0)
    variance = x.var(0, unbiased=False)
    positive = x[y == 1].mean(0)
    negative = x[y == 0].mean(0)
    weight = (positive - negative) / (variance + ridge)
    weight = weight / weight.norm().clamp_min(1e-12)
    raw = (x - mean) @ weight
    return mean, weight, fit_calibrator(raw, y)


def fit_calibrator(raw: torch.Tensor, labels: torch.Tensor):
    center = raw.mean()
    scale = raw.std(unbiased=False).clamp_min(1e-8)
    z = (raw - center) / scale
    parameters = torch.tensor([1.0, 0.0], dtype=torch.float64)
    for _ in range(30):
        logits = parameters[0] * z + parameters[1]
        probability = torch.sigmoid(logits)
        residual = probability - labels
        curvature = probability * (1.0 - probability)
        gradient = torch.stack(((residual * z).sum(), residual.sum()))
        hessian = torch.stack((
            torch.stack(((curvature * z.square()).sum(), (curvature * z).sum())),
            torch.stack(((curvature * z).sum(), curvature.sum())),
        )) + torch.eye(2, dtype=torch.float64) * 1e-6
        step = torch.linalg.solve(hessian, gradient)
        parameters -= step
        if float(step.abs().max()) < 1e-8:
            break
    return center, scale, parameters


def predict(model, features: torch.Tensor):
    mean, weight, calibrator = model
    center, scale, parameters = calibrator
    raw = (features.double() - mean) @ weight
    z = (raw - center) / scale
    logits = parameters[0] * z + parameters[1]
    return raw, logits, torch.sigmoid(logits)


def metrics(scores: torch.Tensor, logits: torch.Tensor, probability: torch.Tensor, labels: torch.Tensor):
    labels = labels.double()
    return {
        "auroc": f16.auc(scores, labels.long()),
        "bce": float(F.binary_cross_entropy_with_logits(logits, labels)),
        "brier": float((probability - labels).square().mean()),
        "probability_mean": float(probability.mean()),
        "finite": bool(torch.isfinite(scores).all() and torch.isfinite(logits).all()),
    }


def stable_permutation(size: int, identity: str) -> torch.Tensor:
    seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(size, generator=generator)


def macro(rows: list[dict], operator: str, stage: str, level: str, key: str) -> float:
    values = [
        float(row[key]) for row in rows
        if row["operator"] == operator and row["stage"] == stage and row["level"] == level
    ]
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    started = time.time()
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload, _, sp, model, pieces, eos, _, source_hash = load_runtime(
        Path(args.checkpoint), args.device,
    )
    f04.freeze_model(model)
    expected_state = payload["trainable_state_dict"]
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rows = []
    for row in manifest["rows"]:
        source_ids = sp.encode(row["zh"], out_type=int)
        if len(source_ids) > 30:
            raise ValueError(f"manifest tokenization drift for {row['id']}")
        rows.append({**row, "source_ids": source_ids})

    calibration_rows = [row for row in rows if row["split"] == "train"][:256]
    radii_source, radii_lengths = collate(calibration_rows, pieces, eos, args.device)
    with torch.no_grad():
        calibration_protocol = model.protocol(radii_source, radii_lengths, DEPTHS[0])
    calibration_mask = torch.ones(radii_source.shape[0], dtype=torch.bool)
    radii = f19.calibration_radii(calibration_protocol, calibration_mask)

    representations = {
        operator: {
            stage: {depth: {level: [] for level in LEVELS} for depth in DEPTHS}
            for stage in STAGES
        }
        for operator in f19.OPERATORS
    }
    hashers = {
        operator: {depth: {"base": hashlib.sha256(), "extra": hashlib.sha256()} for depth in DEPTHS}
        for operator in f19.OPERATORS
    }

    for depth in DEPTHS:
        for operator in f19.OPERATORS:
            with f19.routed_operator(operator, radii):
                for start in range(0, len(rows), args.batch_size):
                    batch = rows[start:start + args.batch_size]
                    source, lengths = collate(batch, pieces, eos, args.device)
                    with torch.no_grad():
                        protocol = model.protocol(source, lengths, depth)
                        stage_features = f15.extract_level_features(model, protocol)
                    for channel, _, _, slots in f19.channel_payload(protocol):
                        hashers[operator][depth][channel].update(tensor_bytes(slots))
                    for stage in STAGES:
                        representations[operator][stage][depth]["root"].append(stage_features[stage][0])
                        representations[operator][stage][depth]["leaf"].append(stage_features[stage][-1])
            for stage in STAGES:
                for level in LEVELS:
                    representations[operator][stage][depth][level] = torch.cat(
                        representations[operator][stage][depth][level], dim=0,
                    )

    slot_hashes = {
        operator: {
            str(depth): {channel: digest.hexdigest() for channel, digest in channels.items()}
            for depth, channels in depths.items()
        }
        for operator, depths in hashers.items()
    }
    slot_match = all(
        slot_hashes[operator][str(depth)] == slot_hashes["native_l2"][str(depth)]
        for operator in f19.OPERATORS for depth in DEPTHS
    )

    result_rows = []
    concepts = sorted({row["concept"] for row in rows})
    for operator in f19.OPERATORS:
        for stage in STAGES:
            views = [
                representations[operator][stage][depth][level]
                for depth in DEPTHS for level in LEVELS
            ]
            for concept in concepts:
                families = sorted({row["family"] for row in rows if row["concept"] == concept})
                for held_out in families:
                    train_indices = [
                        index for index, row in enumerate(rows)
                        if row["concept"] == concept and row["family"] != held_out and row["split"] == "train"
                    ]
                    test_indices = [
                        index for index, row in enumerate(rows)
                        if row["concept"] == concept and row["family"] == held_out and row["split"] == "eval"
                    ]
                    train_labels = torch.tensor([rows[index]["focal_label"] for index in train_indices])
                    test_labels = torch.tensor([rows[index]["focal_label"] for index in test_indices])
                    shared = fit_direction([view[train_indices] for view in views], train_labels, args.ridge)

                    shuffled_labels = train_labels[stable_permutation(
                        len(train_indices), f"f19-label:{concept}:{held_out}",
                    )]
                    shuffled = fit_direction(
                        [view[train_indices] for view in views], shuffled_labels, args.ridge,
                    )
                    for depth in DEPTHS:
                        depth_train = [
                            representations[operator][stage][depth][level][train_indices]
                            for level in LEVELS
                        ]
                        shared_mean, shared_weight, _ = shared
                        train_raw = torch.cat([
                            (value.double() - shared_mean) @ shared_weight for value in depth_train
                        ])
                        depth_labels = train_labels.repeat(len(LEVELS)).double()
                        depth_calibrator = fit_calibrator(train_raw, depth_labels)
                        depth_model = shared_mean, shared_weight, depth_calibrator
                        for level in LEVELS:
                            feature = representations[operator][stage][depth][level][test_indices]
                            scores, logits, probability = predict(shared, feature)
                            row_metrics = metrics(scores, logits, probability, test_labels)
                            _, _, depth_probability = predict(depth_model, feature)
                            _, shuffled_logits, shuffled_probability = predict(shuffled, feature)
                            shuffled_scores, _, _ = predict(shuffled, feature)
                            shuffled_metrics = metrics(
                                shuffled_scores, shuffled_logits, shuffled_probability, test_labels,
                            )
                            permutation = stable_permutation(
                                len(test_indices), f"f19-parent:{concept}:{held_out}:{depth}:{level}",
                            )
                            perm_scores, perm_logits, perm_probability = predict(shared, feature[permutation])
                            perm_metrics = metrics(
                                perm_scores, perm_logits, perm_probability, test_labels,
                            )
                            result_rows.append({
                                "operator": operator,
                                "stage": stage,
                                "concept": concept,
                                "held_out_family": held_out,
                                "depth": depth,
                                "level": level,
                                "train_examples": len(train_indices),
                                "test_examples": len(test_indices),
                                **row_metrics,
                                "depth_calibrated_brier": float((depth_probability - test_labels).square().mean()),
                                "depth_calibrated_bce": float(F.binary_cross_entropy(
                                    depth_probability.clamp(1e-7, 1 - 1e-7), test_labels.double(),
                                )),
                                "shuffled_train_auroc": shuffled_metrics["auroc"],
                                "parent_shuffle_auroc": perm_metrics["auroc"],
                            })

    finite = all(bool(row["finite"]) for row in result_rows)
    shared_root = {
        operator: {
            stage: {
                "auroc": macro(result_rows, operator, stage, "root", "auroc"),
                "bce": macro(result_rows, operator, stage, "root", "bce"),
                "brier": macro(result_rows, operator, stage, "root", "brier"),
                "depth_calibrated_bce": macro(
                    result_rows, operator, stage, "root", "depth_calibrated_bce",
                ),
                "shuffled_train_auroc": macro(
                    result_rows, operator, stage, "root", "shuffled_train_auroc",
                ),
                "parent_shuffle_auroc": macro(
                    result_rows, operator, stage, "root", "parent_shuffle_auroc",
                ),
            }
            for stage in STAGES
        }
        for operator in f19.OPERATORS
    }
    native = shared_root["native_l2"]["fold"]
    alternatives = [shared_root[name]["fold"] for name in ("support_mean", "reference_radius")]
    best_bce_reduction = max((native["bce"] - value["bce"]) / native["bce"] for value in alternatives)
    best_auc_gain = max(value["auroc"] - native["auroc"] for value in alternatives)
    gates = {
        "O0_identical_protocol_slots": slot_match,
        "O1_finite": finite,
        "O2_frozen_checkpoint": f04.frozen_exact(model, expected_state),
        "P3_shared_target_root_improves": best_auc_gain >= 0.03 or best_bce_reduction >= 0.05,
    }
    summary = {
        "claim": CLAIM,
        "scope": "frozen F18 manifest leave-one-family-out shared cross-depth semantic readout",
        "host": os.uname().nodename,
        "checkpoint": args.checkpoint,
        "checkpoint_state_sha256": payload["trainable_state_sha256"],
        "source_state_sha256": source_hash,
        "manifest": args.manifest,
        "manifest_sha256": manifest["sha256"],
        "rows": len(rows),
        "concepts": concepts,
        "family_count": len({(row["concept"], row["family"]) for row in rows}),
        "calibration_radius_by_width": {str(key): value for key, value in radii.items()},
        "slot_sha256": slot_hashes,
        "shared_root_macro": shared_root,
        "best_fold_auroc_gain": best_auc_gain,
        "best_fold_bce_reduction_fraction": best_bce_reduction,
        "gates": gates,
        "seconds": time.time() - started,
        "boundary": (
            "Frozen linear readout only. This does not establish translation quality, parent losslessness, "
            "or authorize replacing the production FOLD."
        ),
    }
    write_csv(output / "family_results.csv", result_rows)
    write_json(output / "summary.json", summary)
    (output / "README.md").write_text(
        "\n".join([
            f"# {CLAIM} semantic readout", "",
            f"- Scope: `{summary['scope']}`",
            f"- Rows/families: `{len(rows)}/{summary['family_count']}`",
            f"- Gates: `{gates}`",
            f"- Shared root macro: `{shared_root}`",
            f"- Runtime seconds: `{summary['seconds']:.2f}`", "",
            summary["boundary"],
        ]) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
