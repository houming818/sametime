#!/usr/bin/env python3
"""Test predictive-entropy annealing in an exact oracle and a frozen TreeHeap."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

import s3_filter_guided_theta_calibration_f04 as f04
import s3_treeheap_dimensional_semantic_read_f19 as f19_read
import s3_treeheap_root_signal_recoverability_f15 as f15
from treeheap_epoch_translate_cli import DEPTHS, load_runtime


CLAIM = "S3-TREEHEAP-PREDICTIVE-ENTROPY-ANNEALING-F20"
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


def entropy(probability: torch.Tensor) -> torch.Tensor:
    probability = probability.clamp(1e-12, 1.0 - 1e-12)
    return -(probability * probability.log() + (1.0 - probability) * (1.0 - probability).log())


def multiclass_metrics(probability: torch.Tensor, labels: torch.Tensor) -> dict:
    chosen = probability[torch.arange(labels.shape[0]), labels].clamp_min(1e-12)
    one_hot = F.one_hot(labels, probability.shape[-1]).to(probability.dtype)
    return {
        "nll": float(-chosen.log().mean()),
        "entropy": float(-(probability.clamp_min(1e-12) * probability.clamp_min(1e-12).log()).sum(-1).mean()),
        "brier": float((probability - one_hot).square().sum(-1).mean()),
        "accuracy": float((probability.argmax(-1) == labels).float().mean()),
    }


def reduce_evidence(evidence: torch.Tensor, mode: str) -> torch.Tensor:
    nodes = evidence
    while nodes.shape[1] > 1:
        if nodes.shape[1] % 2:
            raise ValueError("oracle evidence count must remain even")
        left, right = nodes[:, 0::2], nodes[:, 1::2]
        if mode == "bayes_add":
            nodes = left + right
        elif mode == "native_l2":
            nodes = (left + right) / math.sqrt(2.0)
        elif mode == "pair_mean":
            nodes = (left + right) / 2.0
        else:
            raise ValueError(mode)
    return nodes[:, 0]


def run_oracle(seed: int, samples: int) -> tuple[list[dict], dict]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    classes = 8
    maximum = 16
    correctness = 0.62
    likelihood = torch.full(
        (classes, classes), (1.0 - correctness) / (classes - 1), dtype=torch.float64,
    )
    likelihood[torch.arange(classes), torch.arange(classes)] = correctness
    labels = torch.randint(classes, (samples,), generator=generator)
    observations = torch.multinomial(
        likelihood[labels], maximum, replacement=True, generator=generator,
    )
    log_likelihood = likelihood.log()
    leaf_evidence = log_likelihood[:, observations].permute(1, 2, 0).contiguous()
    log_prior = torch.full((classes,), -math.log(classes), dtype=torch.float64)
    rows = []
    exact_errors = []
    for count in (1, 2, 4, 8, 16):
        leaves = leaf_evidence[:, :count]
        exact_logits = log_prior + leaves.sum(1)
        exact_probability = exact_logits.softmax(-1)
        for mode in ("bayes_add", "native_l2", "pair_mean"):
            folded = reduce_evidence(leaves, mode)
            probability = (log_prior + folded).softmax(-1)
            values = multiclass_metrics(probability, labels)
            kl = (
                exact_probability
                * (exact_probability.clamp_min(1e-12).log() - probability.clamp_min(1e-12).log())
            ).sum(-1).mean()
            maximum_error = float((probability - exact_probability).abs().max())
            rows.append({
                "mode": mode,
                "evidence_count": count,
                **values,
                "kl_to_exact": float(kl),
                "max_probability_error": maximum_error,
            })
            if mode == "bayes_add":
                exact_errors.append(maximum_error)

    exact_rows = [row for row in rows if row["mode"] == "bayes_add"]
    nll_monotone = all(
        exact_rows[index + 1]["nll"] <= exact_rows[index]["nll"]
        for index in range(len(exact_rows) - 1)
    )
    entropy_monotone = all(
        exact_rows[index + 1]["entropy"] <= exact_rows[index]["entropy"]
        for index in range(len(exact_rows) - 1)
    )
    summary = {
        "classes": classes,
        "samples": samples,
        "observation_correctness": correctness,
        "rows": rows,
        "gates": {
            "O0_exact_fold_closure": max(exact_errors) <= 1e-12,
            "P0_expected_true_nll_nonincreasing": nll_monotone,
            "P1_expected_predictive_entropy_nonincreasing": entropy_monotone,
        },
        "boundary": (
            "This is an exact conditional-independence oracle. It validates the measurement and "
            "log-evidence addition law, not the learned language representation."
        ),
    }
    return rows, summary


def extract_representations(model, rows, pieces, eos, batch_size, device):
    output = {
        stage: {depth: None for depth in DEPTHS}
        for stage in STAGES
    }
    for depth in DEPTHS:
        collected = {stage: None for stage in STAGES}
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            source, lengths = f19_read.collate(batch, pieces, eos, device)
            with torch.no_grad():
                features = f15.extract_level_features(model, model.protocol(source, lengths, depth))
            for stage in STAGES:
                if collected[stage] is None:
                    collected[stage] = [[] for _ in features[stage]]
                for level, value in enumerate(features[stage]):
                    collected[stage][level].append(value)
        for stage in STAGES:
            output[stage][depth] = [torch.cat(parts, dim=0) for parts in collected[stage]]
    return output


def binary_metrics(scores, logits, probability, labels) -> dict:
    labels = labels.double()
    return {
        "auroc": f19_read.f16.auc(scores, labels.long()),
        "bce": float(F.binary_cross_entropy_with_logits(logits, labels)),
        "brier": float((probability - labels).square().mean()),
        "predictive_entropy": float(entropy(probability).mean()),
        "confidence": float((probability - 0.5).abs().mul(2.0).mean()),
        "finite": bool(torch.isfinite(scores).all() and torch.isfinite(logits).all()),
    }


def aggregate(rows: list[dict]) -> list[dict]:
    buckets = {}
    for row in rows:
        key = row["stage"], row["depth"], row["level"], row["distance_from_leaf"]
        buckets.setdefault(key, []).append(row)
    result = []
    for (stage, depth, level, distance), values in sorted(buckets.items()):
        result.append({
            "stage": stage,
            "depth": depth,
            "level": level,
            "distance_from_leaf": distance,
            "groups": len(values),
            **{
                key: sum(float(row[key]) for row in values) / len(values)
                for key in (
                    "auroc", "bce", "brier", "predictive_entropy", "confidence",
                    "shuffled_train_auroc", "parent_shuffle_auroc",
                )
            },
        })
    return result


def endpoint(summary_rows: list[dict], stage: str, which: str) -> dict:
    selected = []
    for row in summary_rows:
        is_endpoint = row["level"] == 0 if which == "root" else row["distance_from_leaf"] == 0
        if row["stage"] == stage and is_endpoint:
            selected.append(row)
    if not selected:
        raise ValueError(f"missing {stage}/{which}")
    return {
        key: sum(float(row[key]) for row in selected) / len(selected)
        for key in ("auroc", "bce", "brier", "predictive_entropy", "confidence")
    }


def monotone_fraction(rows: list[dict], stage: str, metric: str) -> float:
    buckets = {}
    for row in rows:
        if row["stage"] != stage:
            continue
        key = row["concept"], row["held_out_family"], row["depth"]
        buckets.setdefault(key, []).append(row)
    passed = total = 0
    for values in buckets.values():
        values.sort(key=lambda row: row["distance_from_leaf"])
        for left, right in zip(values, values[1:]):
            passed += float(right[metric]) <= float(left[metric])
            total += 1
    return passed / max(1, total)


def run_checkpoint(args, output: Path) -> dict:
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

    representations = extract_representations(
        model, rows, pieces, eos, args.batch_size, args.device,
    )
    results = []
    concepts = sorted({row["concept"] for row in rows})
    for stage in STAGES:
        views = [
            feature
            for depth in DEPTHS
            for feature in representations[stage][depth]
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
                shared = f19_read.fit_direction(
                    [view[train_indices] for view in views], train_labels, args.ridge,
                )
                shuffled_labels = train_labels[f19_read.stable_permutation(
                    len(train_indices), f"f20-label:{stage}:{concept}:{held_out}",
                )]
                shuffled = f19_read.fit_direction(
                    [view[train_indices] for view in views], shuffled_labels, args.ridge,
                )
                for depth in DEPTHS:
                    levels = representations[stage][depth]
                    for level, all_features in enumerate(levels):
                        features = all_features[test_indices]
                        scores, logits, probability = f19_read.predict(shared, features)
                        values = binary_metrics(scores, logits, probability, test_labels)
                        shuffled_scores, shuffled_logits, shuffled_probability = f19_read.predict(
                            shuffled, features,
                        )
                        shuffled_values = binary_metrics(
                            shuffled_scores, shuffled_logits, shuffled_probability, test_labels,
                        )
                        permutation = f19_read.stable_permutation(
                            len(test_indices), f"f20-parent:{stage}:{concept}:{held_out}:{depth}:{level}",
                        )
                        perm_scores, perm_logits, perm_probability = f19_read.predict(
                            shared, features[permutation],
                        )
                        perm_values = binary_metrics(
                            perm_scores, perm_logits, perm_probability, test_labels,
                        )
                        results.append({
                            "stage": stage,
                            "concept": concept,
                            "held_out_family": held_out,
                            "depth": depth,
                            "level": level,
                            "distance_from_leaf": len(levels) - 1 - level,
                            "train_examples": len(train_indices),
                            "test_examples": len(test_indices),
                            **values,
                            "shuffled_train_auroc": shuffled_values["auroc"],
                            "parent_shuffle_auroc": perm_values["auroc"],
                        })

    aggregate_rows = aggregate(results)
    endpoints = {
        stage: {
            "leaf": endpoint(aggregate_rows, stage, "leaf"),
            "root": endpoint(aggregate_rows, stage, "root"),
        }
        for stage in STAGES
    }
    deltas = {}
    for stage in STAGES:
        leaf, root = endpoints[stage]["leaf"], endpoints[stage]["root"]
        deltas[stage] = {
            "root_minus_leaf_auroc": root["auroc"] - leaf["auroc"],
            "root_minus_leaf_bce": root["bce"] - leaf["bce"],
            "root_minus_leaf_entropy": root["predictive_entropy"] - leaf["predictive_entropy"],
            "bce_nonincrease_fraction": monotone_fraction(results, stage, "bce"),
            "entropy_nonincrease_fraction": monotone_fraction(results, stage, "predictive_entropy"),
        }
    fold_leaf, fold_root = endpoints["fold"]["leaf"], endpoints["fold"]["root"]
    read_leaf, read_root = endpoints["read_facing"]["leaf"], endpoints["read_facing"]["root"]
    shuffled_aurocs = [float(row["shuffled_train_auroc"]) for row in aggregate_rows]
    gates = {
        "O0_finite": all(bool(row["finite"]) for row in results),
        "O1_frozen_checkpoint": f04.frozen_exact(model, expected_state),
        "O2_label_shuffle_near_chance": abs(sum(shuffled_aurocs) / len(shuffled_aurocs) - 0.5) <= 0.08,
        "P2_fold_effective_annealing": (
            fold_root["bce"] <= fold_leaf["bce"] * 0.98
            and fold_root["predictive_entropy"] <= fold_leaf["predictive_entropy"] - 0.005
            and fold_root["auroc"] >= fold_leaf["auroc"] - 0.01
        ),
        "P3_read_effective_annealing": (
            read_root["bce"] <= read_leaf["bce"] * 0.98
            and read_root["predictive_entropy"] <= read_leaf["predictive_entropy"] - 0.005
            and read_root["auroc"] >= read_leaf["auroc"] - 0.01
        ),
        "P4_fold_majority_adjacent_steps": (
            deltas["fold"]["bce_nonincrease_fraction"] >= 0.60
            and deltas["fold"]["entropy_nonincrease_fraction"] >= 0.60
        ),
    }
    write_csv(output / "checkpoint_family_levels.csv", results)
    write_csv(output / "checkpoint_level_macro.csv", aggregate_rows)
    summary = {
        "checkpoint": args.checkpoint,
        "checkpoint_state_sha256": payload["trainable_state_sha256"],
        "source_state_sha256": source_hash,
        "manifest": args.manifest,
        "manifest_sha256": manifest["sha256"],
        "rows": len(rows),
        "concepts": concepts,
        "family_count": len({(row["concept"], row["family"]) for row in rows}),
        "depths": list(DEPTHS),
        "head_contract": "one frozen diagonal-LDA direction and calibrator shared across every depth and level within each stage",
        "endpoints": endpoints,
        "deltas": deltas,
        "gates": gates,
        "boundary": (
            "Protocol leaves are learned, potentially overlapping slots that already observe the source tree. "
            "This diagnoses the current architecture but is not a token-by-token conditional-entropy proof."
        ),
    }
    write_json(output / "checkpoint_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--manifest")
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--oracle-seed", type=int, default=13101)
    parser.add_argument("--oracle-samples", type=int, default=50000)
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.manifest):
        raise ValueError("--checkpoint and --manifest must be supplied together")

    started = time.time()
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    oracle_rows, oracle_summary = run_oracle(args.oracle_seed, args.oracle_samples)
    write_csv(output / "oracle_results.csv", oracle_rows)
    write_json(output / "oracle_summary.json", oracle_summary)
    checkpoint_summary = run_checkpoint(args, output) if args.checkpoint else None
    summary = {
        "claim": CLAIM,
        "host": os.uname().nodename,
        "oracle": oracle_summary,
        "checkpoint": checkpoint_summary,
        "seconds": time.time() - started,
        "interpretation_rule": (
            "Lower predictive entropy counts as effective annealing only when true-label NLL/BCE also "
            "improves; otherwise it is wrong confident collapse."
        ),
    }
    write_json(output / "summary.json", summary)
    (output / "README.md").write_text(
        "\n".join((
            f"# {CLAIM}", "",
            f"- Oracle gates: `{oracle_summary['gates']}`",
            f"- Checkpoint gates: `{checkpoint_summary['gates'] if checkpoint_summary else 'not run'}`",
            f"- Runtime seconds: `{summary['seconds']:.2f}`", "",
            summary["interpretation_rule"],
        )) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
