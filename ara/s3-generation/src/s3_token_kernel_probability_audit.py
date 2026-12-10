#!/usr/bin/env python3
"""Retrospective probability audit for the trained C08 read adapters."""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s3_token_kernel_receptive_field_growth as c08  # noqa: E402
import s3_treeheap_butterfly_bilingual_full as corpus  # noqa: E402


AUDIT = "S3-TREEHEAP-TOKEN-KERNEL-PROBABILITY-AUDIT-A01"
ARMS = ("k1", "k3", "k7")
SEEDS = (9401, 9402, 9403)


def empty_stats():
    return defaultdict(float)


def add(stats, key, values):
    stats[key] += float(values.sum())


def token_text(sp, token: int, pieces: int, pad: int, direction_ids):
    if token == pad:
        return "<pad>"
    for name, value in direction_ids.items():
        if token == value:
            return f"<{name}>"
    if 0 <= token < pieces:
        return sp.id_to_piece(token)
    return f"<id:{token}>"


def top_candidates(probability, sp, pieces, pad, direction_ids, count=8):
    values, indices = probability.topk(min(count, probability.shape[-1]))
    return [
        {
            "piece": token_text(sp, int(index), pieces, pad, direction_ids),
            "probability": float(value),
        }
        for value, index in zip(values.cpu(), indices.cpu())
    ]


def js_divergence(log_p, log_q):
    p, q = log_p.exp(), log_q.exp()
    m = 0.5 * (p + q)
    log_m = m.clamp_min(1e-30).log()
    return 0.5 * (
        (p * (log_p - log_m)).sum(-1)
        + (q * (log_q - log_m)).sum(-1)
    )


def decode_ids(sp, ids, eos, pieces):
    return sp.decode(corpus.clean([int(value) for value in ids], eos, pieces))


def load_models(base_model, args, seed):
    models = {}
    for arm in ARMS:
        model = c08.KernelGrowthModel(base_model, args.rank, arm).to(args.device)
        path = Path(args.evidence_dir) / f"seed_{seed}" / arm / "adapter.pt"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["arm"] != arm or int(payload["seed"]) != seed:
            raise RuntimeError(f"adapter metadata mismatch: {path}")
        model.kernel.load_state_dict(payload["state_dict"], strict=True)
        model.eval()
        models[arm] = model
    return models


@torch.no_grad()
def greedy_from_states(model, levels, masks, bos, eos, pieces, max_output):
    deltas = model.kernel.delta_levels(levels, masks, "native")
    decoder = model.base.decoder
    hidden = levels[0].new_zeros((levels[0].shape[0], decoder.hidden))
    previous = torch.full(
        (levels[0].shape[0],), bos, dtype=torch.long, device=levels[0].device,
    )
    output, entropies, candidates = [], [], []
    for _ in range(max_output):
        context, _ = model.read(hidden, levels, masks, deltas)
        hidden = decoder.cell(
            torch.cat((decoder.embedding(previous), context), dim=-1), hidden,
        )
        logits = decoder.output(torch.cat((hidden, context), dim=-1))
        log_probability = F.log_softmax(logits.float(), dim=-1)
        probability = log_probability.exp()
        previous = probability.argmax(-1)
        output.append(int(previous[0]))
        entropies.append(float(-(probability * log_probability).sum(-1)[0]))
        candidates.append(top_candidates(
            probability[0], model.audit_sp, pieces, model.audit_pad,
            model.audit_direction_ids, count=5,
        ))
        if int(previous[0]) == eos:
            break
    return output, entropies, candidates


def common_prefix(outputs):
    count = 0
    for values in zip(*(outputs[arm] for arm in ARMS)):
        if len(set(values)) != 1:
            break
        count += 1
    return count


@torch.no_grad()
def run(args):
    (
        _checkpoint, sp, pieces, eos, bos, pad, direction_ids,
        vocab, base_model, eval_rows,
    ) = c08.build_context(args)
    base_model = base_model.to(args.device).eval()
    groups = {
        name: [empty_stats() for _ in range(args.position_bins)]
        for name in ("all", "en2zh", "zh2en")
    }
    examples = []
    free_outputs = []

    for seed in SEEDS:
        models = load_models(base_model, args, seed)
        for model in models.values():
            model.audit_sp = sp
            model.audit_pad = pad
            model.audit_direction_ids = direction_ids

        for batch in c08.batches(eval_rows[:], args, 117):
            source, length, target = corpus.collate(batch, pad, args.device)
            levels, masks = models["k1"].states(source, length)
            logits = {
                arm: models[arm].teacher_from_states(
                    levels, masks, target, bos, "native",
                )[0].float()
                for arm in ARMS
            }
            log_probability = {
                arm: F.log_softmax(logits[arm], dim=-1) for arm in ARMS
            }
            probability = {arm: log_probability[arm].exp() for arm in ARMS}
            entropy = {
                arm: -(probability[arm] * log_probability[arm]).sum(-1)
                for arm in ARMS
            }
            nll = {
                arm: -log_probability[arm].gather(-1, target[..., None]).squeeze(-1)
                for arm in ARMS
            }
            target_probability = {
                arm: probability[arm].gather(-1, target[..., None]).squeeze(-1)
                for arm in ARMS
            }
            top1 = {arm: logits[arm].argmax(-1) for arm in ARMS}
            js_17 = js_divergence(log_probability["k1"], log_probability["k7"])
            js_13 = js_divergence(log_probability["k1"], log_probability["k3"])
            valid = target.ne(pad) & target.ne(eos)
            token_lengths = valid.sum(1).clamp_min(1)
            positions = torch.arange(target.shape[1], device=target.device)[None]
            position_bins = torch.minimum(
                positions * args.position_bins // token_lengths[:, None],
                torch.full_like(positions, args.position_bins - 1),
            )

            for group_name in groups:
                row_mask = torch.tensor(
                    [group_name == "all" or row[2] == group_name for row in batch],
                    device=target.device,
                )[:, None]
                for position_bin in range(args.position_bins):
                    selected = valid & row_mask & position_bins.eq(position_bin)
                    count = int(selected.sum())
                    if not count:
                        continue
                    stats = groups[group_name][position_bin]
                    stats["count"] += count
                    for arm in ARMS:
                        add(stats, f"entropy_{arm}", entropy[arm][selected])
                        add(stats, f"nll_{arm}", nll[arm][selected])
                        add(stats, f"target_probability_{arm}", target_probability[arm][selected])
                    add(stats, "js_k1_k7", js_17[selected])
                    add(stats, "js_k1_k3", js_13[selected])
                    add(stats, "top1_agreement_k1_k7", top1["k1"].eq(top1["k7"])[selected])
                    add(stats, "top1_agreement_k1_k3", top1["k1"].eq(top1["k3"])[selected])

            score = (entropy["k7"] - entropy["k1"]) + 4.0 * js_17
            score = score.masked_fill(~valid, -1e9)
            take = min(args.examples_per_batch, int(valid.sum()))
            if take:
                values, flat_indices = score.reshape(-1).topk(take)
                for value, flat_index in zip(values, flat_indices):
                    if float(value) <= 0:
                        continue
                    row_index = int(flat_index) // target.shape[1]
                    position = int(flat_index) % target.shape[1]
                    row = batch[row_index]
                    zh, en = row[3]
                    source_text, reference = (en, zh) if row[2] == "en2zh" else (zh, en)
                    entry = {
                        "score": float(value),
                        "seed": seed,
                        "direction": row[2],
                        "source": source_text,
                        "reference": reference,
                        "gold_prefix": decode_ids(sp, target[row_index, :position].cpu(), eos, pieces),
                        "gold_piece": token_text(
                            sp, int(target[row_index, position]), pieces, pad, direction_ids,
                        ),
                        "position": position,
                        "relative_position": position / max(1, int(token_lengths[row_index])),
                        "entropy_k1": float(entropy["k1"][row_index, position]),
                        "entropy_k7": float(entropy["k7"][row_index, position]),
                        "js_k1_k7": float(js_17[row_index, position]),
                        "k1": top_candidates(
                            probability["k1"][row_index, position], sp, pieces, pad,
                            direction_ids,
                        ),
                        "k7": top_candidates(
                            probability["k7"][row_index, position], sp, pieces, pad,
                            direction_ids,
                        ),
                    }
                    examples.append(entry)

        if seed == args.generation_seed:
            for row in eval_rows[: args.generation_examples]:
                source, length, _target = corpus.collate([row], pad, args.device)
                levels, masks = models["k1"].states(source, length)
                outputs, entropies, candidates = {}, {}, {}
                for arm in ARMS:
                    output, local_entropy, local_candidates = greedy_from_states(
                        models[arm], levels, masks, bos, eos, pieces, args.max_output,
                    )
                    outputs[arm] = output
                    entropies[arm] = local_entropy
                    candidates[arm] = local_candidates
                zh, en = row[3]
                source_text, reference = (en, zh) if row[2] == "en2zh" else (zh, en)
                prefix = common_prefix(outputs)
                free_outputs.append({
                    "seed": seed,
                    "direction": row[2],
                    "source": source_text,
                    "reference": reference,
                    "common_prefix_pieces": prefix,
                    "outputs": {
                        arm: decode_ids(sp, outputs[arm], eos, pieces) for arm in ARMS
                    },
                    "mean_entropy": {
                        arm: sum(entropies[arm]) / max(1, len(entropies[arm])) for arm in ARMS
                    },
                    "first_divergence_candidates": {
                        arm: candidates[arm][prefix] if prefix < len(candidates[arm]) else []
                        for arm in ARMS
                    },
                })

        del models
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def finalize(stats):
        count = stats.get("count", 0.0)
        result = {"count": int(count)}
        for key, value in stats.items():
            if key != "count":
                result[key] = value / max(1.0, count)
        result["entropy_delta_k7_minus_k1"] = (
            result.get("entropy_k7", 0.0) - result.get("entropy_k1", 0.0)
        )
        result["nll_delta_k7_minus_k1"] = (
            result.get("nll_k7", 0.0) - result.get("nll_k1", 0.0)
        )
        return result

    position_summary = {
        name: [finalize(stats) for stats in bins] for name, bins in groups.items()
    }
    all_bins = position_summary["all"]
    early = all_bins[: max(1, args.position_bins // 4)]
    late = all_bins[-max(1, args.position_bins // 4):]

    def weighted(rows, key):
        total = sum(row["count"] for row in rows)
        return sum(row["count"] * row.get(key, 0.0) for row in rows) / max(1, total)

    trend = {
        "early_entropy_delta_k7_minus_k1": weighted(early, "entropy_delta_k7_minus_k1"),
        "late_entropy_delta_k7_minus_k1": weighted(late, "entropy_delta_k7_minus_k1"),
        "early_js_k1_k7": weighted(early, "js_k1_k7"),
        "late_js_k1_k7": weighted(late, "js_k1_k7"),
        "early_top1_agreement_k1_k7": weighted(early, "top1_agreement_k1_k7"),
        "late_top1_agreement_k1_k7": weighted(late, "top1_agreement_k1_k7"),
    }
    trend["descriptive_prefix_stable_suffix_spread"] = bool(
        trend["late_js_k1_k7"] > trend["early_js_k1_k7"]
        and trend["late_top1_agreement_k1_k7"] < trend["early_top1_agreement_k1_k7"]
        and trend["late_entropy_delta_k7_minus_k1"]
        > trend["early_entropy_delta_k7_minus_k1"]
    )

    examples = heapq.nlargest(args.max_candidate_examples, examples, key=lambda row: row["score"])
    summary = {
        "audit": AUDIT,
        "status": "retrospective_observation",
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "eval_rows_per_seed": len(eval_rows),
        "position_bins": args.position_bins,
        "teacher_forced_position_summary": position_summary,
        "trend": trend,
        "candidate_examples": examples,
        "free_generation": free_outputs,
        "boundary": (
            "Exploratory audit of existing adapters. Higher entropy or coherent top-k "
            "sets alone do not prove Bayesian reasoning or logic."
        ),
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "event": "audit_complete",
        "trend": trend,
        "candidate_examples": len(examples),
        "free_generation_examples": len(free_outputs),
    }, ensure_ascii=False, indent=2), flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="ara/s3-generation/evidence/s3_treeheap_butterfly_bilingual_full/checkpoint_best.pt")
    p.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    p.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    p.add_argument("--evidence-dir", default="ara/s3-generation/evidence/s3_token_kernel_receptive_field_growth")
    p.add_argument("--output-dir", default="ara/s3-generation/evidence/s3_token_kernel_probability_audit")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--eval-pairs", type=int, default=128)
    p.add_argument("--eval-scan", type=int, default=3_000_000)
    p.add_argument("--max-content", type=int, default=253)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--heap-width", type=int, default=256)
    p.add_argument("--coupling-scale", type=float, default=0.25)
    p.add_argument("--batch-32", type=int, default=64)
    p.add_argument("--batch-64", type=int, default=32)
    p.add_argument("--batch-128", type=int, default=16)
    p.add_argument("--batch-256", type=int, default=8)
    p.add_argument("--position-bins", type=int, default=8)
    p.add_argument("--examples-per-batch", type=int, default=2)
    p.add_argument("--max-candidate-examples", type=int, default=20)
    p.add_argument("--generation-seed", type=int, default=9401)
    p.add_argument("--generation-examples", type=int, default=8)
    p.add_argument("--max-output", type=int, default=64)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
