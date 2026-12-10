#!/usr/bin/env python3
"""C08: equal-capacity growth of a frozen token readout over TreeHeap paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_lifting_pump_wmt as lifting  # noqa: E402
import s3_treeheap_butterfly_bilingual_full as corpus  # noqa: E402
import s3_treeheap_canonical_view_ratio as checkpoint_api  # noqa: E402


CLAIM = "S3-TREEHEAP-TOKEN-KERNEL-GROWTH-C08"
ARMS = ("k1", "k3", "k7")
SEEDS = (9401, 9402, 9403)
EXPECTED_CHECKPOINT = "821ce8123d78817b37ff8f0a68458fd59427a7af555f93c7c87c297f28861c1d"
SLOT_PATHS = {
    "k1": ((0, 0),) * 7,
    "k3": ((0, 0), (1, 0), (1, 1), (0, 0), (1, 0), (1, 1), (0, 0)),
    "k7": ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (2, 3)),
}


def digest(path: str | Path) -> str:
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def grad_norm(parameters: Iterable[torch.Tensor]) -> float:
    local = list(parameters)
    total = torch.zeros((), device=local[0].device)
    for parameter in local:
        if parameter.grad is not None:
            total = total + parameter.grad.detach().float().square().sum()
    return float(total.sqrt())


class RelativePathKernel(nn.Module):
    """Seven equal-capacity low-rank slots assigned to relative heap paths."""

    def __init__(self, dim: int, rank: int, arm: str):
        super().__init__()
        if arm not in SLOT_PATHS:
            raise ValueError(arm)
        self.arm = arm
        self.paths = SLOT_PATHS[arm]
        self.down = nn.Parameter(torch.empty(7, dim, rank))
        self.up = nn.Parameter(torch.zeros(7, rank, dim))
        for slot in range(7):
            nn.init.xavier_uniform_(self.down[slot])

    def transform(self, slot: int, state: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(state @ self.down[slot])
        return hidden @ self.up[slot]

    def delta_levels(
        self,
        levels: Sequence[torch.Tensor],
        masks: Sequence[torch.Tensor],
        intervention: str = "native",
    ) -> list[torch.Tensor]:
        if intervention == "off":
            return [torch.zeros_like(level) for level in levels]
        if intervention not in {"native", "mirror", "wrong_sample"}:
            raise ValueError(intervention)
        output = []
        for anchor_depth, anchor in enumerate(levels):
            batch, width, _ = anchor.shape
            delta = torch.zeros_like(anchor)
            for slot, (relative_depth, offset) in enumerate(self.paths):
                target_depth = anchor_depth + relative_depth
                if target_depth >= len(levels):
                    continue
                local_offset = offset
                if intervention == "mirror" and relative_depth:
                    local_offset = (1 << relative_depth) - 1 - offset
                descendants = levels[target_depth].reshape(
                    batch, width, 1 << relative_depth, anchor.shape[-1],
                )[:, :, local_offset]
                valid = masks[target_depth].reshape(
                    batch, width, 1 << relative_depth,
                )[:, :, local_offset]
                if intervention == "wrong_sample" and batch > 1:
                    descendants = descendants.roll(1, dims=0)
                    valid = valid.roll(1, dims=0)
                delta = delta + self.transform(slot, descendants) * valid[:, :, None]
            output.append(delta / math.sqrt(7.0))
        return output


class KernelGrowthModel(nn.Module):
    """Frozen C03 plus a zero-initialized addressed read adapter."""

    def __init__(self, base_model: nn.Module, rank: int, arm: str):
        super().__init__()
        self.base = base_model
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()
        dim = self.base.decoder.output.in_features - self.base.decoder.hidden
        self.kernel = RelativePathKernel(dim, rank, arm)

    def states(self, source, length):
        with torch.no_grad():
            _, _, _, levels, masks = self.base.encoder.states(source, length)
        return [row.detach() for row in levels], masks

    def read(self, hidden, levels, masks, deltas):
        decoder = self.base.decoder
        query = decoder.query(hidden)
        active = torch.ones((hidden.shape[0], 1), device=hidden.device)
        context = torch.zeros(
            (hidden.shape[0], levels[0].shape[-1]), device=hidden.device,
        )
        masses = []
        for depth, (nodes, valid) in enumerate(zip(levels, masks)):
            active = active * valid.to(active.dtype)
            last = depth == len(levels) - 1
            if last:
                stop_probability = torch.ones_like(active)
            else:
                depth_state = decoder.depth_embedding.weight[depth][None, None]
                q = query[:, None].expand_as(nodes)
                stop_probability = torch.sigmoid(
                    decoder.stop(torch.cat((q, nodes + depth_state), dim=-1)).squeeze(-1)
                )
            stopped = active * stop_probability
            context = context + (stopped[:, :, None] * (nodes + deltas[depth])).sum(1)
            masses.append(stopped.sum(1).mean())
            if last:
                break
            expand = active * (1.0 - stop_probability)
            children = levels[depth + 1].reshape(
                nodes.shape[0], nodes.shape[1], 2, nodes.shape[2],
            )
            child_valid = masks[depth + 1].reshape(nodes.shape[0], nodes.shape[1], 2)
            scores = (
                decoder.branch(hidden)[:, None, None] * children
            ).sum(-1) / math.sqrt(nodes.shape[-1])
            probability = F.softmax(scores.masked_fill(~child_valid, -1e9), dim=-1)
            active = (expand[:, :, None] * probability).reshape(nodes.shape[0], -1)
        return context, torch.stack(masses)

    def teacher_from_states(
        self, levels, masks, target: torch.Tensor, bos: int,
        intervention: str = "native",
    ):
        decoder = self.base.decoder
        deltas = self.kernel.delta_levels(levels, masks, intervention)
        hidden = levels[0].new_zeros((levels[0].shape[0], decoder.hidden))
        previous = torch.full(
            (levels[0].shape[0],), bos, device=levels[0].device, dtype=torch.long,
        )
        logits, routes = [], []
        for step in range(target.shape[1]):
            context, mass = self.read(hidden, levels, masks, deltas)
            hidden = decoder.cell(
                torch.cat((decoder.embedding(previous), context), dim=-1), hidden,
            )
            logits.append(decoder.output(torch.cat((hidden, context), dim=-1)))
            routes.append(mass)
            previous = target[:, step]
        return torch.stack(logits, dim=1), torch.stack(routes).mean(0)

    def teacher(self, source, length, target, bos, intervention="native"):
        levels, masks = self.states(source, length)
        return self.teacher_from_states(levels, masks, target, bos, intervention)


def build_context(args):
    checkpoint_hash = digest(args.checkpoint)
    if checkpoint_hash != EXPECTED_CHECKPOINT:
        raise RuntimeError(
            f"checkpoint hash mismatch: {checkpoint_hash} != {EXPECTED_CHECKPOINT}"
        )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    pieces, eos, bos = sp.get_piece_size(), sp.eos_id(), sp.bos_id()
    pad = pieces
    direction_ids = {"en2zh": pieces + 1, "zh2en": pieces + 2}
    vocab = pieces + 3
    model = checkpoint_api.make_model(checkpoint, args, vocab, pad)
    model.eval()
    eval_rows = corpus.read_eval_rows(args, sp, direction_ids, eos)["valid"]
    return checkpoint, sp, pieces, eos, bos, pad, direction_ids, vocab, model, eval_rows


def train_rows(args, checkpoint, sp, direction_ids, eos):
    maximum = args.start_line + args.train_lines
    blocks = corpus.iter_blocks(args.data, args.start_line, args.train_lines, maximum)
    item = next(blocks, None)
    if not item:
        raise RuntimeError("no training block")
    _, block = item
    local = argparse.Namespace(**vars(args))
    rows, counts = corpus.prepare_train_block(
        block, int(checkpoint.get("epoch", 0)), local, sp, direction_ids, eos,
    )
    if not rows:
        raise RuntimeError("no eligible training rows")
    return rows, counts


def batches(rows, args, seed):
    rng = random.Random(seed)
    yield from corpus.rows_to_batches(rows[:], args, rng)


@torch.no_grad()
def compare_frozen(model, batch, pad, bos):
    source, length, target = corpus.collate(batch, pad, next(model.parameters()).device)
    base_logits, _ = model.base.teacher(source, length, target, bos)
    native_logits, _ = model.teacher(source, length, target, bos, "native")
    off_logits, _ = model.teacher(source, length, target, bos, "off")
    return {
        "initial_native_max_abs": float((native_logits - base_logits).abs().max()),
        "off_max_abs": float((off_logits - base_logits).abs().max()),
    }


@torch.no_grad()
def evaluate(model, rows, args, pad, bos, vocab, intervention):
    loss_sum = 0.0
    token_count = 0
    route_sums = []
    route_counts = []
    for batch in batches(rows, args, 117):
        source, length, target = corpus.collate(batch, pad, args.device)
        logits, route = model.teacher(source, length, target, bos, intervention)
        loss_sum += float(F.cross_entropy(
            logits.reshape(-1, vocab), target.reshape(-1),
            ignore_index=pad, reduction="sum",
        ))
        token_count += int(target.ne(pad).sum())
        for depth, value in enumerate(route.detach().cpu()):
            if depth == len(route_sums):
                route_sums.append(0.0)
                route_counts.append(0)
            route_sums[depth] += float(value)
            route_counts[depth] += 1
    return {
        "nll": loss_sum / max(1, token_count),
        "tokens": token_count,
        "route": [total / count for total, count in zip(route_sums, route_counts)],
    }


def run_arm(args):
    if args.arm not in ARMS:
        raise ValueError("--arm required for action=arm")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    started = time.time()
    (
        checkpoint, sp, _pieces, eos, bos, pad, direction_ids,
        vocab, base_model, eval_rows,
    ) = build_context(args)
    model = KernelGrowthModel(base_model, args.rank, args.arm).to(args.device)
    rows, data_counts = train_rows(args, checkpoint, sp, direction_ids, eos)
    first_batch = next(batches(rows, args, args.seed))
    equivalence = compare_frozen(model, first_batch, pad, bos)
    if max(equivalence.values()) >= 1e-6:
        raise RuntimeError(f"zero-init equivalence failed: {equivalence}")

    before = evaluate(model, eval_rows, args, pad, bos, vocab, "native")
    optimizer = torch.optim.AdamW(model.kernel.parameters(), lr=args.lr, weight_decay=1e-5)
    trace = []
    updates = 0
    last_grad = 0.0
    model.kernel.train()
    for batch in batches(rows, args, args.seed):
        source, length, target = corpus.collate(batch, pad, args.device)
        logits, _ = model.teacher(source, length, target, bos, "native")
        loss = F.cross_entropy(
            logits.reshape(-1, vocab), target.reshape(-1), ignore_index=pad,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        last_grad = grad_norm(model.kernel.parameters())
        torch.nn.utils.clip_grad_norm_(model.kernel.parameters(), 1.0)
        optimizer.step()
        updates += 1
        if updates == 1 or updates % args.log_every == 0:
            row = {
                "update": updates,
                "train_nll": float(loss.detach()),
                "grad_norm": last_grad,
                "up_norm": float(model.kernel.up.detach().norm()),
            }
            trace.append(row)
            print(json.dumps({"event": "train", "arm": args.arm, "seed": args.seed, **row}), flush=True)
        if updates >= args.max_updates:
            break

    model.kernel.eval()
    native = evaluate(model, eval_rows, args, pad, bos, vocab, "native")
    off = evaluate(model, eval_rows, args, pad, bos, vocab, "off")
    mirror = evaluate(model, eval_rows, args, pad, bos, vocab, "mirror")
    wrong = evaluate(model, eval_rows, args, pad, bos, vocab, "wrong_sample")
    final_equivalence = compare_frozen(model, first_batch, pad, bos)

    output = Path(args.evidence_dir) / f"seed_{args.seed}" / args.arm
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "adapter.pt"
    torch.save({
        "claim": CLAIM,
        "arm": args.arm,
        "seed": args.seed,
        "state_dict": model.kernel.state_dict(),
        "paths": SLOT_PATHS[args.arm],
        "rank": args.rank,
    }, checkpoint_path)
    summary = {
        "claim": CLAIM,
        "status": "arm_complete",
        "arm": args.arm,
        "paths": SLOT_PATHS[args.arm],
        "seed": args.seed,
        "checkpoint_sha256": digest(args.checkpoint),
        "adapter_checkpoint": str(checkpoint_path),
        "adapter_checkpoint_sha256": digest(checkpoint_path),
        "adapter_parameters": sum(p.numel() for p in model.kernel.parameters()),
        "base_parameters": sum(p.numel() for p in model.base.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "data": {
            "start_line": args.start_line,
            "train_lines": args.train_lines,
            "counts": data_counts,
        },
        "optimization": {
            "updates": updates,
            "learning_rate": args.lr,
            "rank": args.rank,
            "last_grad_norm": last_grad,
            "up_norm": float(model.kernel.up.detach().norm()),
            "down_norm": float(model.kernel.down.detach().norm()),
            "trace": trace,
        },
        "equivalence": {**equivalence, "final_off_max_abs": final_equivalence["off_max_abs"]},
        "metrics": {
            "before": before,
            "native": native,
            "off": off,
            "mirror": mirror,
            "wrong_sample": wrong,
            "gain_from_frozen": off["nll"] - native["nll"],
            "mirror_damage": mirror["nll"] - native["nll"],
            "wrong_sample_damage": wrong["nll"] - native["nll"],
        },
        "elapsed_sec": time.time() - started,
        "boundary": "Frozen-checkpoint read-adapter evidence; no grammar or encoder-topology claim.",
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "event": "arm_complete", "arm": args.arm, "seed": args.seed,
        "native_nll": native["nll"], "off_nll": off["nll"],
        "mirror_damage": summary["metrics"]["mirror_damage"],
        "wrong_sample_damage": summary["metrics"]["wrong_sample_damage"],
        "updates": updates, "elapsed_sec": summary["elapsed_sec"],
    }), flush=True)


def summarize(args):
    root = Path(args.evidence_dir)
    runs = {}
    for seed in SEEDS:
        runs[str(seed)] = {}
        for arm in ARMS:
            path = root / f"seed_{seed}" / arm / "summary.json"
            if not path.is_file():
                raise FileNotFoundError(path)
            runs[str(seed)][arm] = json.loads(path.read_text(encoding="utf-8"))
    per_seed = {}
    for seed in SEEDS:
        rows = runs[str(seed)]
        per_seed[str(seed)] = {
            "nll_k1": rows["k1"]["metrics"]["native"]["nll"],
            "nll_k3": rows["k3"]["metrics"]["native"]["nll"],
            "nll_k7": rows["k7"]["metrics"]["native"]["nll"],
            "k7_gain_over_k1": (
                rows["k1"]["metrics"]["native"]["nll"]
                - rows["k7"]["metrics"]["native"]["nll"]
            ),
            "k3_gain_over_k1": (
                rows["k1"]["metrics"]["native"]["nll"]
                - rows["k3"]["metrics"]["native"]["nll"]
            ),
            "k1_mirror_damage": rows["k1"]["metrics"]["mirror_damage"],
            "k7_mirror_damage": rows["k7"]["metrics"]["mirror_damage"],
            "k7_wrong_sample_damage": rows["k7"]["metrics"]["wrong_sample_damage"],
            "max_initial_diff": max(
                row["equivalence"]["initial_native_max_abs"] for row in rows.values()
            ),
            "max_off_diff": max(
                row["equivalence"]["final_off_max_abs"] for row in rows.values()
            ),
            "min_up_norm": min(row["optimization"]["up_norm"] for row in rows.values()),
        }
    values = list(per_seed.values())
    aggregate = {
        key: statistics.fmean(row[key] for row in values)
        for key in (
            "nll_k1", "nll_k3", "nll_k7", "k7_gain_over_k1",
            "k3_gain_over_k1", "k1_mirror_damage", "k7_mirror_damage",
            "k7_wrong_sample_damage",
        )
    }
    gates = {
        "zero_init_exact": all(row["max_initial_diff"] < 1e-6 for row in values),
        "adapter_off_exact": all(row["max_off_diff"] < 1e-6 for row in values),
        "mean_k7_gain_ge_0p005": aggregate["k7_gain_over_k1"] >= 0.005,
        "each_k7_gain_positive": all(row["k7_gain_over_k1"] > 0 for row in values),
        "each_k7_mirror_damage_positive": all(row["k7_mirror_damage"] > 0 for row in values),
        "k7_mirror_exceeds_k1": (
            aggregate["k7_mirror_damage"] > aggregate["k1_mirror_damage"] + 0.001
        ),
        "each_k7_wrong_sample_damage_positive": all(
            row["k7_wrong_sample_damage"] > 0 for row in values
        ),
        "paths_trained": all(row["min_up_norm"] > 1e-6 for row in values),
    }
    summary = {
        "claim": CLAIM,
        "status": "supported_screen" if all(gates.values()) else "not_supported_as_registered",
        "seeds": list(SEEDS),
        "per_seed": per_seed,
        "aggregate": aggregate,
        "gates": gates,
        "boundary": "Read-kernel screen only; no grammar, logic, or topology-induction conclusion.",
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--action", choices=("arm", "summarize"), required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=9401)
    p.add_argument("--checkpoint", default="ara/s3-generation/evidence/s3_treeheap_butterfly_bilingual_full/checkpoint_best.pt")
    p.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    p.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    p.add_argument("--evidence-dir", default="ara/s3-generation/evidence/s3_token_kernel_receptive_field_growth")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--start-line", type=int, default=8_000_000)
    p.add_argument("--train-lines", type=int, default=100_000)
    p.add_argument("--max-updates", type=int, default=2_000)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--log-every", type=int, default=200)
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
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.action == "arm":
        run_arm(args)
    else:
        summarize(args)
