#!/usr/bin/env python3
"""C09: induce a TreeHeap protocol under partial input, then read full state."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import socket
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_lifting_pump_wmt as lifting  # noqa: E402
import s2_treeheap_butterfly_wmt as butterfly  # noqa: E402
import s3_stone1_private_protocol as product_metrics  # noqa: E402
import s3_treeheap_butterfly_bilingual_full as corpus  # noqa: E402


CLAIM = "S3-TREEHEAP-PARTIAL-STATE-PROTOCOL-C09"
ARMS = ("PB", "SP", "PF")
CHECKPOINT_STEPS = (0, 250, 1000, 4000)


def stable_int(text: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big",
    )


def digest(path: str | Path) -> str:
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def state_digest(state: dict[str, torch.Tensor]) -> str:
    result = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        result.update(name.encode("utf-8"))
        result.update(str(value.dtype).encode("ascii"))
        result.update(str(tuple(value.shape)).encode("ascii"))
        result.update(value.numpy().tobytes())
    return result.hexdigest()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    temporary.replace(path)


def log_event(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def configure_runtime(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def finite_gradients(parameters: Iterable[torch.Tensor]) -> bool:
    return all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters
    )


def grad_norm(parameters: Iterable[torch.Tensor]) -> float:
    total = torch.zeros(())
    for parameter in parameters:
        if parameter.grad is not None:
            total = total + parameter.grad.detach().float().cpu().square().sum()
    return float(total.sqrt())


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(
        parameter.numel() for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def serialized_args(args) -> dict:
    return {
        name: value for name, value in vars(args).items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }


def make_model(args, vocab: int, pad: int) -> butterfly.ButterflyRecursive:
    return butterfly.ButterflyRecursive(
        vocab=vocab,
        dim=args.dim,
        hidden=args.hidden,
        heap_width=args.heap_width,
        pad=pad,
        mode="butterfly",
        scale=args.coupling_scale,
        dynamic_width=False,
    )


def prepare_rows(args, sp, eos: int) -> dict[str, list[dict]]:
    limits = {
        "train": args.train_rows,
        "valid": args.valid_rows,
        "test": args.test_rows,
    }
    selected = {name: [] for name in limits}
    scanned = 0
    with open(args.data, encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle):
            scanned = line_no + 1
            split = corpus.partition(line)
            if len(selected[split]) >= limits[split]:
                if all(len(selected[name]) >= limits[name] for name in limits):
                    break
                continue
            pair = corpus.parse_pair(line)
            if pair is None:
                continue
            for language, text in (("zh", pair[0]), ("en", pair[1])):
                ids = [*sp.encode(text, out_type=int), eos]
                if not args.min_len <= len(ids) <= args.max_len:
                    continue
                selected[split].append({
                    "row_id": f"{line_no}:{language}",
                    "language": language,
                    "text": text,
                    "ids": ids,
                })
                if len(selected[split]) >= limits[split]:
                    break
            if all(len(selected[name]) >= limits[name] for name in limits):
                break
            if args.max_scan and scanned >= args.max_scan:
                break
    for split, limit in limits.items():
        selected[split] = selected[split][:limit]
        if len(selected[split]) < limit:
            raise RuntimeError(
                f"insufficient {split} rows: {len(selected[split])} < {limit} "
                f"after {scanned} raw lines"
            )
    return selected


def action_prepare(args) -> None:
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    pieces, eos = sp.get_piece_size(), sp.eos_id()
    if eos < 0:
        raise RuntimeError("SentencePiece model has no EOS")
    rows = prepare_rows(args, sp, eos)
    cache = evidence / "dataset.pt"
    torch.save({
        "claim": CLAIM,
        "rows": rows,
        "pieces": pieces,
        "eos": eos,
        "created_at": time.time(),
    }, cache)
    manifest = {
        "claim": CLAIM,
        "data": {
            "path": str(Path(args.data).resolve()),
            "bytes": Path(args.data).stat().st_size,
            "sha256": digest(args.data),
        },
        "spm_model": {
            "path": str(Path(args.spm_model).resolve()),
            "bytes": Path(args.spm_model).stat().st_size,
            "sha256": digest(args.spm_model),
            "pieces": pieces,
            "eos": eos,
        },
        "rows": {name: len(local) for name, local in rows.items()},
        "language": {
            name: dict(Counter(row["language"] for row in local))
            for name, local in rows.items()
        },
        "length": {
            name: {
                "min": min(len(row["ids"]) for row in local),
                "max": max(len(row["ids"]) for row in local),
                "mean": statistics.fmean(len(row["ids"]) for row in local),
            }
            for name, local in rows.items()
        },
        "cache": str(cache),
    }
    atomic_json(evidence / "data_manifest.json", manifest)
    atomic_json(evidence / "environment.json", {
        "claim": CLAIM,
        "host": socket.gethostname(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": args.device,
        "time": time.time(),
    })
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def load_context(args):
    payload = torch.load(
        Path(args.evidence_dir) / "dataset.pt", map_location="cpu",
        weights_only=False,
    )
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    pieces = int(payload["pieces"])
    if pieces != sp.get_piece_size() or int(payload["eos"]) != sp.eos_id():
        raise RuntimeError("dataset cache and SentencePiece model disagree")
    pad, blank, vocab = pieces, pieces + 1, pieces + 2
    bos, eos = sp.bos_id(), sp.eos_id()
    if bos < 0:
        raise RuntimeError("SentencePiece model has no BOS")
    if len({pad, blank, eos, bos}) != 4:
        raise RuntimeError("BLANK/PAD/EOS/BOS IDs must be distinct")
    return payload["rows"], sp, pieces, pad, blank, vocab, bos, eos


def batch_stream(rows: Sequence[dict], batch_size: int, seed: int):
    epoch = 0
    while True:
        order = list(range(len(rows)))
        random.Random(seed + 1000003 * epoch).shuffle(order)
        for start in range(0, len(order), batch_size):
            local = [rows[index] for index in order[start : start + batch_size]]
            if local:
                yield epoch, local
        epoch += 1


def cut_for(row: dict, seed: int, epoch: int) -> int:
    length = len(row["ids"])
    return 1 + stable_int(f"cut:{row['row_id']}:{seed}:{epoch}") % (length - 1)


def source_tensor(
    rows: Sequence[dict], args, blank: int, pad: int, device: str,
    arm: str | None, seed: int, epoch: int,
):
    source = torch.full(
        (len(rows), args.heap_width), blank, dtype=torch.long,
    )
    target_width = max(len(row["ids"]) for row in rows)
    target = torch.full((len(rows), target_width), pad, dtype=torch.long)
    scored = torch.zeros((len(rows), target_width), dtype=torch.bool)
    cuts = []
    for index, row in enumerate(rows):
        ids = list(row["ids"])
        target[index, : len(ids)] = torch.tensor(ids)
        if arm is None:
            source[index, : len(ids)] = torch.tensor(ids)
            scored[index, : len(ids)] = True
            cuts.append(len(ids))
            continue
        cut = cut_for(row, seed, epoch)
        cuts.append(cut)
        scored[index, cut : len(ids)] = True
        if arm == "PB":
            visible = ids[:cut]
        elif arm == "SP":
            visible = ids[:cut]
            random.Random(
                stable_int(f"shuffle:{row['row_id']}:{seed}:{epoch}"),
            ).shuffle(visible)
        elif arm == "PF":
            visible = ids
        else:
            raise ValueError(arm)
        source[index, : len(visible)] = torch.tensor(visible)
    length = torch.full((len(rows),), args.heap_width, dtype=torch.long)
    return (
        source.to(device), length.to(device), target.to(device), scored.to(device),
        torch.tensor(cuts, device=device, dtype=torch.long),
    )


def upper_levels(
    encoder: nn.Module,
    source: torch.Tensor,
    length: torch.Tensor,
    cap_depth: int,
    postfold_cuts: torch.Tensor | None = None,
):
    _leaf, _root, _details, levels, masks = encoder.states(source, length)
    levels = list(levels[: cap_depth + 1])
    masks = list(masks[: cap_depth + 1])
    if postfold_cuts is not None:
        for depth, (nodes, valid) in enumerate(zip(levels, masks)):
            node_count = nodes.shape[1]
            span = source.shape[1] // node_count
            starts = torch.arange(node_count, device=source.device) * span
            keep = starts[None, :] < postfold_cuts[:, None]
            masks[depth] = valid & keep
            levels[depth] = nodes * masks[depth][:, :, None]
    return levels, masks


def intervene_levels(levels, masks, intervention: str):
    if intervention == "native":
        return levels, masks
    if intervention == "wrong_sample":
        return [row.roll(1, dims=0) for row in levels], [
            row.roll(1, dims=0) for row in masks
        ]
    if intervention == "mirror":
        output, output_masks = [], []
        for depth, (nodes, valid) in enumerate(zip(levels, masks)):
            output.append(nodes if depth == 0 else nodes.flip(1))
            output_masks.append(valid if depth == 0 else valid.flip(1))
        return output, output_masks
    raise ValueError(intervention)


def masked_loss(logits: torch.Tensor, target: torch.Tensor, scored: torch.Tensor):
    local = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none",
    ).reshape_as(target)
    count = int(scored.sum())
    if not count:
        raise RuntimeError("batch has no scored target tokens")
    return (local * scored).sum() / count, count


@torch.no_grad()
def eval_stage_a(model, rows, arm, args, blank, pad, bos):
    model.eval()
    totals = {
        "partial": [0.0, 0],
        "full": [0.0, 0],
        "all_blank": [0.0, 0],
    }
    route_sum = None
    batches = 0
    for start in range(0, len(rows), args.eval_batch_size):
        batch = rows[start : start + args.eval_batch_size]
        source, length, target, scored, cuts = source_tensor(
            batch, args, blank, pad, args.device, arm, args.seed, 0,
        )
        partial_levels, partial_masks = upper_levels(
            model.encoder, source, length, args.cap_depth,
            cuts if arm == "PF" else None,
        )
        logits, route = model.decoder.teacher(partial_levels, partial_masks, target, bos)
        loss, count = masked_loss(logits, target, scored)
        totals["partial"][0] += float(loss) * count
        totals["partial"][1] += count
        route_sum = route.detach().cpu() if route_sum is None else route_sum + route.detach().cpu()

        full_source, full_length, _target, _all, _cuts = source_tensor(
            batch, args, blank, pad, args.device, None, args.seed, 0,
        )
        levels, masks = upper_levels(
            model.encoder, full_source, full_length, args.cap_depth,
        )
        logits, _ = model.decoder.teacher(levels, masks, target, bos)
        loss, count = masked_loss(logits, target, scored)
        totals["full"][0] += float(loss) * count
        totals["full"][1] += count

        blank_source = torch.full_like(full_source, blank)
        levels, masks = upper_levels(
            model.encoder, blank_source, full_length, args.cap_depth,
        )
        logits, _ = model.decoder.teacher(levels, masks, target, bos)
        loss, count = masked_loss(logits, target, scored)
        totals["all_blank"][0] += float(loss) * count
        totals["all_blank"][1] += count
        batches += 1
    result = {
        name + "_nll": total / max(1, count)
        for name, (total, count) in totals.items()
    }
    result["tokens"] = totals["partial"][1]
    result["route"] = (route_sum / max(1, batches)).tolist()
    return result


def run_stage_a(args, arm: str, output: Path, updates: int, train_rows, eval_rows,
                blank: int, pad: int, vocab: int, bos: int):
    configure_runtime(args.seed)
    model = make_model(args, vocab, pad).to(args.device)
    initial_hash = state_digest(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    stream = batch_stream(train_rows, args.batch_size, args.seed)
    trace_path = output / "trace.jsonl"
    output.mkdir(parents=True, exist_ok=True)
    if trace_path.exists():
        trace_path.unlink()
    cut_histogram = Counter()
    scored_tokens = 0
    started = time.time()
    final_grad = 0.0
    for update in range(1, updates + 1):
        epoch, batch = next(stream)
        source, length, target, scored, cuts = source_tensor(
            batch, args, blank, pad, args.device, arm, args.seed, epoch,
        )
        for cut in cuts.detach().cpu().tolist():
            cut_histogram[str(cut)] += 1
        levels, masks = upper_levels(
            model.encoder, source, length, args.cap_depth,
            cuts if arm == "PF" else None,
        )
        logits, route = model.decoder.teacher(levels, masks, target, bos)
        loss, count = masked_loss(logits, target, scored)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not finite_gradients(model.parameters()):
            raise RuntimeError(f"non-finite gradient at update {update}")
        final_grad = grad_norm(model.parameters())
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scored_tokens += count
        if update == 1 or update % args.log_every == 0 or update == updates:
            log_event(trace_path, {
                "stage": "A",
                "arm": arm,
                "update": update,
                "loss": float(loss.detach()),
                "grad_norm": final_grad,
                "scored_tokens": scored_tokens,
                "route": route.detach().cpu().tolist(),
                "elapsed_sec": time.time() - started,
            })
    metrics = eval_stage_a(model, eval_rows, arm, args, blank, pad, bos)
    checkpoint = output / "checkpoint_stage_a.pt"
    torch.save({
        "claim": CLAIM,
        "arm": arm,
        "seed": args.seed,
        "state_dict": model.state_dict(),
        "args": serialized_args(args),
        "metrics": metrics,
    }, checkpoint)
    summary = {
        "claim": CLAIM,
        "stage": "A",
        "arm": arm,
        "seed": args.seed,
        "updates": updates,
        "scored_tokens": scored_tokens,
        "cut_histogram": dict(cut_histogram),
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model, True),
        "initial_state_sha256": initial_hash,
        "final_state_sha256": state_digest(model.state_dict()),
        "final_grad_norm": final_grad,
        "metrics": metrics,
        "elapsed_sec": time.time() - started,
        "checkpoint": str(checkpoint),
    }
    atomic_json(output / "summary.json", summary)
    return summary


def position_masks(target: torch.Tensor, pad: int):
    valid = target.ne(pad)
    lengths = valid.sum(1)
    positions = torch.arange(target.shape[1], device=target.device)[None]
    early = valid & (positions < ((lengths + 1) // 2)[:, None])
    late = valid & ~early
    return valid, early, late, lengths


@torch.no_grad()
def eval_stage_b(
    encoder, decoder, rows, args, blank, pad, bos,
    intervention: str = "native", generate: bool = False,
):
    encoder.eval()
    decoder.eval()
    loss_total = token_total = correct = 0
    segment = {"early": [0.0, 0], "late": [0.0, 0]}
    buckets = {
        "16_32": [0.0, 0], "33_48": [0.0, 0], "49_64": [0.0, 0],
    }
    route_sum = None
    batches = 0
    for start in range(0, len(rows), args.eval_batch_size):
        batch = rows[start : start + args.eval_batch_size]
        source, length, target, _scored, _cuts = source_tensor(
            batch, args, blank, pad, args.device, None, args.seed, 0,
        )
        levels, masks = upper_levels(encoder, source, length, args.cap_depth)
        levels, masks = intervene_levels(levels, masks, intervention)
        logits, route = decoder.teacher(levels, masks, target, bos)
        local = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
            reduction="none",
        ).reshape_as(target)
        valid, early, late, lengths = position_masks(target, pad)
        loss_total += float((local * valid).sum())
        token_total += int(valid.sum())
        correct += int((logits.argmax(-1).eq(target) & valid).sum())
        for name, mask in (("early", early), ("late", late)):
            segment[name][0] += float((local * mask).sum())
            segment[name][1] += int(mask.sum())
        for index, local_length in enumerate(lengths.tolist()):
            name = "16_32" if local_length <= 32 else "33_48" if local_length <= 48 else "49_64"
            buckets[name][0] += float((local[index] * valid[index]).sum())
            buckets[name][1] += int(valid[index].sum())
        route_sum = route.detach().cpu() if route_sum is None else route_sum + route.detach().cpu()
        batches += 1
    result = {
        "nll": loss_total / max(1, token_total),
        "tokens": token_total,
        "teacher_token_accuracy": correct / max(1, token_total),
        "early_nll": segment["early"][0] / max(1, segment["early"][1]),
        "late_nll": segment["late"][0] / max(1, segment["late"][1]),
        "length_buckets": {
            name: {"nll": total / max(1, count), "tokens": count}
            for name, (total, count) in buckets.items()
        },
        "route": (route_sum / max(1, batches)).tolist(),
    }
    if generate:
        result["generation"] = generate_examples(
            encoder, decoder, rows[: args.generate_examples], args,
            blank, pad, bos,
        )
    return result


@torch.no_grad()
def generate_examples(encoder, decoder, rows, args, blank, pad, bos):
    records = []
    exact = nonempty = repeated = 0
    for row in rows:
        source, length, target, _scored, _cuts = source_tensor(
            [row], args, blank, pad, args.device, None, args.seed, 0,
        )
        levels, masks = upper_levels(encoder, source, length, args.cap_depth)
        generated, _route = decoder.greedy(
            levels, masks, bos, args.eos_id, args.heap_width,
        )
        output = corpus.clean(generated[0].cpu().tolist(), args.eos_id, args.pieces)
        reference = corpus.clean(target[0].cpu().tolist(), args.eos_id, args.pieces)
        is_exact = output == reference
        is_repeated = product_metrics.severe_repetition(output)
        exact += int(is_exact)
        nonempty += int(bool(output))
        repeated += int(is_repeated)
        records.append({
            "row_id": row["row_id"],
            "language": row["language"],
            "source": row["text"],
            "reference": args.sp.decode(reference),
            "generation": args.sp.decode(output),
            "reference_pieces": len(reference),
            "generation_pieces": len(output),
            "exact": is_exact,
            "severe_repetition": is_repeated,
        })
    count = len(records)
    return {
        "rows": count,
        "exact_rate": exact / max(1, count),
        "nonempty_rate": nonempty / max(1, count),
        "severe_repetition_rate": repeated / max(1, count),
        "examples": records,
    }


def run_stage_b(args, arm: str, output: Path, updates: int, train_rows, eval_rows,
                blank: int, pad: int, vocab: int, bos: int):
    stage_a_path = output.parent / "stage_a" / "checkpoint_stage_a.pt"
    if not stage_a_path.exists():
        raise FileNotFoundError(stage_a_path)
    payload = torch.load(stage_a_path, map_location="cpu", weights_only=False)
    configure_runtime(args.seed)
    trained = make_model(args, vocab, pad)
    trained.load_state_dict(payload["state_dict"], strict=True)
    encoder = trained.encoder.to(args.device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    torch.manual_seed(args.seed + 10101)
    decoder = lifting.RecursiveDecoder(
        vocab, args.dim, args.hidden, encoder.depths,
    ).to(args.device)
    decoder_initial_hash = state_digest(decoder.state_dict())
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.lr)
    stream = batch_stream(train_rows, args.batch_size, args.seed + 77)
    output.mkdir(parents=True, exist_ok=True)
    trace_path = output / "trace.jsonl"
    if trace_path.exists():
        trace_path.unlink()
    curve = {}
    started = time.time()
    scored_tokens = 0
    final_grad = 0.0

    def checkpoint_eval(step: int):
        metrics = eval_stage_b(
            encoder, decoder, eval_rows, args, blank, pad, bos,
        )
        curve[str(step)] = metrics
        log_event(trace_path, {
            "stage": "B-eval", "arm": arm, "update": step,
            "metrics": metrics, "elapsed_sec": time.time() - started,
        })

    checkpoint_eval(0)
    for update in range(1, updates + 1):
        _epoch, batch = next(stream)
        source, length, target, scored, _cuts = source_tensor(
            batch, args, blank, pad, args.device, None, args.seed, 0,
        )
        with torch.no_grad():
            levels, masks = upper_levels(
                encoder, source, length, args.cap_depth,
            )
            levels = [row.detach() for row in levels]
        logits, route = decoder.teacher(levels, masks, target, bos)
        loss, count = masked_loss(logits, target, scored)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if not finite_gradients(decoder.parameters()):
            raise RuntimeError(f"non-finite decoder gradient at update {update}")
        final_grad = grad_norm(decoder.parameters())
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), args.grad_clip)
        optimizer.step()
        scored_tokens += count
        if update % args.log_every == 0 or update == updates:
            log_event(trace_path, {
                "stage": "B", "arm": arm, "update": update,
                "loss": float(loss.detach()), "grad_norm": final_grad,
                "scored_tokens": scored_tokens,
                "route": route.detach().cpu().tolist(),
                "elapsed_sec": time.time() - started,
            })
        if update in CHECKPOINT_STEPS:
            checkpoint_eval(update)

    native = eval_stage_b(
        encoder, decoder, eval_rows, args, blank, pad, bos,
        generate=True,
    )
    wrong = eval_stage_b(
        encoder, decoder, eval_rows, args, blank, pad, bos, "wrong_sample",
    )
    mirror = eval_stage_b(
        encoder, decoder, eval_rows, args, blank, pad, bos, "mirror",
    )
    configure_runtime(args.seed)
    reset_encoder = make_model(args, vocab, pad).encoder.to(args.device)
    reset = eval_stage_b(
        reset_encoder, decoder, eval_rows, args, blank, pad, bos,
    )
    checkpoint = output / "checkpoint_stage_b.pt"
    torch.save({
        "claim": CLAIM, "arm": arm, "seed": args.seed,
        "encoder_state_dict": encoder.state_dict(),
        "decoder_state_dict": decoder.state_dict(),
        "args": serialized_args(args), "native": native,
    }, checkpoint)
    summary = {
        "claim": CLAIM,
        "stage": "B",
        "arm": arm,
        "seed": args.seed,
        "updates": updates,
        "scored_tokens": scored_tokens,
        "encoder_parameters": count_parameters(encoder),
        "decoder_parameters": count_parameters(decoder),
        "trainable_parameters": count_parameters(decoder, True),
        "decoder_initial_sha256": decoder_initial_hash,
        "decoder_final_sha256": state_digest(decoder.state_dict()),
        "raw_leaf_access": False,
        "accessible_depth": args.cap_depth,
        "accessible_states": sum(1 << depth for depth in range(args.cap_depth + 1)),
        "physical_leaf_states": args.heap_width,
        "learning_curve": curve,
        "native": native,
        "interventions": {
            "wrong_sample": wrong,
            "mirror": mirror,
            "encoder_reset": reset,
            "wrong_sample_damage": wrong["nll"] - native["nll"],
            "mirror_damage": mirror["nll"] - native["nll"],
            "encoder_reset_damage": reset["nll"] - native["nll"],
        },
        "final_grad_norm": final_grad,
        "elapsed_sec": time.time() - started,
        "checkpoint": str(checkpoint),
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "examples.json", native["generation"])
    return summary


def action_smoke(args, rows, blank, pad, vocab, bos):
    root = Path(args.evidence_dir) / "smoke"
    summaries = {}
    for arm in ARMS:
        arm_root = root / arm
        stage_a = run_stage_a(
            args, arm, arm_root / "stage_a", args.smoke_stage_a_updates,
            rows["train"][: args.smoke_train_rows],
            rows["valid"][: args.smoke_eval_rows], blank, pad, vocab, bos,
        )
        stage_b = run_stage_b(
            args, arm, arm_root / "stage_b", args.smoke_stage_b_updates,
            rows["train"][: args.smoke_train_rows],
            rows["valid"][: args.smoke_eval_rows], blank, pad, vocab, bos,
        )
        summaries[arm] = {"stage_a": stage_a, "stage_b": stage_b}
    initial_hashes = {row["stage_a"]["initial_state_sha256"] for row in summaries.values()}
    parameters = {row["stage_a"]["parameters"] for row in summaries.values()}
    cuts = {json.dumps(row["stage_a"]["cut_histogram"], sort_keys=True) for row in summaries.values()}
    decoder_hashes = {row["stage_b"]["decoder_initial_sha256"] for row in summaries.values()}
    finite = all(
        math.isfinite(row["stage_a"]["metrics"]["partial_nll"])
        and math.isfinite(row["stage_b"]["native"]["nll"])
        for row in summaries.values()
    )
    gates = {
        "same_initial_model": len(initial_hashes) == 1,
        "same_parameter_count": len(parameters) == 1,
        "same_cut_histogram": len(cuts) == 1,
        "same_fresh_decoder": len(decoder_hashes) == 1,
        "finite_metrics": finite,
        "raw_leaf_guard": all(
            not row["stage_b"]["raw_leaf_access"] for row in summaries.values()
        ),
    }
    passed = all(gates.values())
    result = {"claim": CLAIM, "passed": passed, "gates": gates, "arms": summaries}
    atomic_json(root / "summary.json", result)
    sentinel = Path(args.evidence_dir) / "SMOKE_PASS"
    if passed:
        sentinel.write_text(json.dumps(gates, indent=2), encoding="utf-8")
    elif sentinel.exists():
        sentinel.unlink()
    if not passed:
        raise RuntimeError(f"smoke gates failed: {gates}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def require_smoke(args) -> None:
    path = Path(args.evidence_dir) / "SMOKE_PASS"
    if not path.exists():
        raise RuntimeError(f"formal task refused: missing {path}")


def curve_auc(curve: dict) -> float:
    points = sorted((int(step), values["nll"]) for step, values in curve.items())
    area = 0.0
    for (left_step, left), (right_step, right) in zip(points, points[1:]):
        area += (right_step - left_step) * 0.5 * (left + right)
    return area / max(1, points[-1][0] - points[0][0])


def action_summarize(args) -> None:
    require_smoke(args)
    root = Path(args.evidence_dir) / "pilot"
    stage_a = {
        arm: json.loads((root / arm / "stage_a" / "summary.json").read_text(encoding="utf-8"))
        for arm in ARMS
    }
    stage_b = {
        arm: json.loads((root / arm / "stage_b" / "summary.json").read_text(encoding="utf-8"))
        for arm in ARMS
    }
    p0 = {
        "same_initial_model": len({row["initial_state_sha256"] for row in stage_a.values()}) == 1,
        "same_parameters": len({row["parameters"] for row in stage_a.values()}) == 1,
        "same_scored_tokens": len({row["scored_tokens"] for row in stage_a.values()}) == 1,
        "same_cut_histogram": len({json.dumps(row["cut_histogram"], sort_keys=True) for row in stage_a.values()}) == 1,
        "same_fresh_decoder": len({row["decoder_initial_sha256"] for row in stage_b.values()}) == 1,
        "raw_leaf_guard": all(not row["raw_leaf_access"] for row in stage_b.values()),
    }
    pb_a = stage_a["PB"]["metrics"]
    p1 = {
        "full_state_compatibility": pb_a["full_nll"] - pb_a["partial_nll"] <= 0.05,
        "source_dependence": pb_a["all_blank_nll"] - pb_a["full_nll"] >= 0.10,
        "full_minus_partial": pb_a["full_nll"] - pb_a["partial_nll"],
        "blank_minus_full": pb_a["all_blank_nll"] - pb_a["full_nll"],
    }
    pb_curve, sp_curve, pf_curve = (
        stage_b[arm]["learning_curve"] for arm in ARMS
    )
    p2 = {
        "pb_beats_sp_1000": pb_curve["1000"]["nll"] <= sp_curve["1000"]["nll"] - 0.02,
        "pb_beats_sp_4000": pb_curve["4000"]["nll"] <= sp_curve["4000"]["nll"] - 0.02,
        "pb_not_worse_pf_1000": pb_curve["1000"]["nll"] <= pf_curve["1000"]["nll"],
        "pb_not_worse_pf_4000": pb_curve["4000"]["nll"] <= pf_curve["4000"]["nll"],
        "auc": {arm: curve_auc(stage_b[arm]["learning_curve"]) for arm in ARMS},
    }
    p2["pb_auc_best"] = p2["auc"]["PB"] < min(p2["auc"]["SP"], p2["auc"]["PF"])
    interventions = stage_b["PB"]["interventions"]
    p3 = {
        "wrong_sample": interventions["wrong_sample_damage"] >= 0.02,
        "mirror": interventions["mirror_damage"] >= 0.02,
        "encoder_reset": interventions["encoder_reset_damage"] >= 0.02,
        "damages": {
            name: interventions[name + "_damage"]
            for name in ("wrong_sample", "mirror", "encoder_reset")
        },
    }
    pb_final, sp_final = pb_curve["4000"], sp_curve["4000"]
    p4 = {
        "early_gain": sp_final["early_nll"] - pb_final["early_nll"],
        "late_gain": sp_final["late_nll"] - pb_final["late_nll"],
        "not_both_halves_reversed": not (
            pb_final["early_nll"] > sp_final["early_nll"]
            and pb_final["late_nll"] > sp_final["late_nll"]
        ),
        "long_gain": (
            sp_final["length_buckets"]["49_64"]["nll"]
            - pb_final["length_buckets"]["49_64"]["nll"]
        ),
    }
    p4["long_not_reversed"] = p4["long_gain"] >= 0.0
    gates = {
        "P0": all(value for value in p0.values()),
        "P1": bool(p1["full_state_compatibility"] and p1["source_dependence"]),
        "P2": all(p2[name] for name in (
            "pb_beats_sp_1000", "pb_beats_sp_4000",
            "pb_not_worse_pf_1000", "pb_not_worse_pf_4000", "pb_auc_best",
        )),
        "P3": bool(p3["wrong_sample"] and p3["mirror"] and p3["encoder_reset"]),
        "P4": bool(p4["not_both_halves_reversed"] and p4["long_not_reversed"]),
    }
    if not gates["P0"]:
        decision = "invalid implementation"
    elif not gates["P1"]:
        decision = "full-state compatibility rejected"
    elif not gates["P2"]:
        decision = "partial-state transfer advantage not supported"
    elif not gates["P3"]:
        decision = "transfer observed without sufficient TreeHeap address causality"
    else:
        decision = "one-seed mechanism screen passed; preregister three-seed confirmation"
    result = {
        "claim": CLAIM,
        "status": "pilot only",
        "decision": decision,
        "gates": gates,
        "P0": p0,
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "stage_a": stage_a,
        "stage_b": stage_b,
        "boundary": (
            "This tests partial-state protocol transfer under an upper-TreeHeap "
            "bottleneck. It is not consciousness, semantics, WMT superiority, "
            "or a universal latent-state incompleteness proof."
        ),
    }
    atomic_json(Path(args.evidence_dir) / "summary.json", result)
    readme = Path(args.evidence_dir) / "README.md"
    readme.write_text(
        f"# {CLAIM}\n\nDecision: **{decision}**\n\n"
        f"Gates: `{json.dumps(gates, sort_keys=True)}`\n\n"
        "See `summary.json`, per-arm traces and checkpoints.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.notify:
        body = (
            f"{CLAIM}\nDecision: {decision}\n"
            f"Gates: {json.dumps(gates, sort_keys=True)}\n"
            f"Evidence: {Path(args.evidence_dir).resolve()}\n"
        )
        subprocess.run(
            ["sendme", "-s", "TreeHeap C09 pilot completed"],
            input=body, text=True, check=False,
        )


def parser() -> argparse.ArgumentParser:
    local = argparse.ArgumentParser()
    local.add_argument("--action", choices=(
        "prepare", "smoke", "stage-a", "stage-b", "summarize",
    ), required=True)
    local.add_argument("--arm", choices=ARMS)
    local.add_argument("--data", default="/home/nio/datasets/wmt_massive/train.massive.zh-en.tsv")
    local.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    local.add_argument("--evidence-dir", default="ara/s3-generation/evidence/s3_partial_state_protocol_transfer")
    local.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    local.add_argument("--seed", type=int, default=9501)
    local.add_argument("--heap-width", type=int, default=64)
    local.add_argument("--cap-depth", type=int, default=3)
    local.add_argument("--dim", type=int, default=128)
    local.add_argument("--hidden", type=int, default=128)
    local.add_argument("--coupling-scale", type=float, default=0.25)
    local.add_argument("--lr", type=float, default=2e-3)
    local.add_argument("--grad-clip", type=float, default=1.0)
    local.add_argument("--batch-size", type=int, default=64)
    local.add_argument("--eval-batch-size", type=int, default=64)
    local.add_argument("--train-rows", type=int, default=100000)
    local.add_argument("--valid-rows", type=int, default=1024)
    local.add_argument("--test-rows", type=int, default=1024)
    local.add_argument("--min-len", type=int, default=16)
    local.add_argument("--max-len", type=int, default=64)
    local.add_argument("--max-scan", type=int, default=2000000)
    local.add_argument("--stage-a-updates", type=int, default=5000)
    local.add_argument("--stage-b-updates", type=int, default=4000)
    local.add_argument("--smoke-stage-a-updates", type=int, default=20)
    local.add_argument("--smoke-stage-b-updates", type=int, default=20)
    local.add_argument("--smoke-train-rows", type=int, default=512)
    local.add_argument("--smoke-eval-rows", type=int, default=64)
    local.add_argument("--generate-examples", type=int, default=32)
    local.add_argument("--log-every", type=int, default=100)
    local.add_argument("--notify", action="store_true")
    return local


def main() -> None:
    args = parser().parse_args()
    if args.heap_width != 64 or args.heap_width & (args.heap_width - 1):
        raise ValueError("C09 is preregistered for a width-64 TreeHeap")
    if args.cap_depth >= int(math.log2(args.heap_width)):
        raise ValueError("cap depth must exclude raw leaves")
    if args.action == "prepare":
        action_prepare(args)
        return
    rows, sp, pieces, pad, blank, vocab, bos, eos = load_context(args)
    args.sp = sp
    args.pieces = pieces
    args.eos_id = eos
    if args.action == "smoke":
        action_smoke(args, rows, blank, pad, vocab, bos)
        return
    if args.action in {"stage-a", "stage-b"}:
        require_smoke(args)
        if not args.arm:
            raise ValueError("--arm is required")
        root = Path(args.evidence_dir) / "pilot" / args.arm
        if args.action == "stage-a":
            run_stage_a(
                args, args.arm, root / "stage_a", args.stage_a_updates,
                rows["train"], rows["valid"], blank, pad, vocab, bos,
            )
        else:
            run_stage_b(
                args, args.arm, root / "stage_b", args.stage_b_updates,
                rows["train"], rows["test"], blank, pad, vocab, bos,
            )
        return
    action_summarize(args)


if __name__ == "__main__":
    main()
