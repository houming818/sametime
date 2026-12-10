#!/usr/bin/env python3
"""Measure the dense A01 training-memory envelope without changing its topology."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from s2_treeheap_butterfly_wmt import ButterflyRecursive
from s3_multiresolution_language_curriculum_a01 import (
    SCALES,
    scale_depths,
    teacher_exact_depth,
)


TARGET_LENGTHS = {
    "core": 16,
    "short": 32,
    "reduced": 64,
    "full": 128,
}


def write_summary(output: Path, payload: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=0)
    parser.add_argument("--vocab", type=int, default=32260)
    parser.add_argument("--heap-width", type=int, default=256)
    parser.add_argument("--source-length", type=int, default=253)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--coupling-scale", type=float, default=0.25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    hidden = args.hidden or args.dim
    if args.source_length > args.heap_width:
        raise ValueError("source length exceeds heap width")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    started = time.time()
    base = {
        "claim": "S3-DENSE-CAPACITY-ENVELOPE-A02",
        "dim": args.dim,
        "hidden": hidden,
        "vocab": args.vocab,
        "heap_width": args.heap_width,
        "source_length": args.source_length,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "seed": args.seed,
        "precision": "fp32",
        "optimizer": "AdamW",
        "scales": TARGET_LENGTHS,
    }

    try:
        if not torch.cuda.is_available() and args.device.startswith("cuda"):
            raise RuntimeError("CUDA unavailable")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = ButterflyRecursive(
            args.vocab,
            args.dim,
            hidden,
            args.heap_width,
            0,
            "butterfly",
            args.coupling_scale,
            dynamic_width=True,
        ).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        parameters = sum(parameter.numel() for parameter in model.parameters())

        source = torch.randint(
            3,
            args.vocab,
            (args.batch_size, args.source_length),
            device=args.device,
        )
        lengths = torch.full(
            (args.batch_size,), args.source_length, dtype=torch.long, device=args.device
        )
        targets = {
            scale: torch.randint(
                3, args.vocab, (args.batch_size, width), device=args.device
            )
            for scale, width in TARGET_LENGTHS.items()
        }

        losses = []
        for _ in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            local = []
            for scale in SCALES:
                _, _, _, levels, masks = model.states(source, lengths)
                depth = scale_depths(len(levels))[scale]
                logits = teacher_exact_depth(
                    model.decoder, levels, masks, targets[scale], 1, depth
                )
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, args.vocab), targets[scale].reshape(-1)
                )
                (loss / len(SCALES)).backward()
                local.append(float(loss.detach()))
            if not all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            ):
                raise RuntimeError("non-finite gradient")
            optimizer.step()
            losses.append(sum(local) / len(local))

        torch.cuda.synchronize()
        payload = {
            **base,
            "status": "pass",
            "parameters": parameters,
            "parameters_m": parameters / 1e6,
            "losses": losses,
            "finite": all(math.isfinite(value) for value in losses),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "device_name": torch.cuda.get_device_name(),
            "elapsed_sec": time.time() - started,
        }
        write_summary(args.output, payload)
        print(json.dumps(payload, ensure_ascii=False), flush=True)
    except RuntimeError as error:
        message = str(error)
        status = "oom" if "out of memory" in message.lower() else "failed"
        payload = {
            **base,
            "status": status,
            "error": message,
            "elapsed_sec": time.time() - started,
        }
        if torch.cuda.is_available():
            payload["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            payload["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        write_summary(args.output, payload)
        print(json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
