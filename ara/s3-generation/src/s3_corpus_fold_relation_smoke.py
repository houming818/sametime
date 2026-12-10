#!/usr/bin/env python3
"""Matched real-corpus smoke for relation parameterizations inside FOLD."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Sequence

import sentencepiece as spm
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_adaptive_lifting_wmt as adaptive  # noqa: E402
import s2_lifting_pump_wmt as prior  # noqa: E402
import s3_wmt_treeheap_seq2seq as base  # noqa: E402


ARMS = ("lifting", "mlp", "bilinear")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(items):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def selected_rows_hash(rows: Sequence[tuple[list[int], list[int]]]) -> str:
    digest = hashlib.sha256()
    for source, target in rows:
        digest.update(json.dumps([source, target], separators=(",", ":")).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


class LiftingFold(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor, ablate: bool = False):
        del ablate
        detail = right - self.predictor(left)
        return left + 0.5 * detail


class MLPFold(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hidden = 4 * dim // 3
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor, ablate: bool = False):
        del ablate
        return self.net(torch.cat((left, right), dim=-1))


class BilinearFold(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        relation_dim = 2 * dim // 3
        self.query = nn.Linear(dim, relation_dim, bias=False)
        self.key = nn.Linear(dim, relation_dim, bias=False)
        self.base = nn.Linear(2 * dim, dim)
        self.relation = nn.Linear(relation_dim, dim)

    def forward(self, left: torch.Tensor, right: torch.Tensor, ablate: bool = False):
        base_state = self.base(torch.cat((left, right), dim=-1))
        relation_state = self.query(left) * self.key(right)
        if ablate:
            relation_state = torch.zeros_like(relation_state)
        return base_state + self.relation(relation_state)


class CorpusRootModel(nn.Module):
    def __init__(self, arm: str, vocab: int, dim: int, hidden: int, heap_width: int, pad: int):
        super().__init__()
        # Shared modules are constructed before arm-specific modules so their
        # initialization is identical when every arm starts from the same seed.
        self.source_embedding = nn.Embedding(vocab, dim)
        self.decoder = base.Decoder(vocab, dim, hidden)
        self.norm = nn.LayerNorm(dim)
        if arm == "lifting":
            self.fold = LiftingFold(dim)
        elif arm == "mlp":
            self.fold = MLPFold(dim)
        elif arm == "bilinear":
            self.fold = BilinearFold(dim)
        else:
            raise ValueError(arm)
        self.arm = arm
        self.heap_width = heap_width
        self.depths = int(math.log2(heap_width))
        self.pad = pad
        self.runtime_ablate = False

    def root(self, source: torch.Tensor, length: torch.Tensor, pair_break_depth: int = -1):
        padded = torch.full(
            (source.shape[0], self.heap_width), self.pad,
            dtype=source.dtype, device=source.device,
        )
        padded[:, : source.shape[1]] = source
        mask = torch.arange(self.heap_width, device=source.device)[None] < length[:, None]
        node = self.source_embedding(padded) * mask[:, :, None]
        for depth in range(self.depths):
            left, right = node[:, 0::2], node[:, 1::2]
            left_mask, right_mask = mask[:, 0::2], mask[:, 1::2]
            if depth == pair_break_depth:
                right = right.roll(1, dims=0)
                right_mask = right_mask.roll(1, dims=0)
            paired = left_mask & right_mask
            merged = torch.tanh(self.norm(self.fold(left, right, self.runtime_ablate)))
            node = torch.where(
                paired[:, :, None], merged,
                torch.where(left_mask[:, :, None], left, right),
            )
            mask = left_mask | right_mask
            node = node * mask[:, :, None]
        return node[:, 0]

    def memory(
        self,
        source: torch.Tensor,
        length: torch.Tensor,
        intervention: str = "native",
        pair_break_depth: int = -1,
    ):
        root = self.root(source, length, pair_break_depth)
        if intervention in ("source_shuffle", "root_shuffle"):
            root = root.roll(1, dims=0)
        elif intervention != "native":
            raise ValueError(intervention)
        mask = torch.ones((source.shape[0], 1), dtype=torch.bool, device=source.device)
        return root[:, None], mask

    def teacher(
        self, source, length, target, bos,
        intervention="native", pair_break_depth=-1, **kwargs,
    ):
        del kwargs
        memory, mask = self.memory(source, length, intervention, pair_break_depth)
        return self.decoder.teacher(memory, mask, target, bos), None

    def greedy(
        self, source, length, bos, eos, max_len,
        intervention="native", **kwargs,
    ):
        del kwargs
        memory, mask = self.memory(source, length, intervention)
        return self.decoder.greedy(memory, mask, bos, eos, max_len), None


def parameter_count(module: nn.Module) -> int:
    return sum(value.numel() for value in module.parameters() if value.requires_grad)


def make_loaders(splits, args, pad: int, arm_index: int):
    del arm_index
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 991)
    return [
        DataLoader(
            base.ParallelDataset(split),
            batch_size=args.batch_size,
            shuffle=index == 0,
            generator=generator if index == 0 else None,
            num_workers=0,
            collate_fn=base.collate(pad),
            pin_memory=args.device.startswith("cuda"),
        )
        for index, split in enumerate(splits)
    ]


def train_arm(arm, splits, args, vocab, pad, bos, eos, processor):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = CorpusRootModel(
        arm, vocab, args.dim, args.hidden, args.heap_width, pad,
    ).to(args.device)
    initial_shared_hash = state_hash(
        (name, value) for name, value in model.state_dict().items()
        if name.startswith("source_embedding.") or name.startswith("decoder.")
    )
    initial_model_hash = state_hash(model.state_dict().items())
    train_loader, valid_loader, test_loader = make_loaders(splits, args, pad, ARMS.index(arm))
    eval_cfg = SimpleNamespace(device=args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    best_nll = float("inf")
    best = None
    trace = []
    finite = True
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for source, length, target, _ in train_loader:
            source = source.to(args.device, non_blocking=True)
            length = length.to(args.device, non_blocking=True)
            target = target.to(args.device, non_blocking=True)
            logits, _ = model.teacher(source, length, target, bos)
            loss = base.ce(logits, target, pad)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            finite = finite and prior.finite_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        valid = prior.evaluate(model, valid_loader, eval_cfg, pad, bos, eos, processor)
        row = {
            "arm": arm,
            "epoch": epoch,
            "train_nll": total / max(1, steps),
            "valid_nll": valid["nll"],
            "elapsed_sec": time.time() - started,
        }
        trace.append(row)
        print(json.dumps(row), flush=True)
        if valid["nll"] < best_nll:
            best_nll = valid["nll"]
            best = copy.deepcopy({
                name: value.detach().cpu() for name, value in model.state_dict().items()
            })
    if best is None:
        raise RuntimeError(f"no finite checkpoint for {arm}")
    model.load_state_dict(best)
    test = prior.evaluate(model, test_loader, eval_cfg, pad, bos, eos, processor)
    generation_loader = DataLoader(
        base.ParallelDataset(splits[2][: args.generation_samples]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=base.collate(pad),
    )
    generation = prior.evaluate(
        model, generation_loader, eval_cfg, pad, bos, eos, processor, generate=True,
    )
    source_shuffle = prior.evaluate(
        model, test_loader, eval_cfg, pad, bos, eos, processor,
        intervention="source_shuffle",
    )
    pair_break = [
        prior.evaluate(
            model, test_loader, eval_cfg, pad, bos, eos, processor,
            pair_break_depth=depth,
        )
        for depth in range(model.depths)
    ]
    relation_ablation = None
    if arm == "bilinear":
        model.runtime_ablate = True
        relation_ablation = prior.evaluate(
            model, test_loader, eval_cfg, pad, bos, eos, processor,
        )
        model.runtime_ablate = False
    return {
        "arm": arm,
        "parameters": parameter_count(model),
        "fold_parameters": parameter_count(model.fold),
        "finite_gradients": finite,
        "initial_shared_sha256": initial_shared_hash,
        "initial_model_sha256": initial_model_hash,
        "final_model_sha256": state_hash(model.state_dict().items()),
        "seconds": time.time() - started,
        "trace": trace,
        "test": test,
        "generation": generation,
        "source_shuffle": source_shuffle,
        "source_shuffle_damage": source_shuffle["nll"] - test["nll"],
        "pair_break": pair_break,
        "pair_break_damage": [value["nll"] - test["nll"] for value in pair_break],
        "relation_ablation": relation_ablation,
        "relation_ablation_damage": (
            relation_ablation["nll"] - test["nll"] if relation_ablation else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="/mnt/nas/datasets/wmt_massive/train.massive.zh-en.tsv")
    parser.add_argument("--spm-model", default="/mnt/nas/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--source-col", type=int, default=1)
    parser.add_argument("--target-col", type=int, default=0)
    parser.add_argument("--train-samples", type=int, default=6000)
    parser.add_argument("--valid-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--generation-samples", type=int, default=128)
    parser.add_argument("--max-scan", type=int, default=120000)
    parser.add_argument("--min-len", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=31)
    parser.add_argument("--heap-width", type=int, default=32)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.max_len + 1 > args.heap_width:
        raise ValueError("heap width must hold source plus EOS")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    processor = spm.SentencePieceProcessor(model_file=args.spm_model)
    rows, sampling = adaptive.load_rows(args, processor)
    pieces = processor.get_piece_size()
    pad, bos, eos, vocab = pieces, processor.bos_id(), processor.eos_id(), pieces + 1
    splits = [
        rows[: args.train_samples],
        rows[args.train_samples : args.train_samples + args.valid_samples],
        rows[args.train_samples + args.valid_samples :],
    ]
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, dict] = {}
    started = time.time()
    for arm in ARMS:
        results[arm] = train_arm(
            arm, splits, args, vocab, pad, bos, eos, processor,
        )
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    shared_hashes = {result["initial_shared_sha256"] for result in results.values()}
    fold_counts = [result["fold_parameters"] for result in results.values()]
    summary = {
        "claim_scope": "one-seed real-corpus mechanism smoke only",
        "host": socket.gethostname(),
        "seconds": time.time() - started,
        "config": vars(args) | {"evidence_dir": str(args.evidence_dir)},
        "data": {
            "direction": "en_to_zh",
            "selected_rows_sha256": selected_rows_hash(rows),
            "spm_sha256": sha256_file(Path(args.spm_model)),
            **sampling,
        },
        "contracts": {
            "shared_initial_state_equal": len(shared_hashes) == 1,
            "shared_initial_sha256": next(iter(shared_hashes)),
            "fold_parameter_spread_fraction": (
                max(fold_counts) - min(fold_counts)
            ) / max(fold_counts),
            "root_only_decoder": True,
            "same_selected_rows_and_batch_seed": True,
        },
        "results": results,
        "boundary": (
            "A short one-seed corpus smoke can identify training signal or implementation failure. "
            "It cannot establish architecture superiority or a natural-language claim."
        ),
    }
    summary_path = args.evidence_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    examples_path = args.evidence_dir / "examples.json"
    examples_path.write_text(
        json.dumps(
            {arm: result["generation"]["examples"] for arm, result in results.items()},
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    trace_path = args.evidence_dir / "trace.jsonl"
    trace_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for result in results.values() for row in result["trace"]
        ),
        encoding="utf-8",
    )
    readme_path = args.evidence_dir / "README.md"
    readme_path.write_text(
        "# Real-corpus matched FOLD relation smoke\n\n"
        "One deterministic WMT English-Chinese corpus slice compares lifting, "
        "a parameter-matched MLP FOLD, and a parameter-matched bilinear FOLD. "
        "The decoder receives only the root. See `summary.json` for contracts, "
        "metrics, interventions, and the claim boundary.\n",
        encoding="utf-8",
    )
    (args.evidence_dir / "SHA256SUMS").write_text(
        "".join(
            f"{sha256_file(path)}  {path.name}\n"
            for path in (summary_path, examples_path, trace_path, readme_path)
        ),
        encoding="utf-8",
    )
    compact = {
        arm: {
            "fold_parameters": result["fold_parameters"],
            "test_nll": result["test"]["nll"],
            "generation_bleu4": result["generation"]["token_bleu4"],
            "source_shuffle_damage": result["source_shuffle_damage"],
            "pair_break_damage": result["pair_break_damage"],
            "relation_ablation_damage": result["relation_ablation_damage"],
        }
        for arm, result in results.items()
    }
    print(json.dumps({"contracts": summary["contracts"], "results": compact}, indent=2), flush=True)


if __name__ == "__main__":
    main()
