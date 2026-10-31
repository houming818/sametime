#!/usr/bin/env python3
"""Real-corpus, matched-parameter matrix-view exploratory smoke."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
from torch import nn
import torch.nn.functional as F

WIDTH = 8
ARMS = ("original", "matrix_constant", "matrix_sincos")


def source_indices():
    positions = torch.arange(WIDTH)
    return torch.stack([positions] * 4 + [positions ^ 1, positions ^ 2,
                       positions ^ 4, 7 - positions], dim=1)


def coefficient_table():
    position = torch.arange(WIDTH, dtype=torch.float32)[:, None]
    frequency = torch.tensor([1.0, .5, .25, .125])[None, :]
    angle = (position + 1) * frequency
    return torch.cat([torch.ones(WIDTH, 4),
                      torch.sin(angle[:, :2]), torch.cos(angle[:, 2:])], dim=1)


def mix_embeddings(hidden, arm):
    indices = source_indices().to(hidden.device)
    if arm == "original":
        indices = torch.arange(WIDTH, device=hidden.device)[:, None].expand(WIDTH, WIDTH)
    # [batch, leaf, column, dimension]: each cell is a full embedding.
    matrix = hidden[:, indices, :]
    weights = coefficient_table().to(hidden.device) if arm == "matrix_sincos" else torch.ones(WIDTH, WIDTH, device=hidden.device)
    return (matrix * weights[None, :, :, None]).sum(dim=2) / WIDTH


class FoldPredictor(nn.Module):
    def __init__(self, vocab, dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.fold = nn.Linear(dim * 2, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, token_ids, arm):
        hidden = mix_embeddings(self.embedding(token_ids), arm)
        while hidden.shape[1] > 1:
            hidden = torch.tanh(self.fold(torch.cat((hidden[:, 0::2], hidden[:, 1::2]), dim=-1)))
        return self.head(hidden[:, 0])


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(path, tokenizer, train_limit, valid_limit, test_limit):
    limits = {"train": train_limit, "valid": valid_limit, "test": test_limit}
    result = {name: [] for name in limits}
    seen = set()
    scanned = 0
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            scanned += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 2:
                continue
            text = " ".join(fields[1].split())
            digest = hashlib.sha256(text.encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            bucket = int.from_bytes(digest[:8], "big") % 100
            split = "test" if bucket < 10 else "valid" if bucket < 20 else "train"
            if len(result[split]) >= limits[split]:
                continue
            tokens = tokenizer.encode(text, out_type=int)
            if len(tokens) < WIDTH + 1:
                continue
            start = int.from_bytes(digest[8:12], "big") % (len(tokens) - WIDTH)
            result[split].append(tokens[start:start + WIDTH + 1])
            if all(len(result[k]) >= limits[k] for k in limits):
                break
    if any(len(result[k]) < limits[k] for k in limits):
        raise RuntimeError(f"insufficient data: { {k: len(v) for k, v in result.items()} }")
    return {k: torch.tensor(v, dtype=torch.long) for k, v in result.items()}, scanned


@torch.no_grad()
def evaluate(model, data, arm, device, batch):
    losses, hits = [], []
    for start in range(0, len(data), batch):
        sample = data[start:start + batch].to(device)
        logits = model(sample[:, :WIDTH], arm)
        losses.append(F.cross_entropy(logits, sample[:, WIDTH], reduction="none").cpu())
        hits.append((logits.argmax(-1) == sample[:, WIDTH]).cpu())
    return torch.cat(losses), torch.cat(hits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--spm", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--train-size", type=int, default=12000)
    parser.add_argument("--valid-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261031)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tokenizer = spm.SentencePieceProcessor(model_file=args.spm)
    data, scanned = load_data(args.data, tokenizer, args.train_size, args.valid_size, args.test_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    indices, weights = source_indices(), coefficient_table()
    assert torch.equal(indices[:, :4], torch.arange(WIDTH)[:, None].expand(WIDTH, 4))
    assert all(sorted(indices[:, j].tolist()) == list(range(WIDTH)) for j in range(WIDTH))
    identity = torch.eye(WIDTH).unsqueeze(0)
    assert torch.equal(mix_embeddings(identity, "original"), identity)
    print("SOURCE_INDEX_MATRIX", indices.tolist(), flush=True)
    print("SIN_COS_COEFFICIENTS", weights.tolist(), flush=True)
    print("DATA", {k: len(v) for k, v in data.items()}, "scanned", scanned, "device", device, flush=True)
    torch.manual_seed(args.seed)
    initial = FoldPredictor(tokenizer.vocab_size(), args.dim).state_dict()
    generator = torch.Generator().manual_seed(args.seed + 1)
    batches = torch.randint(len(data["train"]), (args.steps, args.batch), generator=generator)
    results, test_losses = {}, {}
    for arm in ARMS:
        model = FoldPredictor(tokenizer.vocab_size(), args.dim).to(device)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for step, batch_index in enumerate(batches):
            sample = data["train"][batch_index].to(device)
            logits = model(sample[:, :WIDTH], arm)
            loss = F.cross_entropy(logits, sample[:, WIDTH])
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss: {arm} step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 100 == 0 or step + 1 == args.steps:
                print(arm, "step", step + 1, "train_nll", float(loss), flush=True)
        valid_loss, valid_hits = evaluate(model, data["valid"], arm, device, args.batch)
        test_loss, test_hits = evaluate(model, data["test"], arm, device, args.batch)
        test_losses[arm] = test_loss
        results[arm] = {"valid_nll": float(valid_loss.mean()), "valid_top1": float(valid_hits.float().mean()),
                        "test_nll": float(test_loss.mean()), "test_top1": float(test_hits.float().mean()),
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "seconds_including_eval": time.monotonic() - start,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}
    np.savez_compressed(out / "test_per_event.npz", **{k: v.numpy() for k, v in test_losses.items()})
    summary = {"claim": "exploratory; no significance or architecture superiority claim", "args": vars(args),
               "device": str(device), "torch": torch.__version__, "spm_sha256": file_hash(args.spm),
               "data_path": args.data, "source_records_scanned": scanned,
               "data_sha256": file_hash(args.data), "split": "unique normalized English text sha256 modulo 100; 80/10/10",
               "source_indices": indices.tolist(), "coefficients": weights.tolist(), "results": results,
               "test_paired_delta_sincos_minus_original": float((test_losses["matrix_sincos"] - test_losses["original"]).mean()),
               "test_paired_delta_sincos_minus_constant": float((test_losses["matrix_sincos"] - test_losses["matrix_constant"]).mean())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
