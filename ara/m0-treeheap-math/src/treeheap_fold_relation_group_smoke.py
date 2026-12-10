#!/usr/bin/env python3
"""Matched recursive FOLD relation smoke on the exact S3 group."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


Permutation = Tuple[int, int, int]
ARMS = ("lifting", "mlp", "bilinear")


def permutations_and_table() -> Tuple[List[Permutation], torch.Tensor]:
    elements = list(itertools.permutations(range(3)))
    index = {value: i for i, value in enumerate(elements)}
    table = torch.empty((len(elements), len(elements)), dtype=torch.long)
    for i, left in enumerate(elements):
        for j, right in enumerate(elements):
            # left after right: (left o right)(x) = left(right(x)).
            product = tuple(left[right[x]] for x in range(3))
            table[i, j] = index[product]
    return elements, table


def sequence_product(tokens: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    result = tokens[:, 0]
    for column in range(1, tokens.shape[1]):
        result = table[result, tokens[:, column]]
    return result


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
    def __init__(self, dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, left: torch.Tensor, right: torch.Tensor, ablate: bool = False):
        del ablate
        return self.net(torch.cat((left, right), dim=-1))


class BilinearFold(nn.Module):
    def __init__(self, dim: int, relation_dim: int = 16):
        super().__init__()
        self.query = nn.Linear(dim, relation_dim, bias=False)
        self.key = nn.Linear(dim, relation_dim, bias=False)
        self.base = nn.Linear(2 * dim, dim)
        self.relation = nn.Linear(relation_dim, dim)

    def forward(self, left: torch.Tensor, right: torch.Tensor, ablate: bool = False):
        base = self.base(torch.cat((left, right), dim=-1))
        relation = self.query(left) * self.key(right)
        if ablate:
            relation = torch.zeros_like(relation)
        return base + self.relation(relation)


class RecursiveProductModel(nn.Module):
    def __init__(self, arm: str, dim: int, classes: int):
        super().__init__()
        # Construct shared modules before the arm-specific FOLD so their starts
        # are identical under the same seed.
        self.embedding = nn.Embedding(classes, dim)
        self.decoder = nn.Linear(dim, classes)
        self.norm = nn.LayerNorm(dim)
        if arm == "lifting":
            self.fold = LiftingFold(dim)
        elif arm == "mlp":
            self.fold = MLPFold(dim)
        elif arm == "bilinear":
            self.fold = BilinearFold(dim)
        else:
            raise ValueError(arm)

    def combine(self, left: torch.Tensor, right: torch.Tensor, ablate: bool = False):
        return torch.tanh(self.norm(self.fold(left, right, ablate)))

    def root(self, tokens: torch.Tensor, association: str = "balanced", ablate: bool = False):
        states = self.embedding(tokens)
        if association == "balanced":
            while states.shape[1] > 1:
                if states.shape[1] % 2:
                    raise ValueError("balanced evaluation requires power-of-two length")
                states = self.combine(states[:, 0::2], states[:, 1::2], ablate)
            return states[:, 0]
        if association == "left":
            state = states[:, 0]
            for column in range(1, states.shape[1]):
                state = self.combine(state, states[:, column], ablate)
            return state
        raise ValueError(association)

    def forward(self, tokens: torch.Tensor, association: str = "balanced", ablate: bool = False):
        return self.decoder(self.root(tokens, association, ablate))


def parameter_count(model: nn.Module) -> int:
    return sum(value.numel() for value in model.parameters() if value.requires_grad)


def state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def batches(
    steps: int,
    batch_size: int,
    classes: int,
    table: torch.Tensor,
    seed: int,
) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for step in range(steps):
        length = 2 if step % 2 == 0 else 4
        tokens = torch.randint(classes, (batch_size, length), generator=generator)
        yield tokens, sequence_product(tokens, table)


@torch.no_grad()
def evaluate(
    model: RecursiveProductModel,
    table_cpu: torch.Tensor,
    length: int,
    samples: int,
    seed: int,
    device: torch.device,
    association: str = "balanced",
    ablate: bool = False,
) -> Dict[str, float]:
    model.eval()
    if length == 2:
        tokens = torch.tensor(list(itertools.product(range(6), repeat=2)), dtype=torch.long)
    elif length == 4 and samples >= 6 ** 4:
        tokens = torch.tensor(list(itertools.product(range(6), repeat=4)), dtype=torch.long)
    else:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        tokens = torch.randint(6, (samples, length), generator=generator)
    target = sequence_product(tokens, table_cpu)
    total_loss = 0.0
    correct = 0
    count = 0
    chunk = 1024
    for start in range(0, tokens.shape[0], chunk):
        x = tokens[start:start + chunk].to(device)
        y = target[start:start + chunk].to(device)
        logits = model(x, association, ablate)
        total_loss += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int(logits.argmax(-1).eq(y).sum())
        count += y.numel()
    return {"nll": total_loss / count, "accuracy": correct / count, "samples": count}


@torch.no_grad()
def relation_diagnostics(
    model: RecursiveProductModel,
    table: torch.Tensor,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    elements, _ = permutations_and_table()
    noncommuting = []
    for left in range(6):
        for right in range(6):
            if table[left, right] != table[right, left]:
                noncommuting.append((left, right))
    pairs = torch.tensor(noncommuting, dtype=torch.long)
    swapped = pairs.flip(1)
    target = sequence_product(pairs, table)
    swapped_target = sequence_product(swapped, table)
    pred = model(pairs.to(device)).argmax(-1).cpu()
    swapped_pred = model(swapped.to(device)).argmax(-1).cpu()
    swap_both_correct = (pred.eq(target) & swapped_pred.eq(swapped_target)).float().mean()

    generator = torch.Generator(device="cpu").manual_seed(seed)
    seq = torch.randint(6, (4096, 8), generator=generator)
    balanced = model(seq.to(device), "balanced").argmax(-1).cpu()
    left = model(seq.to(device), "left").argmax(-1).cpu()
    target8 = sequence_product(seq, table)
    return {
        "noncommuting_pairs": len(noncommuting),
        "swap_both_correct": float(swap_both_correct),
        "rebracket_prediction_agreement": float(balanced.eq(left).float().mean()),
        "balanced_accuracy": float(balanced.eq(target8).float().mean()),
        "left_accuracy": float(left.eq(target8).float().mean()),
    }


def train_arm(args, arm: str, seed: int, table_cpu: torch.Tensor, device: torch.device):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = RecursiveProductModel(arm, args.dim, 6).to(device)
    initial_hash = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    trace = []
    started = time.time()
    for step, (tokens, target) in enumerate(
        batches(args.steps, args.batch_size, 6, table_cpu, seed + 10_000), start=1
    ):
        model.train()
        tokens, target = tokens.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        loss = F.cross_entropy(logits, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss for {arm} seed {seed} step {step}")
        loss.backward()
        finite_grad = all(
            value.grad is None or torch.isfinite(value.grad).all()
            for value in model.parameters()
        )
        if not finite_grad:
            raise RuntimeError(f"non-finite gradient for {arm} seed {seed} step {step}")
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            accuracy = float(logits.argmax(-1).eq(target).float().mean())
            trace.append({"step": step, "loss": float(loss.detach()), "batch_accuracy": accuracy})

    evaluations = {}
    for length in (2, 4, 8, 16):
        evaluations[str(length)] = evaluate(
            model, table_cpu, length, args.eval_samples, seed + 20_000 + length,
            device,
        )
    diagnostics = relation_diagnostics(model, table_cpu, device, seed + 30_000)
    ablation = None
    if arm == "bilinear":
        ablation = {
            str(length): evaluate(
                model, table_cpu, length, args.eval_samples,
                seed + 40_000 + length, device, ablate=True,
            )
            for length in (2, 4, 8, 16)
        }
    return {
        "arm": arm,
        "seed": seed,
        "parameters": parameter_count(model),
        "initial_state_sha256": initial_hash,
        "final_state_sha256": state_hash(model),
        "elapsed_sec": time.time() - started,
        "trace": trace,
        "evaluation": evaluations,
        "diagnostics": diagnostics,
        "relation_ablation": ablation,
    }


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dim", type=int, default=24)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--eval-samples", type=int, default=4096)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--seeds", type=int, nargs="+", default=[4101, 4102, 4103])
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    elements, table_cpu = permutations_and_table()
    device = torch.device(args.device)
    runs = []
    for seed in args.seeds:
        for arm in ARMS:
            result = train_arm(args, arm, seed, table_cpu, device)
            runs.append(result)
            print(
                f"arm={arm} seed={seed} "
                f"acc2={result['evaluation']['2']['accuracy']:.4f} "
                f"acc4={result['evaluation']['4']['accuracy']:.4f} "
                f"acc8={result['evaluation']['8']['accuracy']:.4f} "
                f"acc16={result['evaluation']['16']['accuracy']:.4f}",
                flush=True,
            )

    aggregate = {}
    for arm in ARMS:
        selected = [run for run in runs if run["arm"] == arm]
        aggregate[arm] = {
            "parameters": selected[0]["parameters"],
            "mean_accuracy": {
                length: mean([run["evaluation"][length]["accuracy"] for run in selected])
                for length in ("2", "4", "8", "16")
            },
            "mean_swap_both_correct": mean([
                run["diagnostics"]["swap_both_correct"] for run in selected
            ]),
            "mean_rebracket_agreement": mean([
                run["diagnostics"]["rebracket_prediction_agreement"] for run in selected
            ]),
        }
        if arm == "bilinear":
            aggregate[arm]["mean_ablation_accuracy"] = {
                length: mean([
                    run["relation_ablation"][length]["accuracy"] for run in selected
                ])
                for length in ("2", "4", "8", "16")
            }

    parameter_values = [aggregate[arm]["parameters"] for arm in ARMS]
    summary = {
        "claim_scope": "mechanism smoke only",
        "question": "Does explicit bilinear interaction improve recursive FOLD relation closure?",
        "device": str(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "config": vars(args) | {"output_dir": str(args.output_dir)},
        "group": {"name": "S3", "elements": elements, "table": table_cpu.tolist()},
        "parameter_count_spread_fraction": (max(parameter_values) - min(parameter_values)) / max(parameter_values),
        "aggregate": aggregate,
        "runs": runs,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    digest = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    (args.output_dir / "SHA256SUMS").write_text(f"{digest}  summary.json\n", encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
