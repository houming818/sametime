#!/usr/bin/env python3
"""Smoke-test receptive-field growth from a one-node token kernel."""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import platform
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


CLAIM = "M0-KERNEL-GROWTH-SMOKE-C01"
WINDOWS = (1, 3, 7, 15)
LEAVES = 8
NODES = 15


def build_heap(leaves: torch.Tensor) -> torch.Tensor:
    """Build a breadth-first complete heap with mean FOLD."""
    heap = leaves.new_zeros((leaves.shape[0], NODES))
    heap[:, 7:] = leaves
    for address in reversed(range(7)):
        heap[:, address] = (
            heap[:, 2 * address + 1] + heap[:, 2 * address + 2]
        ) * 0.5
    return heap


def oracle_nll(heap: torch.Tensor, leaves: torch.Tensor, window: int) -> float:
    """Exact conditional token NLL over all 2^8 leaf assignments."""
    groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    quantized = torch.round(heap[:, :window] * LEAVES).to(torch.int64)
    for row, signature in enumerate(quantized.tolist()):
        groups[tuple(signature)].append(row)

    total = 0.0
    count = 0
    for indices in groups.values():
        target = leaves[indices]
        probability = target.mean(dim=0)
        for value in target:
            # Exact 0/1 probabilities incur zero loss because the exhaustive
            # conditional group contains no contradictory target.
            selected = torch.where(value.bool(), probability, 1.0 - probability)
            finite = selected[selected.gt(0)]
            total += float(-finite.log().sum())
            count += value.numel()
    return total / count


class TreeHeapKernelReadout(nn.Module):
    """A 15-slot parameter heap whose non-root paths start at zero."""

    def __init__(self, hidden: int):
        super().__init__()
        self.root = nn.Sequential(nn.Linear(1, hidden), nn.Tanh())
        self.path_kernel = nn.Parameter(torch.zeros(NODES - 1, hidden))
        self.decoder = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2 * hidden),
            nn.GELU(),
            nn.Linear(2 * hidden, LEAVES * 2),
        )

    def forward(self, heap: torch.Tensor, window: int) -> torch.Tensor:
        state = self.root(heap[:, :1])
        active = max(0, window - 1)
        if active:
            state = state + heap[:, 1:window] @ self.path_kernel[:active]
        return self.decoder(state).reshape(heap.shape[0], LEAVES, 2)


@torch.no_grad()
def metrics(model, heap, leaves, window: int) -> dict:
    logits = model(heap, window)
    loss = F.cross_entropy(logits.reshape(-1, 2), leaves.long().reshape(-1))
    prediction = logits.argmax(dim=-1)
    token_accuracy = prediction.eq(leaves.long()).float().mean()
    sequence_exact = prediction.eq(leaves.long()).all(dim=-1).float().mean()

    mirrored_heap = build_heap(leaves.flip(1))
    mirrored_logits = model(mirrored_heap, window)
    mirrored_loss = F.cross_entropy(
        mirrored_logits.reshape(-1, 2), leaves.long().reshape(-1),
    )
    return {
        "learned_nll": float(loss),
        "token_accuracy": float(token_accuracy),
        "sequence_exact": float(sequence_exact),
        "mirror_nll": float(mirrored_loss),
        "mirror_damage": float(mirrored_loss - loss),
        "active_path_norm": float(model.path_kernel[: max(0, window - 1)].norm()),
    }


def train_arm(initial_state, heap, leaves, window, hidden, steps, lr):
    model = TreeHeapKernelReadout(hidden)
    model.load_state_dict(copy.deepcopy(initial_state))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    trace = []
    for step in range(steps + 1):
        logits = model(heap, window)
        loss = F.cross_entropy(logits.reshape(-1, 2), leaves.long().reshape(-1))
        if step in {0, 1, 10, 100, 500, 1000, steps}:
            trace.append({"step": step, "nll": float(loss.detach())})
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    result = metrics(model, heap, leaves, window)
    result["trace"] = trace
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260810)
    parser.add_argument(
        "--output",
        default="ara/m0-treeheap-math/evidence/kernel_receptive_field_growth_smoke",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    leaves = torch.tensor(
        list(itertools.product((0.0, 1.0), repeat=LEAVES)),
        dtype=torch.float32,
    )
    heap = build_heap(leaves)

    base = TreeHeapKernelReadout(args.hidden)
    initial_state = copy.deepcopy(base.state_dict())
    with torch.no_grad():
        initial_logits = {window: base(heap, window) for window in WINDOWS}
    initial_max_diff = max(
        float((initial_logits[1] - initial_logits[window]).abs().max())
        for window in WINDOWS[1:]
    )

    started = time.time()
    arms = {}
    for window in WINDOWS:
        arms[str(window)] = {
            "oracle_nll": oracle_nll(heap, leaves, window),
            **train_arm(
                initial_state, heap, leaves, window,
                args.hidden, args.steps, args.lr,
            ),
        }

    oracle_curve = [arms[str(window)]["oracle_nll"] for window in WINDOWS]
    learned_curve = [arms[str(window)]["learned_nll"] for window in WINDOWS]
    result = {
        "claim": CLAIM,
        "status": "mechanism_smoke",
        "seed": args.seed,
        "samples": int(leaves.shape[0]),
        "leaf_tokens": LEAVES,
        "windows": list(WINDOWS),
        "steps": args.steps,
        "hidden": args.hidden,
        "learning_rate": args.lr,
        "initial_max_logit_diff": initial_max_diff,
        "same_parameter_count_each_arm": sum(p.numel() for p in base.parameters()),
        "arms": arms,
        "gates": {
            "G1_initial_conservative_extension": initial_max_diff < 1e-7,
            "G2_oracle_nll_strictly_decreases": all(
                left > right for left, right in zip(oracle_curve, oracle_curve[1:])
            ),
            "G3_learned_nll_strictly_decreases": all(
                left > right for left, right in zip(learned_curve, learned_curve[1:])
            ),
            "G4_full_window_token_accuracy": arms["15"]["token_accuracy"] > 0.999,
            "G5_full_window_sequence_exact": arms["15"]["sequence_exact"] > 0.999,
            "G6_full_window_mirror_causal": arms["15"]["mirror_damage"] > 0.5,
            "G7_nontrivial_path_learning": all(
                arms[str(window)]["active_path_norm"] > 1e-4
                for window in WINDOWS[1:]
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "elapsed_sec": time.time() - started,
        "interpretation_boundary": (
            "This smoke tests addressed receptive-field growth only; it makes "
            "no language, grammar, encoder-induction, or product claim."
        ),
    }
    result["passed"] = all(result["gates"].values())

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    rows = [
        "# TreeHeap Kernel receptive-field growth smoke",
        "",
        f"- Claim: `{CLAIM}`",
        f"- Passed: `{result['passed']}`",
        f"- Initial maximum logit difference: `{initial_max_diff:.3e}`",
        "",
        "| window | oracle NLL | learned NLL | token acc | sequence exact | mirror damage |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for window in WINDOWS:
        arm = arms[str(window)]
        rows.append(
            f"| {window} | {arm['oracle_nll']:.6f} | {arm['learned_nll']:.6f} | "
            f"{arm['token_accuracy']:.6f} | {arm['sequence_exact']:.6f} | "
            f"{arm['mirror_damage']:.6f} |"
        )
    rows.extend([
        "",
        "This is a mechanism smoke only. The hierarchy is constructed by a known mean FOLD; "
        "the run does not show that language or a learned encoder induces such a hierarchy.",
        "",
    ])
    (output / "README.md").write_text("\n".join(rows), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
