#!/usr/bin/env python3
"""Controlled whole-sentence HPE composition experiment."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_root_unfold_token_embedding import derive_root_unfold_embedding


EPS = 1e-8
ROOTS = [
    "葡萄", "苹果", "香蕉", "芒果", "桃", "梨", "草莓", "蓝莓",
    "橙", "柠檬", "西瓜", "菠萝", "红薯", "土豆", "玉米", "花生",
    "芝麻", "栗子", "牛肉", "猪肉", "鸡肉", "鱼肉", "豆腐", "牛奶",
]
MODIFIERS = ["干", "汁", "酒", "酱", "粉", "片", "糕", "汤"]
PREDICATES = [
    "甜", "酸", "鲜", "香", "耐储存", "有嚼劲", "可饮用", "液体",
    "含酒精", "浓稠", "可食用", "粉末", "可冲泡", "片状", "柔软", "温热",
]
FUNCTIONS = ["是", "的", "很", "通常", "味道", "口感", "可以", "属于"]
MODIFIER_ATTRS = {
    "干": ("耐储存", "有嚼劲"), "汁": ("可饮用", "液体"),
    "酒": ("可饮用", "含酒精"), "酱": ("浓稠", "可食用"),
    "粉": ("粉末", "可冲泡"), "片": ("片状", "可食用"),
    "糕": ("柔软", "可食用"), "汤": ("液体", "温热"),
}
TEMPLATES = [
    ("是",), ("通常", "很"), ("味道", "是"), ("口感", "是"),
    ("可以",), ("属于",),
]


def normalize(x: torch.Tensor) -> torch.Tensor:
    return x.clamp_min(EPS) / x.clamp_min(EPS).sum(dim=-1, keepdim=True)


def root_attr(index: int) -> str:
    if index < 8:
        return "甜"
    if index < 12:
        return "酸"
    if index < 18:
        return "香"
    return "鲜"


def heldout_pair(root_index: int, modifier_index: int) -> bool:
    return (root_index * 5 + modifier_index * 3) % 4 == 0


def build_vocab(root_count: int, modifier_count: int) -> Tuple[List[str], Dict[str, int]]:
    vocab = ROOTS[:root_count] + MODIFIERS[:modifier_count] + PREDICATES + FUNCTIONS
    return vocab, {token: index for index, token in enumerate(vocab)}


def build_examples(root_count: int, modifier_count: int, stoi: Dict[str, int]):
    train, test = [], []
    for ri, root in enumerate(ROOTS[:root_count]):
        for mi, modifier in enumerate(MODIFIERS[:modifier_count]):
            gold = [root_attr(ri), *MODIFIER_ATTRS[modifier]]
            target = test if heldout_pair(ri, mi) else train
            for template in TEMPLATES:
                target.append({
                    "root": root,
                    "modifier": modifier,
                    "prefix": [stoi[root], stoi[modifier], *[stoi[x] for x in template]],
                    "gold": [stoi[x] for x in gold],
                    "gold_words": gold,
                    "template": list(template),
                })
    return train, test


def context_counts(examples: Sequence[dict], vocab_size: int, window: int = 3) -> torch.Tensor:
    counts = torch.zeros((vocab_size, vocab_size), dtype=torch.float64)
    for item in examples:
        for target in item["gold"]:
            row = [*item["prefix"], target]
            for pos, center in enumerate(row):
                lo, hi = max(0, pos - window), min(len(row), pos + window + 1)
                for other in range(lo, hi):
                    if other != pos:
                        counts[center, row[other]] += 1.0
    return counts


class Additive(nn.Module):
    def __init__(self, q: torch.Tensor, predicate_ids: torch.Tensor):
        super().__init__()
        self.register_buffer("q", q)
        self.register_buffer("predicate_ids", predicate_ids)
        self.decoder = nn.Linear(q.shape[1], len(predicate_ids))

    def state(self, prefix: torch.Tensor) -> torch.Tensor:
        return normalize(self.q[prefix].sum(dim=1))

    def forward(self, prefix: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.state(prefix))


class StaticBayes(Additive):
    def __init__(self, q: torch.Tensor, rho: torch.Tensor, predicate_ids: torch.Tensor):
        super().__init__(q, predicate_ids)
        self.register_buffer("rho", rho)

    def state(self, prefix: torch.Tensor) -> torch.Tensor:
        likelihood = self.q[prefix] / self.rho[None, None, :]
        return normalize(self.rho[None, :] * likelihood.prod(dim=1))


class HPE(Additive):
    def __init__(self, q: torch.Tensor, rho: torch.Tensor, predicate_ids: torch.Tensor):
        super().__init__(q, predicate_ids)
        leaves = q.shape[1]
        self.register_buffer("rho", rho)
        self.left = nn.Parameter(torch.eye(leaves))
        self.right = nn.Parameter(torch.eye(leaves))
        self.bias = nn.Parameter(torch.zeros(leaves))

    def compose(self, left_state: torch.Tensor, right_state: torch.Tensor) -> torch.Tensor:
        left_ratio = (left_state / self.rho).clamp_min(EPS).log()
        right_ratio = (right_state / self.rho).clamp_min(EPS).log()
        logits = self.rho.log() + left_ratio @ self.left + right_ratio @ self.right + self.bias
        return logits.softmax(dim=-1)

    def state(self, prefix: torch.Tensor) -> torch.Tensor:
        state = self.rho[None, :].expand(prefix.shape[0], -1)
        for pos in range(prefix.shape[1]):
            state = self.compose(state, self.q[prefix[:, pos]])
        return state


class GRUControl(Additive):
    def __init__(self, q: torch.Tensor, predicate_ids: torch.Tensor):
        super().__init__(q, predicate_ids)
        self.gru = nn.GRU(q.shape[1], q.shape[1], batch_first=True)

    def state(self, prefix: torch.Tensor) -> torch.Tensor:
        _output, hidden = self.gru(self.q[prefix])
        return hidden[-1]


def tensors(examples: Sequence[dict], predicate_start: int):
    groups: Dict[int, List[dict]] = {}
    for item in examples:
        groups.setdefault(len(item["prefix"]), []).append(item)
    batches = []
    for length, rows in groups.items():
        prefix = torch.tensor([row["prefix"] for row in rows], dtype=torch.long)
        target = torch.zeros((len(rows), len(PREDICATES)), dtype=torch.float32)
        for index, row in enumerate(rows):
            target[index, torch.tensor(row["gold"]) - predicate_start] = 1.0 / len(row["gold"])
        batches.append((prefix, target, rows))
    return batches


def fit(model: nn.Module, train_batches, steps: int, lr: float, device: str):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    for step in range(steps + 1):
        losses = []
        for prefix, target, _rows in train_batches:
            logits = model(prefix.to(device))
            losses.append(-(target.to(device) * logits.log_softmax(dim=-1)).sum(dim=1).mean())
        loss = torch.stack(losses).mean()
        if step in (0, steps) or step % max(1, steps // 5) == 0:
            trace.append({"step": step, "loss": float(loss.detach().cpu())})
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return trace


@torch.no_grad()
def evaluate(model: nn.Module, batches, device: str) -> Dict[str, object]:
    total_nll = total_mass = correct = count = 0.0
    examples = []
    max_norm_error = 0.0
    for prefix, target, rows in batches:
        prefix = prefix.to(device)
        state = model.state(prefix)
        max_norm_error = max(max_norm_error, float((state.sum(dim=1) - 1).abs().max().cpu())) if not isinstance(model, GRUControl) else max_norm_error
        probability = model(prefix).softmax(dim=-1).cpu()
        gold_mask = target > 0
        gold_mass = (probability * gold_mask).sum(dim=1).clamp_min(EPS)
        total_nll += float((-gold_mass.log()).sum())
        total_mass += float(gold_mass.sum())
        correct += float(gold_mask.gather(1, probability.argmax(dim=1, keepdim=True)).sum())
        count += len(rows)
        for row, probs, mass in zip(rows, probability, gold_mass):
            if row["root"] == "葡萄" and row["modifier"] == "干" and len(examples) < 3:
                top = probs.topk(5)
                examples.append({
                    "surface": row["root"] + row["modifier"] + "".join(row["template"]),
                    "gold": row["gold_words"],
                    "gold_mass": float(mass),
                    "top5": [[PREDICATES[int(i)], float(v)] for v, i in zip(top.values, top.indices)],
                })
    return {
        "gold_set_nll": total_nll / count,
        "gold_mass": total_mass / count,
        "top1_in_gold": correct / count,
        "state_normalization_max_abs": max_norm_error,
        "examples": examples,
    }


@torch.no_grad()
def order_js(model: HPE, examples: Sequence[dict], device: str) -> float:
    values = []
    for item in examples:
        a = torch.tensor([[item["prefix"][0], item["prefix"][1]]], device=device)
        b = torch.tensor([[item["prefix"][1], item["prefix"][0]]], device=device)
        p, q = model.state(a)[0], model.state(b)[0]
        m = 0.5 * (p + q)
        values.append(float((0.5 * (p * (p / m).log()).sum() + 0.5 * (q * (q / m).log()).sum()).cpu()))
    return sum(values) / len(values)


def run(args: argparse.Namespace) -> Dict[str, object]:
    started = time.time()
    torch.manual_seed(args.seed)
    vocab, stoi = build_vocab(args.roots, args.modifiers)
    train, test = build_examples(args.roots, args.modifiers, stoi)
    counts = context_counts(train, len(vocab))
    if len(vocab) % args.leaves:
        raise ValueError("vocabulary size must be divisible by leaves")
    q_sqrt, embedding_audit = derive_root_unfold_embedding(
        counts, args.leaves, steps=args.embedding_steps,
        learning_rate=args.learning_rate, device=args.device,
    )
    q = normalize(q_sqrt.to(torch.float32).square())
    frequency = counts.sum(dim=1).to(torch.float32) + 0.1
    p_token = frequency / frequency.sum()
    rho = normalize((p_token[:, None] * q).sum(dim=0))
    predicate_start = args.roots + args.modifiers
    predicate_ids = torch.arange(predicate_start, predicate_start + len(PREDICATES))
    train_batches = tensors(train, predicate_start)
    test_batches = tensors(test, predicate_start)
    generator = torch.Generator().manual_seed(args.seed + 1000)
    shuffled_q = q[torch.randperm(len(q), generator=generator)]
    shuffled_rho = normalize((p_token[:, None] * shuffled_q).sum(dim=0))
    constructors = {
        "additive": lambda: Additive(q, predicate_ids),
        "static_bayes": lambda: StaticBayes(q, rho, predicate_ids),
        "hpe": lambda: HPE(q, rho, predicate_ids),
        "gru": lambda: GRUControl(q, predicate_ids),
        "shuffled_hpe": lambda: HPE(shuffled_q, shuffled_rho, predicate_ids),
    }
    arms = {}
    for name, constructor in constructors.items():
        # Recreate every arm from the same RNG state. Architectures differ, but
        # identical parameter shapes (HPE and shuffled HPE) now match exactly.
        torch.manual_seed(args.seed)
        model = constructor()
        trace = fit(model, train_batches, args.steps, args.learning_rate, args.device)
        metrics = evaluate(model, test_batches, args.device)
        metrics["trace"] = trace
        if isinstance(model, HPE):
            metrics["reverse_compound_state_js"] = order_js(model, test, args.device)
        arms[name] = metrics
    finite = all(math.isfinite(value) for metrics in arms.values() for key, value in metrics.items() if isinstance(value, float))
    gates = {
        "finite_metrics": finite,
        "normalized_states": max(arms[name]["state_normalization_max_abs"] for name in ("additive", "static_bayes", "hpe", "shuffled_hpe")) < 1e-6,
        "task_learnable_gru_top1_ge_0_90": arms["gru"]["top1_in_gold"] >= 0.90,
        "hpe_top1_ge_0_80_smoke": arms["hpe"]["top1_in_gold"] >= 0.80,
        "hpe_order_js_gt_1e_4": arms["hpe"]["reverse_compound_state_js"] > 1e-4,
    }
    return {
        "claim": "S1-HPE-C01",
        "experiment": "P-S1-HPE-H01",
        "config": vars(args),
        "data": {
            "vocab_size": len(vocab), "train_compounds": len(train) // len(TEMPLATES),
            "heldout_compounds": len(test) // len(TEMPLATES),
            "train_examples": len(train), "heldout_examples": len(test),
            "split_policy": "(root_index*5 + modifier_index*3) % 4 == 0",
        },
        "embedding_audit": embedding_audit,
        "arms": arms,
        "gates": gates,
        "smoke_operational": all(gates.values()),
        "elapsed_seconds": time.time() - started,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--roots", type=int, default=12)
    parser.add_argument("--modifiers", type=int, default=4)
    parser.add_argument("--leaves", type=int, default=4)
    parser.add_argument("--embedding-steps", type=int, default=80)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=19701)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = run(args)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "command.txt").write_text(" ".join(__import__("sys").argv) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
