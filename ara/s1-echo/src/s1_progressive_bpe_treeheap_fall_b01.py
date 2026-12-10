#!/usr/bin/env python3
"""Progressively install BPE-style units through one inherited TreeHeap."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


EPS = 1e-9
ROOTS = [
    "葡萄", "苹果", "香蕉", "芒果", "桃", "梨", "草莓", "蓝莓",
    "橙", "柠檬", "西瓜", "菠萝", "红薯", "土豆", "玉米", "花生",
    "芝麻", "栗子", "牛肉", "猪肉", "鸡肉", "鱼肉", "豆腐", "牛奶",
]
MODIFIERS = ["干", "汁", "酒", "酱", "粉", "片", "糕", "汤"]
REPEAT_BASES = ["慢", "快", "轻", "重", "甜", "香", "看", "想"]
ROOT_ATTRS = ["甜", "酸", "香", "鲜"]
MODIFIER_ATTRS = {
    "干": ("耐储存", "有嚼劲"), "汁": ("可饮用", "液体"),
    "酒": ("可饮用", "含酒精"), "酱": ("浓稠", "可食用"),
    "粉": ("粉末", "可冲泡"), "片": ("片状", "可食用"),
    "糕": ("柔软", "可食用"), "汤": ("液体", "温热"),
}
FUNCTIONS = ["是", "的", "很", "通常", "味道", "口感", "可以", "属于"]
STAGES = ["base", "repeat", "compound", "short", "long"]


@dataclass
class Unit:
    name: str
    stage: int
    counts: torch.Tensor
    children: Optional[Tuple[str, str]] = None


def root_attr(index: int) -> str:
    return ROOT_ATTRS[min(index // 6, len(ROOT_ATTRS) - 1)]


def make_contexts() -> List[str]:
    semantic = sorted(set(ROOT_ATTRS).union(*[set(v) for v in MODIFIER_ATTRS.values()]))
    roles = ["role:root", "role:modifier", "role:function", "role:repeat",
             "role:compound", "role:short", "role:long"]
    resolution = [f"resolution:{name}" for name in STAGES]
    syntax = [f"syntax:{x}" for x in FUNCTIONS]
    return semantic + roles + resolution + syntax + ["intensity", "action"]


def add(counts: torch.Tensor, ctoi: Dict[str, int], labels: Sequence[str], weight: float = 1.0):
    for label in labels:
        counts[ctoi[label]] += weight


def build_units(root_count: int, modifier_count: int) -> Tuple[List[Unit], List[str]]:
    contexts = make_contexts()
    ctoi = {name: i for i, name in enumerate(contexts)}
    units: List[Unit] = []
    by_name: Dict[str, Unit] = {}

    def register(name: str, stage: int, labels: Sequence[str], children=None, inherited=None):
        counts = torch.full((len(contexts),), 0.05, dtype=torch.float32)
        if inherited:
            for source, scale in inherited:
                counts += by_name[source].counts * scale
        add(counts, ctoi, labels)
        unit = Unit(name, stage, counts, children)
        units.append(unit)
        by_name[name] = unit

    for ri, root in enumerate(ROOTS[:root_count]):
        register(root, 0, [root_attr(ri), "role:root", "resolution:base"])
    for modifier in MODIFIERS[:modifier_count]:
        register(modifier, 0, [*MODIFIER_ATTRS[modifier], "role:modifier", "resolution:base"])
    for token in REPEAT_BASES:
        labels = ["role:root", "resolution:base"]
        if token in ROOT_ATTRS:
            labels.append(token)
        if token in ("看", "想"):
            labels.append("action")
        register(token, 0, labels)
    for token in FUNCTIONS:
        register(token, 0, ["role:function", "resolution:base", f"syntax:{token}"])

    for token in REPEAT_BASES:
        register(token + token, 1,
                 ["role:repeat", "resolution:repeat", "intensity"],
                 (token, token), [(token, 1.6)])

    compounds = []
    for root in ROOTS[:root_count]:
        for modifier in MODIFIERS[:modifier_count]:
            name = root + modifier
            register(name, 2, ["role:compound", "resolution:compound"],
                     (root, modifier), [(root, 0.9), (modifier, 0.9)])
            compounds.append((name, root, modifier))

    for name, root, modifier in compounds:
        attr = root_attr(ROOTS.index(root))
        short = name + "是" + attr
        register(short, 3, [attr, "role:short", "resolution:short", "syntax:是"],
                 (name, "是"), [(name, 0.85), ("是", 0.55)])
        long = name + "通常是" + attr + "的"
        register(long, 4,
                 [attr, *MODIFIER_ATTRS[modifier], "role:long", "resolution:long",
                  "syntax:通常", "syntax:是", "syntax:的"],
                 (short, "的"), [(short, 0.80), ("通常", 0.35), ("的", 0.35)])
    return units, contexts


def normalize_observation(units: Sequence[Unit], device: str) -> torch.Tensor:
    counts = torch.stack([unit.counts for unit in units]).to(device)
    probability = counts / counts.sum(dim=1, keepdim=True)
    return probability.sqrt()


class SharedTreeHeap(nn.Module):
    def __init__(self, context_dim: int, leaves: int, temperature: float):
        super().__init__()
        if leaves <= 1 or leaves & (leaves - 1):
            raise ValueError("leaves must be a power of two")
        self.leaves = leaves
        self.depth = int(math.log2(leaves))
        self.temperature = temperature
        self.weights = nn.Parameter(torch.randn(leaves - 1, context_dim) * 0.02)
        self.biases = nn.Parameter(torch.zeros(leaves - 1))
        self.decoder_logits = nn.Parameter(torch.zeros(leaves, context_dim))

    def route(self, observation: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        mass = torch.ones((len(observation), 1), device=observation.device)
        levels = [mass]
        offset = 0
        error = torch.zeros((), device=observation.device)
        for level in range(self.depth):
            width = 2 ** level
            gate = torch.sigmoid(
                (observation @ self.weights[offset:offset + width].T
                 + self.biases[offset:offset + width]) / self.temperature
            )
            children = torch.stack((mass * (1.0 - gate), mass * gate), dim=2)
            mass_next = children.reshape(len(observation), width * 2)
            error = torch.maximum(error, (mass_next.sum(1) - mass.sum(1)).abs().max())
            mass = mass_next
            levels.append(mass)
            offset += width
        return mass, levels, error

    def loss(self, observation: torch.Tensor, balance_weight: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        route, _levels, conservation = self.route(observation)
        decoder = self.decoder_logits.softmax(dim=1)
        prediction = (route @ decoder).clamp_min(EPS)
        target = observation.square()
        nll = -(target * prediction.log()).sum(dim=1).mean()
        balance = (route.mean(dim=0) * self.leaves - 1.0).square().mean()
        return nll + balance_weight * balance, nll, conservation


def js_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.clamp_min(EPS), b.clamp_min(EPS)
    middle = 0.5 * (a + b)
    return 0.5 * (a * (a.log() - middle.log())).sum(1) + 0.5 * (b * (b.log() - middle.log())).sum(1)


def lcp(a: int, b: int, depth: int) -> int:
    bits_a, bits_b = f"{a:0{depth}b}", f"{b:0{depth}b}"
    return next((i for i, pair in enumerate(zip(bits_a, bits_b)) if pair[0] != pair[1]), depth)


@torch.no_grad()
def audit(model: SharedTreeHeap, units: Sequence[Unit], contexts: Sequence[str], device: str) -> Dict[str, object]:
    observation = normalize_observation(units, device)
    route, _levels, conservation = model.route(observation)
    target = observation.square()
    prediction = (route @ model.decoder_logits.softmax(dim=1)).clamp_min(EPS)
    nll = float((-(target * prediction.log()).sum(dim=1).mean()).cpu())
    leaf = route.argmax(1).cpu()
    occupancy = torch.bincount(leaf, minlength=model.leaves).float()
    used = occupancy[occupancy > 0]
    p = used / used.sum()
    names = {unit.name: i for i, unit in enumerate(units)}
    child_js, random_js, child_lcp, random_lcp = [], [], [], []
    generator = torch.Generator().manual_seed(711)
    merged = [i for i, unit in enumerate(units) if unit.children and all(x in names for x in unit.children)]
    for i in merged:
        left, right = (names[x] for x in units[i].children)
        child_js.extend([float(js_rows(route[i:i+1], route[left:left+1]).cpu()),
                         float(js_rows(route[i:i+1], route[right:right+1]).cpu())])
        child_lcp.extend([lcp(int(leaf[i]), int(leaf[left]), model.depth),
                          lcp(int(leaf[i]), int(leaf[right]), model.depth)])
        forbidden = {i, left, right}
        candidates = [j for j in range(len(units)) if j not in forbidden]
        r = candidates[int(torch.randint(len(candidates), (1,), generator=generator))]
        random_js.append(float(js_rows(route[i:i+1], route[r:r+1]).cpu()))
        random_lcp.append(lcp(int(leaf[i]), int(leaf[r]), model.depth))
    samples = []
    for name in ["葡萄", "干", "葡萄干", "葡萄干是甜", "葡萄干通常是甜的"]:
        if name not in names:
            continue
        i = names[name]
        top = prediction[i].topk(min(5, len(contexts)))
        samples.append({"unit": name, "leaf": int(leaf[i]),
                        "top_contexts": [[contexts[int(j)], float(v)] for v, j in zip(top.values.cpu(), top.indices.cpu())]})
    return {
        "unit_count": len(units), "context_nll": nll,
        "conservation_max_abs": float(conservation.cpu()),
        "leaf_used": int((occupancy > 0).sum()),
        "leaf_utilization": float((occupancy > 0).float().mean()),
        "occupancy_min": int(occupancy.min()), "occupancy_max": int(occupancy.max()),
        "occupancy_entropy": float((-(p * p.log()).sum() / math.log(model.leaves)).cpu()) if len(used) > 1 else 0.0,
        "merged_child_js": sum(child_js) / len(child_js) if child_js else None,
        "merged_random_js": sum(random_js) / len(random_js) if random_js else None,
        "merged_child_lcp": sum(child_lcp) / len(child_lcp) if child_lcp else None,
        "merged_random_lcp": sum(random_lcp) / len(random_lcp) if random_lcp else None,
        "samples": samples,
        "finite": bool(torch.isfinite(route).all() and torch.isfinite(prediction).all()),
    }


def train_steps(model: SharedTreeHeap, units: Sequence[Unit], steps: int, args, device: str) -> Tuple[List[dict], bool]:
    observation = normalize_observation(units, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    trace, finite = [], True
    for step in range(steps + 1):
        objective, nll, conservation = model.loss(observation, args.balance_weight)
        if step == 0 or step == steps or step % max(1, steps // 4) == 0:
            trace.append({"step": step, "objective": float(objective.detach().cpu()),
                          "context_nll": float(nll.detach().cpu()),
                          "conservation": float(conservation.detach().cpu())})
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        finite = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if not finite:
            break
        optimizer.step()
    return trace, finite


@torch.no_grad()
def route_snapshot(model: SharedTreeHeap, units: Sequence[Unit], device: str) -> torch.Tensor:
    return model.route(normalize_observation(units, device))[0].detach().cpu()


def run_progressive(all_units: List[Unit], contexts: List[str], args, replay: bool) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    model = SharedTreeHeap(len(contexts), args.leaves, args.temperature).to(args.device)
    stages, old_units, old_route, finite = [], [], None, True
    for stage in range(5):
        current = [unit for unit in all_units if unit.stage <= stage]
        training = current if replay else [unit for unit in all_units if unit.stage == stage]
        before = audit(model, current, contexts, args.device)
        trace, stage_finite = train_steps(model, training, args.steps, args, args.device)
        after = audit(model, current, contexts, args.device)
        drift = None
        if old_units:
            new_old_route = route_snapshot(model, old_units, args.device)
            drift = float(js_rows(old_route, new_old_route).mean())
        old_units = list(current)
        old_route = route_snapshot(model, old_units, args.device)
        finite = finite and stage_finite and after["finite"]
        stages.append({"stage": STAGES[stage], "trained_units": len(training),
                       "before": before, "after": after, "old_route_js_drift": drift,
                       "trace": trace, "finite_gradients": stage_finite})
    return {"stages": stages, "final": stages[-1]["after"], "finite": finite}


def run_all_at_once(all_units: List[Unit], contexts: List[str], args) -> Dict[str, object]:
    torch.manual_seed(args.seed)
    model = SharedTreeHeap(len(contexts), args.leaves, args.temperature).to(args.device)
    before = audit(model, all_units, contexts, args.device)
    trace, finite = train_steps(model, all_units, args.steps * 5, args, args.device)
    after = audit(model, all_units, contexts, args.device)
    return {"before": before, "after": after, "trace": trace,
            "finite": finite and after["finite"]}


def run(args) -> Dict[str, object]:
    started = time.time()
    units, contexts = build_units(args.roots, args.modifiers)
    replay = run_progressive(units, contexts, args, True)
    new_only = run_progressive(units, contexts, args, False)
    all_at_once = run_all_at_once(units, contexts, args)
    replay_stages = replay["stages"]
    mechanical_gates = {
        "finite": replay["finite"] and new_only["finite"] and all_at_once["finite"],
        "conservation_lt_1e_6": max(s["after"]["conservation_max_abs"] for s in replay_stages) < 1e-6,
        "each_replay_stage_nll_decreases": all(s["trace"][-1]["context_nll"] < s["trace"][0]["context_nll"] for s in replay_stages),
    }
    claim_gates = {
        "final_leaf_utilization_ge_0_75": replay["final"]["leaf_utilization"] >= 0.75,
        "replay_final_nll_within_0_05_of_all_at_once": replay["final"]["context_nll"] <= all_at_once["after"]["context_nll"] + 0.05,
        "replay_drift_below_new_only": sum(s["old_route_js_drift"] or 0.0 for s in replay_stages[1:]) < sum(s["old_route_js_drift"] or 0.0 for s in new_only["stages"][1:]),
        "merged_closer_to_children_js": replay["final"]["merged_child_js"] < replay["final"]["merged_random_js"],
        "merged_child_lcp_above_random": replay["final"]["merged_child_lcp"] > replay["final"]["merged_random_lcp"],
    }
    return {"claim": "S1-BPE-FALL-C01", "experiment": "P-S1-BPE-FALL-B01",
            "config": vars(args), "data": {"units": len(units), "contexts": len(contexts),
            "stage_counts": {name: sum(u.stage == i for u in units) for i, name in enumerate(STAGES)}},
            "arms": {"progressive_replay": replay, "progressive_new_only": new_only,
                     "all_at_once": all_at_once},
            "mechanical_gates": mechanical_gates, "claim_gates": claim_gates,
            "operational": all(mechanical_gates.values()),
            "elapsed_seconds": time.time() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--modifiers", type=int, default=4)
    parser.add_argument("--leaves", type=int, default=8)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--balance-weight", type=float, default=0.10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=19801)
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
