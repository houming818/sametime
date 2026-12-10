#!/usr/bin/env python3
"""A20 conditional-residual evidence FOLD dimension ladder."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_recursive_context_codec_dimension_ladder_a19 import (
    EPS,
    effective_rank,
    evaluate_logits,
    file_sha256,
    fixed_batches,
    pair_nll,
    parse_ints,
    state_hash,
    tensor_hash,
    write_json,
)


ARMS = ("residual_a19", "evidence_fold", "evidence_multiscale")


class RMSNorm(nn.Module):
    def __init__(self, dimension: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dimension))
        self.eps = eps

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps)
        return value * scale * self.weight


def state_statistics(state: torch.Tensor, mass: torch.Tensor) -> Dict[str, float]:
    value = state.detach().to(torch.float64)
    weight = mass.detach().to(torch.float64)
    return {
        "nodes": int(value.shape[1]),
        "rms": float(value.square().mean().sqrt().cpu()),
        "dimension_variance": float(value.var(dim=(0, 1), unbiased=False).mean().cpu()),
        "sample_variance": float(value.var(dim=0, unbiased=False).mean().cpu()),
        "mass_min": float(weight.min().cpu()),
        "mass_max": float(weight.max().cpu()),
        "mass_mean": float(weight.mean().cpu()),
    }


class ConditionalResidualCodec(nn.Module):
    def __init__(self, dimension: int, levels: int, feature_mean: torch.Tensor,
                 feature_std: torch.Tensor, global_logit: torch.Tensor, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.dimension = dimension
        self.levels = levels
        self.arm = arm
        self.register_buffer("feature_mean", feature_mean.reshape(1, 1, 2))
        self.register_buffer("feature_std", feature_std.reshape(1, 1, 2))
        self.register_buffer("global_logit", global_logit.reshape(1, -1))
        self.leaf_encoder = nn.Linear(2, dimension)

        if arm == "residual_a19":
            width = 4 * dimension
            self.fold_candidate = nn.Linear(width, dimension)
            self.fold_gate = nn.Linear(width, dimension)
            self.fold_norm = nn.LayerNorm(dimension)
        else:
            width = 3 * dimension + 1
            self.mean_projection = nn.Linear(dimension, dimension, bias=False)
            self.detail_projection = nn.Linear(dimension, dimension, bias=False)
            nn.init.eye_(self.mean_projection.weight)
            nn.init.orthogonal_(self.detail_projection.weight)
            self.evidence_gate = nn.Linear(width, 2 * dimension)
            nn.init.zeros_(self.evidence_gate.weight)
            nn.init.zeros_(self.evidence_gate.bias)
            self.fold_norm = RMSNorm(dimension)

        self.read_candidate = nn.Linear(dimension, 2 * dimension)
        self.read_gate = nn.Linear(dimension, 2 * dimension)
        self.read_norm = nn.LayerNorm(dimension) if arm == "residual_a19" else RMSNorm(dimension)
        self.output = nn.Linear(dimension, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def leaf_state(self, features: torch.Tensor) -> torch.Tensor:
        normalized = (features - self.feature_mean) / self.feature_std
        return torch.tanh(self.leaf_encoder(normalized))

    def fold_pair(self, left: torch.Tensor, right: torch.Tensor,
                  left_mass: torch.Tensor, right_mass: torch.Tensor) -> torch.Tensor:
        if self.arm == "residual_a19":
            pair = torch.cat((left, right, left - right, left * right), dim=-1)
            candidate = torch.tanh(self.fold_candidate(pair))
            gate = torch.sigmoid(self.fold_gate(pair))
            return self.fold_norm(0.5 * (left + right) + gate * candidate)

        total = (left_mass + right_mass).clamp_min(EPS)
        left_weight = left_mass / total
        right_weight = right_mass / total
        common = left_weight.unsqueeze(-1) * left + right_weight.unsqueeze(-1) * right
        detail = (left_weight * right_weight).sqrt().unsqueeze(-1) * (left - right)
        log_balance = (left_mass.clamp_min(EPS).log() -
                       right_mass.clamp_min(EPS).log()).clamp(-8.0, 8.0)
        gate_input = torch.cat((common, detail, common * detail,
                                log_balance.unsqueeze(-1)), dim=-1)
        gate = torch.softmax(self.evidence_gate(gate_input).reshape(
            *common.shape[:-1], 2, self.dimension), dim=-2)
        proposal = (gate[..., 0, :] * self.mean_projection(common) +
                    gate[..., 1, :] * self.detail_projection(detail))
        return self.fold_norm(proposal)

    def fold(self, features: torch.Tensor, probability: torch.Tensor):
        state = self.leaf_state(features)
        mass = probability
        statistics = [state_statistics(state, mass)]
        for _ in range(self.levels):
            left_mass, right_mass = mass[:, 0::2], mass[:, 1::2]
            state = self.fold_pair(state[:, 0::2], state[:, 1::2],
                                   left_mass, right_mass)
            mass = left_mass + right_mass
            statistics.append(state_statistics(state, mass))
        return state[:, 0], statistics

    def read_once(self, parent: torch.Tensor) -> torch.Tensor:
        candidate = torch.tanh(self.read_candidate(parent)).reshape(
            *parent.shape[:-1], 2, self.dimension)
        gate = torch.sigmoid(self.read_gate(parent)).reshape(
            *parent.shape[:-1], 2, self.dimension)
        return self.read_norm(parent.unsqueeze(-2) + gate * candidate)

    def decode(self, root: torch.Tensor, depth: int | None = None,
               branchless: bool = False) -> torch.Tensor:
        used_depth = self.levels if depth is None else depth
        state = root[:, None, :]
        for _ in range(used_depth):
            if branchless:
                state = state.repeat_interleave(2, dim=1)
            else:
                state = self.read_once(state).reshape(state.shape[0], -1, self.dimension)
        if used_depth < self.levels:
            state = state.repeat_interleave(2 ** (self.levels - used_depth), dim=1)
        return self.global_logit + self.output(state).squeeze(-1)

    def forward(self, features: torch.Tensor, probability: torch.Tensor):
        root, statistics = self.fold(features, probability)
        return self.decode(root), root, statistics

    def orthogonality_penalty(self) -> torch.Tensor:
        if self.arm == "residual_a19":
            return self.output.weight.new_zeros(())
        identity = torch.eye(self.dimension, device=self.output.weight.device)
        penalty = self.output.weight.new_zeros(())
        for layer in (self.mean_projection, self.detail_projection):
            gram = layer.weight @ layer.weight.t()
            penalty = penalty + (gram - identity).square().mean()
        return penalty


def make_features(probability: torch.Tensor, global_probability: torch.Tensor) -> torch.Tensor:
    log_ratio = probability.clamp_min(EPS).log() - global_probability.clamp_min(EPS).log()
    delta = probability - global_probability
    signed_root = delta.sign() * delta.abs().sqrt()
    return torch.stack((log_ratio, signed_root), dim=-1)


def train_arm(arm: str, dimension: int, features: torch.Tensor,
              probability: torch.Tensor, global_probability: torch.Tensor,
              fit_counts: torch.Tensor, dev_counts: torch.Tensor,
              test_counts: torch.Tensor, levels: int, epochs: int,
              batch_size: int, learning_rate: float, weight_decay: float,
              multiscale_weight: float, orthogonal_weight: float, seed: int,
              eval_epochs: List[int], out: Path) -> Dict[str, object]:
    device = probability.device
    feature_mean = features.mean(dim=(0, 1))
    feature_std = features.std(dim=(0, 1), unbiased=False).clamp_min(1e-5)
    global_logit = global_probability.clamp_min(EPS).log()
    model_seed = seed + dimension * 1009
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    model = ConditionalResidualCodec(
        dimension, levels, feature_mean, feature_std, global_logit, arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(probability) / batch_size)
    total_steps = epochs * steps_per_epoch
    eval_steps = {0, total_steps}
    for epoch in eval_epochs:
        eval_steps.add(epoch * steps_per_epoch)
    trajectory = []
    finite = True
    maximum_gradient_norm = 0.0
    started = time.time()

    def snapshot(step: int) -> None:
        model.eval()
        with torch.no_grad():
            logits, root, fold_statistics = model(features, probability)
            row = {
                "step": step,
                "epoch": step / steps_per_epoch,
                "fit": evaluate_logits(logits, fit_counts),
                "dev": evaluate_logits(logits, dev_counts),
                "test": evaluate_logits(logits, test_counts),
                "root": effective_rank(root),
                "fold_levels": fold_statistics,
            }
        trajectory.append(row)
        print(json.dumps({"arm": arm, "dimension": dimension, **row}), flush=True)
        model.train()

    snapshot(0)
    for step, batch_cpu in fixed_batches(len(probability), batch_size, epochs, seed + 17):
        batch = batch_cpu.to(device)
        logits, root, _ = model(features[batch], probability[batch])
        loss = pair_nll(logits, fit_counts[batch])
        if arm == "evidence_multiscale" and multiscale_weight > 0.0:
            partial = [pair_nll(model.decode(root, depth=depth), fit_counts[batch])
                       for depth in (2, 4, 6, 8)]
            loss = loss + multiscale_weight * torch.stack(partial).mean()
        loss = loss + orthogonal_weight * model.orthogonality_penalty()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters()
                     if parameter.grad is not None]
        finite = finite and bool(torch.isfinite(loss)) and all(
            bool(torch.isfinite(gradient).all()) for gradient in gradients)
        gradient_norm = math.sqrt(sum(float(gradient.detach().square().sum().cpu())
                                      for gradient in gradients))
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        if not finite:
            raise RuntimeError(f"non-finite state arm={arm} d={dimension} step={step}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step + 1 in eval_steps:
            snapshot(step + 1)

    model.eval()
    with torch.no_grad():
        final_logits, root, fold_statistics = model(features, probability)
        depth_curve = [{
            "read_depth": depth,
            "distinct_regions": 2 ** depth,
            "test": evaluate_logits(model.decode(root, depth=depth), test_counts),
        } for depth in range(levels + 1)]
        generator = torch.Generator(device="cpu").manual_seed(seed + 9000 + dimension)
        permutation = torch.randperm(len(root), generator=generator).to(device)
        controls = {
            "shuffled_root_test": evaluate_logits(model.decode(root[permutation]), test_counts),
            "zero_root_test": evaluate_logits(model.decode(torch.zeros_like(root)), test_counts),
            "branchless_read_test": evaluate_logits(
                model.decode(root, branchless=True), test_counts),
            "shuffle_permutation_sha256": tensor_hash(permutation),
        }
        final = {
            "fit": evaluate_logits(final_logits, fit_counts),
            "dev": evaluate_logits(final_logits, dev_counts),
            "test": evaluate_logits(final_logits, test_counts),
        }

    checkpoint = out / f"{arm}_dimension_{dimension}.pt"
    torch.save(model.state_dict(), checkpoint)
    reloaded = ConditionalResidualCodec(
        dimension, levels, feature_mean, feature_std, global_logit, arm).to(device)
    reloaded.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        reload_logits, reload_root, _ = reloaded(features, probability)
        reload_max_abs = max(float((reload_logits - final_logits).abs().max().cpu()),
                             float((reload_root - root).abs().max().cpu()))
    result = {
        "arm": arm,
        "dimension": dimension,
        "levels": levels,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "epochs": epochs,
        "steps": total_steps,
        "finite": finite,
        "maximum_gradient_norm": maximum_gradient_norm,
        "trajectory": trajectory,
        "final": final,
        "depth_curve": depth_curve,
        "controls": controls,
        "root": effective_rank(root),
        "fold_levels": fold_statistics,
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": file_sha256(checkpoint),
            "state_sha256": state_hash(model),
            "reload_max_abs": reload_max_abs,
        },
        "elapsed_seconds": time.time() - started,
    }
    write_json(out / f"{arm}_dimension_{dimension}.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--dimensions", default="4,8,16")
    parser.add_argument("--fit-ratio", type=float, default=0.8)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--multiscale-weight", type=float, default=0.25)
    parser.add_argument("--orthogonal-weight", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261001)
    parser.add_argument("--split-seed", type=int, default=20260924)
    parser.add_argument("--eval-epochs", default="1,5,10,25,50,100,150,200")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    arms = [value.strip() for value in args.arms.split(",") if value.strip()]
    if any(arm not in ARMS for arm in arms):
        raise ValueError(f"arms must be drawn from {ARMS}")
    dimensions = parse_ints(args.dimensions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts_path = Path(args.counts)
    payload = torch.load(counts_path, map_location="cpu", weights_only=False)
    original_train = payload["train"].to(torch.float64)
    sealed_test = payload["test"].to(torch.float64)
    levels = int(math.log2(original_train.shape[1]))
    generator = torch.Generator(device="cpu").manual_seed(args.split_seed)
    fit = torch.binomial(original_train, torch.full_like(original_train, args.fit_ratio),
                         generator=generator)
    dev = original_train - fit
    global_probability = ((fit.sum(dim=0) + args.alpha) /
                          (fit.sum() + args.alpha * fit.shape[1]))
    probability = ((fit + args.alpha) /
                   (fit.sum(dim=1, keepdim=True) + args.alpha * fit.shape[1]))
    device = torch.device(args.device)
    probability = probability.to(device=device, dtype=torch.float32)
    global_probability = global_probability.to(device=device, dtype=torch.float32)
    features = make_features(probability, global_probability)
    fit = fit.to(device=device, dtype=torch.float32)
    dev = dev.to(device=device, dtype=torch.float32)
    sealed_test = sealed_test.to(device=device, dtype=torch.float32)
    baseline_logits = global_probability.log().reshape(1, -1).expand(len(probability), -1)
    global_baseline = evaluate_logits(baseline_logits, sealed_test)

    material = {
        "claim": "S1-CONDITIONAL-RESIDUAL-FOLD-A20-C01",
        "counts": str(counts_path),
        "counts_sha256": file_sha256(counts_path),
        "source_sha256": file_sha256(Path(__file__).resolve()),
        "shape": list(original_train.shape),
        "levels": levels,
        "fit_pairs": float(fit.sum().cpu()),
        "dev_pairs": float(dev.sum().cpu()),
        "sealed_test_pairs": float(sealed_test.sum().cpu()),
        "global_prior_test": global_baseline,
        "config": vars(args),
    }
    write_json(out / "material.json", material)

    results = []
    for arm in arms:
        for dimension in dimensions:
            result = train_arm(
                arm, dimension, features, probability, global_probability,
                fit, dev, sealed_test, levels, args.epochs, args.batch_size,
                args.learning_rate, args.weight_decay, args.multiscale_weight,
                args.orthogonal_weight, args.seed, parse_ints(args.eval_epochs), out)
            results.append(result)

    rows = []
    global_nll = float(global_baseline["nll"])
    for result in results:
        full_nll = float(result["final"]["test"]["nll"])
        shuffled_nll = float(result["controls"]["shuffled_root_test"]["nll"])
        rows.append({
            "arm": result["arm"],
            "dimension": result["dimension"],
            "parameters": result["parameters"],
            "test_nll": full_nll,
            "test_ppl": result["final"]["test"]["ppl"],
            "gain_over_global_prior": global_nll - full_nll,
            "root_shuffle_damage": shuffled_nll - full_nll,
            "read_depth_gain": (float(result["depth_curve"][0]["test"]["nll"])
                                - full_nll),
            "root_effective_rank": result["root"]["entropy_effective_rank"],
            "root_mean_offdiag_cosine": result["root"]["mean_offdiag_cosine"],
            "finite": result["finite"],
            "full_budget": result["steps"] == args.epochs * math.ceil(len(probability) /
                                                                        args.batch_size),
            "reload_exact": result["checkpoint"]["reload_max_abs"] == 0.0,
        })
    primary = [row for row in rows if row["arm"] == "evidence_multiscale"]
    gates = {
        "all_arms_completed": len(rows) == len(arms) * len(dimensions),
        "all_finite": all(row["finite"] for row in rows),
        "all_full_budget": all(row["full_budget"] for row in rows),
        "all_reload_exact": all(row["reload_exact"] for row in rows),
        "primary_beats_global_prior": any(row["gain_over_global_prior"] > 0.0
                                           for row in primary),
        "primary_uses_root_identity": any(row["root_shuffle_damage"] > 0.0
                                           for row in primary),
        "primary_has_nonflat_depth_curve": any(row["read_depth_gain"] > 0.0
                                                 for row in primary),
    }
    summary = {
        "claim": material["claim"],
        "global_prior_test": global_baseline,
        "rows": rows,
        "gates": gates,
        "supported": all(gates.values()),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
