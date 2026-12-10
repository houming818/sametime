#!/usr/bin/env python3
"""Material-audited nonlinear READ comparison for A04-R1."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_nio_progressive_bpe_treeheap_fall_b02 import SOURCES, build_expansions, write_json
from s1_progressive_bpe_treeheap_fall_b01 import SharedTreeHeap
from s1_self_supervised_treeheap_views_a01 import distributions, scan_views
from s1_same_language_hash_echo_a01 import fit_background
from s1_recursive_nonlinear_read_a04 import RecursiveMultiplyRead, metrics, parameter_count, soft_nll


EVAL_STEPS = (0, 10, 25, 50, 100, 200, 400, 600, 800, 1000)


class FactorizedLinearRead(nn.Module):
    def __init__(self, leaves: int, hidden: int, outputs: int):
        super().__init__()
        self.first = nn.Linear(leaves, hidden)
        self.output = nn.Linear(hidden, outputs)

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        return self.output(self.first(route))


class MatchedMLPRead(nn.Module):
    def __init__(self, leaves: int, hidden: int, outputs: int):
        super().__init__()
        self.first = nn.Linear(leaves, hidden)
        self.output = nn.Linear(hidden, outputs)

    def forward(self, route: torch.Tensor) -> torch.Tensor:
        return self.output(F.gelu(self.first(route)))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value: torch.Tensor) -> str:
    tensor = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(str(tensor.dtype).encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor_hash(value).encode())
    return digest.hexdigest()


def initialize_common_output(model: nn.Module, marginal: torch.Tensor) -> None:
    output = model.output
    nn.init.zeros_(output.weight)
    with torch.no_grad():
        output.bias.copy_(marginal.clamp_min(1e-9).log())


def arm_metrics(model, code, target_ab, target_c, train_rows, test_rows):
    return {
        "train_ab": metrics(model, code[train_rows], target_ab[train_rows]),
        "train_c": metrics(model, code[train_rows], target_c[train_rows]),
        "unseen_ab": metrics(model, code[test_rows], target_ab[test_rows]),
        "unseen_c": metrics(model, code[test_rows], target_c[test_rows]),
    }


def train_arm(model, code, target_ab, target_c, train_rows, test_rows, steps, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    trajectory, finite = [], True
    eval_steps = set(step for step in EVAL_STEPS if step <= steps) | {steps}
    for step in range(steps + 1):
        loss = soft_nll(model(code[train_rows]), target_ab[train_rows])
        if step in eval_steps:
            trajectory.append({
                "step": step,
                "train_objective_nll": float(loss.detach().cpu()),
                "metrics": arm_metrics(model, code, target_ab, target_c, train_rows, test_rows),
            })
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = finite and all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        )
        if not finite:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return trajectory, finite


def zero_product_metrics(model, code, target_c, test_rows):
    saved = [layer.weight.detach().clone() for layer in model.product_maps]
    with torch.no_grad():
        for layer in model.product_maps:
            layer.weight.zero_()
    result = metrics(model, code[test_rows], target_c[test_rows])
    with torch.no_grad():
        for layer, value in zip(model.product_maps, saved):
            layer.weight.copy_(value)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--target-ids-json", required=True)
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-rows-per-source", type=int, default=500_000)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=16)
    ap.add_argument("--background-steps", type=int, default=240)
    ap.add_argument("--background-lr", type=float, default=0.02)
    ap.add_argument("--balance-weight", type=float, default=0.10)
    ap.add_argument("--stability-weight", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--read-steps", type=int, default=1000)
    ap.add_argument("--read-lr", type=float, default=0.01)
    ap.add_argument("--recursive-width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20001)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-source-hash", action="store_true")
    args = ap.parse_args()
    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)

    source_path = Path(__file__).resolve()
    with open(args.target_ids_json, "r", encoding="utf-8") as handle:
        target_payload = json.load(handle)
    target_ids = [int(value) for value in target_payload["target_ids"]]
    target_ids_hash = hashlib.sha256(json.dumps(
        target_ids, separators=(",", ":")).encode()).hexdigest()
    material = {
        "sources": {name: {
            "path": path,
            "size_bytes": Path(path).stat().st_size,
            "sha256": None if args.skip_source_hash else sha256_file(path),
        } for name, path in SOURCES.items()},
        "spm": {"path": args.spm_model, "size_bytes": Path(args.spm_model).stat().st_size,
                "sha256": sha256_file(args.spm_model)},
        "target_ids": {"path": args.target_ids_json, "count": len(target_ids),
                       "content_sha256": target_ids_hash,
                       "file_sha256": sha256_file(args.target_ids_json)},
        "experiment_source": {"path": str(source_path), "sha256": sha256_file(source_path)},
        "config": vars(args),
    }
    write_json(evidence / "stage0_material.json", material)

    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, expansion_audit = build_expansions(sp)
    scan_args = SimpleNamespace(max_rows_per_source=args.max_rows_per_source, window=args.window)
    counts, view_receipt = scan_views(scan_args, sp, stages, expansions, target_ids)
    observations, probabilities, masses = [], [], []
    for count in counts:
        observation, probability, mass = distributions(count, args.alpha, args.device)
        observations.append(observation)
        probabilities.append(probability)
        masses.append(mass)
    active = (masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0)
    active_rows = torch.where(active)[0]
    target_ab = 0.5 * (probabilities[0] + probabilities[1])
    target_ab = target_ab / target_ab.sum(-1, keepdim=True)
    target_c = probabilities[2] / probabilities[2].sum(-1, keepdim=True)
    context_payload = {
        "target_ab": target_ab.detach().cpu(), "target_c": target_c.detach().cpu(),
        "masses": [value.detach().cpu() for value in masses],
        "active_rows": active_rows.detach().cpu(),
    }
    torch.save(context_payload, evidence / "stage1_context.pt")
    context_receipt = {
        "file_sha256": sha256_file(evidence / "stage1_context.pt"),
        "target_ab_tensor_sha256": tensor_hash(target_ab),
        "target_c_tensor_sha256": tensor_hash(target_c),
        "active_rows_sha256": tensor_hash(active_rows),
        "active_units": len(active_rows),
        "view_receipt": view_receipt,
    }
    write_json(evidence / "stage1_context_receipt.json", context_receipt)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    initial_background = SharedTreeHeap(len(target_ids), args.leaves, args.temperature).to(args.device)
    initial_background_hash = state_hash(initial_background)
    del initial_background
    background_rows = torch.where((masses[0] > 0) & (masses[1] > 0))[0].cpu()
    background, background_trace, background_finite, conservation = fit_background(
        observations, probabilities, masses, background_rows, args)
    final_background_hash = state_hash(background)
    torch.save(background.state_dict(), evidence / "stage2_background.pt")
    with torch.no_grad():
        routes = [background.route(value)[0].detach() for value in observations]
        code = 0.5 * (routes[0] + routes[1])
    reloaded_background = SharedTreeHeap(len(target_ids), args.leaves, args.temperature).to(args.device)
    reloaded_background.load_state_dict(torch.load(
        evidence / "stage2_background.pt", map_location=args.device, weights_only=True))
    with torch.no_grad():
        reload_code = 0.5 * (
            reloaded_background.route(observations[0])[0] +
            reloaded_background.route(observations[1])[0])
    background_reload_max_abs = float((code - reload_code).abs().max().cpu())
    del reloaded_background, reload_code

    buckets = torch.tensor([
        ((target_ids[int(row)] * 2654435761 + args.seed) & 0xFFFFFFFF) % 10
        for row in active_rows.detach().cpu().tolist()], device=args.device)
    train_rows = active_rows[buckets < 8]
    test_rows = active_rows[buckets >= 8]
    torch.save({"code": code.detach().cpu(), "train_rows": train_rows.detach().cpu(),
                "test_rows": test_rows.detach().cpu()}, evidence / "stage3_frozen_route.pt")
    route_receipt = {
        "file_sha256": sha256_file(evidence / "stage3_frozen_route.pt"),
        "route_tensor_sha256": tensor_hash(code),
        "train_rows_sha256": tensor_hash(train_rows),
        "test_rows_sha256": tensor_hash(test_rows),
        "background_initial_state_sha256": initial_background_hash,
        "background_final_state_sha256": final_background_hash,
        "background_checkpoint_sha256": sha256_file(evidence / "stage2_background.pt"),
        "background_reload_max_abs": background_reload_max_abs,
        "background_trace": background_trace,
        "conservation_error": conservation,
    }
    write_json(evidence / "stage3_frozen_route_receipt.json", route_receipt)
    for parameter in background.parameters():
        parameter.requires_grad_(False)
    frozen_hash_before = state_hash(background)

    outputs = len(target_ids)
    torch.manual_seed(args.seed + 401)
    torch.cuda.manual_seed_all(args.seed + 401)
    recursive = RecursiveMultiplyRead(args.leaves, args.recursive_width, outputs).to(args.device)
    recursive_parameters = parameter_count(recursive)
    hidden = max(1, round((recursive_parameters - outputs) / (args.leaves + outputs + 1)))
    torch.manual_seed(args.seed + 402)
    linear = FactorizedLinearRead(args.leaves, hidden, outputs).to(args.device)
    torch.manual_seed(args.seed + 403)
    mlp = MatchedMLPRead(args.leaves, hidden, outputs).to(args.device)
    models = {"factorized_linear16": linear, "matched_mlp16": mlp,
              "recursive_multiply16": recursive}
    marginal = target_ab[train_rows].mean(0)
    for model in models.values():
        initialize_common_output(model, marginal)
    initial_arm_hashes = {name: state_hash(model) for name, model in models.items()}
    with torch.no_grad():
        step0_logits = {name: model(code[test_rows]).detach() for name, model in models.items()}
    reference = step0_logits["factorized_linear16"]
    step0_max_abs = max(float((value - reference).abs().max().cpu())
                        for value in step0_logits.values())

    arms = {}
    for name, model in models.items():
        trajectory, finite = train_arm(
            model, code, target_ab, target_c, train_rows, test_rows,
            args.read_steps, args.read_lr)
        checkpoint = evidence / f"stage4_{name}.pt"
        torch.save(model.state_dict(), checkpoint)
        if name == "factorized_linear16":
            reloaded = FactorizedLinearRead(args.leaves, hidden, outputs).to(args.device)
        elif name == "matched_mlp16":
            reloaded = MatchedMLPRead(args.leaves, hidden, outputs).to(args.device)
        else:
            reloaded = RecursiveMultiplyRead(args.leaves, args.recursive_width, outputs).to(args.device)
        reloaded.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
        with torch.no_grad():
            reload_max_abs = float((model(code[test_rows]) - reloaded(code[test_rows])).abs().max().cpu())
        arms[name] = {
            "parameters": parameter_count(model), "finite": finite,
            "initial_state_sha256": initial_arm_hashes[name],
            "final_state_sha256": state_hash(model),
            "checkpoint_sha256": sha256_file(checkpoint),
            "reload_max_abs": reload_max_abs,
            "trajectory": trajectory,
            "final": trajectory[-1]["metrics"],
        }

    recursive_final = models["recursive_multiply16"]
    product_zero = zero_product_metrics(recursive_final, code, target_c, test_rows)
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 909)
    permutation = torch.randperm(args.leaves, generator=generator, device=args.device)
    permuted = metrics(recursive_final, code[test_rows][:, permutation], target_c[test_rows])
    recursive_c = arms["recursive_multiply16"]["final"]["unseen_c"]["nll"]
    mlp_c = arms["matched_mlp16"]["final"]["unseen_c"]["nll"]
    linear_c = arms["factorized_linear16"]["final"]["unseen_c"]["nll"]
    claims = {
        "nonlinear_final_gain_ge_0_02": min(mlp_c, recursive_c) <= linear_c - 0.02,
        "recursive_final_beats_mlp_by_0_01": recursive_c <= mlp_c - 0.01,
        "product_removal_damage_ge_0_01": product_zero["nll"] >= recursive_c + 0.01,
        "route_permutation_damage_ge_0_01": permuted["nll"] >= recursive_c + 0.01,
    }
    frozen_hash_after = state_hash(background)
    mechanical = {
        "exact_a03_target_count": len(target_ids) == 945,
        "exact_source_rows": all(value == args.max_rows_per_source
                                 for value in view_receipt["source_rows"].values()),
        "active_units_ge_300": len(active_rows) >= 300,
        "unseen_units_ge_50": len(test_rows) >= 50,
        "background_finite": bool(background_finite),
        "background_conservation_lt_1e_6": conservation < 1e-6,
        "background_reload_exact": background_reload_max_abs == 0.0,
        "background_frozen": frozen_hash_before == frozen_hash_after,
        "step0_equal_lt_1e_8": step0_max_abs <= 1e-8,
        "arm_parameter_spread_lt_0_01": (
            max(value["parameters"] for value in arms.values()) /
            min(value["parameters"] for value in arms.values()) - 1.0) < 0.01,
        "all_arms_finite": all(value["finite"] for value in arms.values()),
        "all_arm_reload_exact": all(value["reload_max_abs"] == 0.0 for value in arms.values()),
    }
    summary = {
        "experiment": "P-S1-RECURSIVE-NONLINEAR-READ-A04-R1",
        "config": vars(args), "material": material,
        "expansion_audit": expansion_audit,
        "context_receipt": context_receipt,
        "route_receipt": route_receipt,
        "active_units": len(active_rows), "read_train_units": len(train_rows),
        "read_unseen_units": len(test_rows), "matched_hidden": hidden,
        "step0_logits_max_abs": step0_max_abs,
        "arms": arms,
        "ablations": {"recursive_product_zero_unseen_c": product_zero,
                      "recursive_route_permuted_unseen_c": permuted,
                      "route_permutation": permutation.detach().cpu().tolist()},
        "deltas": {
            "mlp_minus_linear_final_unseen_c_nll": mlp_c - linear_c,
            "recursive_minus_linear_final_unseen_c_nll": recursive_c - linear_c,
            "recursive_minus_mlp_final_unseen_c_nll": recursive_c - mlp_c,
            "product_zero_minus_recursive_unseen_c_nll": product_zero["nll"] - recursive_c,
            "permuted_minus_recursive_unseen_c_nll": permuted["nll"] - recursive_c,
        },
        "mechanical_gates": mechanical, "claim_gates": claims,
        "operational": all(mechanical.values()), "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in (
        "operational", "active_units", "read_train_units", "read_unseen_units",
        "matched_hidden", "step0_logits_max_abs", "deltas", "mechanical_gates",
        "claim_gates", "elapsed_seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
