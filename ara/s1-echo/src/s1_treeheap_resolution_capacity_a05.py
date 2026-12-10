#!/usr/bin/env python3
"""Material-audited TreeHeap leaf-resolution capacity ladder."""

from __future__ import annotations

import argparse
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
from s1_recursive_nonlinear_read_a04_r1 import sha256_file, state_hash, tensor_hash
from s1_self_supervised_treeheap_views_a01 import distributions, route_stats, scan_views
from s1_same_language_hash_echo_a01 import fit_background


EVAL_STEPS = (0, 10, 25, 50, 100, 200, 400, 600, 800, 1000)
EPS = 1e-9


class DirectRead(nn.Module):
    def __init__(self, width: int, outputs: int):
        super().__init__()
        self.output = nn.Linear(width, outputs)

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        return self.output(code)


def soft_nll(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def read_metrics(model, code, target, rows):
    with torch.no_grad():
        logits = model(code[rows])
        prediction = logits.softmax(-1).clamp_min(EPS)
        truth = target[rows].clamp_min(EPS)
        nll = -(truth * prediction.log()).sum(-1)
        entropy = -(truth * truth.log()).sum(-1)
        middle = 0.5 * (prediction + truth)
        js = 0.5 * (truth * (truth.log() - middle.log())).sum(-1)
        js += 0.5 * (prediction * (prediction.log() - middle.log())).sum(-1)
    return {
        "nll": float(nll.mean().cpu()),
        "target_entropy": float(entropy.mean().cpu()),
        "kl_above_entropy": float((nll - entropy).mean().cpu()),
        "js": float(js.mean().cpu()),
    }


def effective_rank(code: torch.Tensor):
    source_dtype = code.dtype
    centered = code.double() - code.double().mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centered)
    energy = singular.square()
    fraction = energy / energy.sum().clamp_min(torch.finfo(energy.dtype).tiny)
    positive = fraction[fraction > 0]
    erank = torch.exp(-(positive * positive.log()).sum())
    # Rank belongs to the stored float32 state. Promoting to float64 stabilizes
    # SVD, but must not promote float32 conservation residue into a new degree.
    tolerance = max(centered.shape) * torch.finfo(source_dtype).eps * singular[0]
    return {
        "numerical_affine_rank": int((singular > tolerance).sum().item()),
        "effective_rank": float(erank.cpu()),
        "top_singular_values": [float(value) for value in singular[:16].cpu().tolist()],
    }


def level_expansion_matrix(leaves: int, device):
    blocks = []
    width = 1
    while width <= leaves:
        block = leaves // width
        matrix = torch.zeros((width, leaves), dtype=torch.float64, device=device)
        for row in range(width):
            matrix[row, row * block:(row + 1) * block] = 1.0
        blocks.append(matrix)
        width *= 2
    return torch.cat(blocks, dim=0)


def levels_from_leaves(route: torch.Tensor):
    leaves = route.shape[1]
    result = []
    width = 1
    while width <= leaves:
        result.append(route.reshape(len(route), width, leaves // width).sum(2))
        width *= 2
    return result


def train_read(code, target_ab, target_c, train_rows, test_rows, args, marginal, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = DirectRead(code.shape[1], target_ab.shape[1]).to(args.device)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(marginal.clamp_min(EPS).log())
    initial_hash = state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.read_lr, weight_decay=1e-5)
    trace, finite = [], True
    eval_steps = set(step for step in EVAL_STEPS if step <= args.read_steps) | {args.read_steps}
    for step in range(args.read_steps + 1):
        loss = soft_nll(model(code[train_rows]), target_ab[train_rows])
        if step in eval_steps:
            trace.append({
                "step": step,
                "train_objective_nll": float(loss.detach().cpu()),
                "train_ab": read_metrics(model, code, target_ab, train_rows),
                "unseen_c": read_metrics(model, code, target_c, test_rows),
            })
        if step == args.read_steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = finite and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        if not finite:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model, trace, finite, initial_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--target-ids-json", required=True)
    ap.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    ap.add_argument("--max-rows-per-source", type=int, default=500_000)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--resolutions", default="16,32,64,128")
    ap.add_argument("--background-steps", type=int, default=240)
    ap.add_argument("--background-lr", type=float, default=0.02)
    ap.add_argument("--balance-weight", type=float, default=0.10)
    ap.add_argument("--stability-weight", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--read-steps", type=int, default=1000)
    ap.add_argument("--read-lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20001)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-source-hash", action="store_true")
    args = ap.parse_args()
    args.leaf_ladder = [int(value) for value in args.resolutions.split(",")]
    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)

    with open(args.target_ids_json, "r", encoding="utf-8") as handle:
        target_ids = [int(value) for value in json.load(handle)["target_ids"]]
    material = {
        "sources": {name: {"path": path, "size_bytes": Path(path).stat().st_size,
                            "sha256": None if args.skip_source_hash else sha256_file(path)}
                    for name, path in SOURCES.items()},
        "spm": {"path": args.spm_model, "size_bytes": Path(args.spm_model).stat().st_size,
                "sha256": sha256_file(args.spm_model)},
        "target_ids": {"path": args.target_ids_json, "count": len(target_ids),
                       "content_sha256": hashlib.sha256(json.dumps(
                           target_ids, separators=(",", ":")).encode()).hexdigest(),
                       "file_sha256": sha256_file(args.target_ids_json)},
        "source": {"path": str(Path(__file__).resolve()),
                   "sha256": sha256_file(Path(__file__).resolve())},
        "config": dict(vars(args)),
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
    buckets = torch.tensor([
        ((target_ids[int(row)] * 2654435761 + args.seed) & 0xFFFFFFFF) % 10
        for row in active_rows.cpu().tolist()], device=args.device)
    train_rows = active_rows[buckets < 8]
    test_rows = active_rows[buckets >= 8]
    marginal = target_ab[train_rows].mean(0)
    context = {"target_ab": target_ab.cpu(), "target_c": target_c.cpu(),
               "masses": [value.cpu() for value in masses], "active_rows": active_rows.cpu(),
               "train_rows": train_rows.cpu(), "test_rows": test_rows.cpu()}
    torch.save(context, evidence / "stage1_context.pt")
    write_json(evidence / "stage1_context_receipt.json", {
        "file_sha256": sha256_file(evidence / "stage1_context.pt"),
        "target_ab_sha256": tensor_hash(target_ab), "target_c_sha256": tensor_hash(target_c),
        "train_rows_sha256": tensor_hash(train_rows), "test_rows_sha256": tensor_hash(test_rows),
        "active_units": len(active_rows), "train_units": len(train_rows), "test_units": len(test_rows),
        "view_receipt": view_receipt,
    })

    arms = {}
    for leaves in args.leaf_ladder:
        arm_started = time.time()
        args.leaves = leaves
        background_rows = torch.where((masses[0] > 0) & (masses[1] > 0))[0].cpu()
        background, bg_trace, bg_finite, conservation = fit_background(
            observations, probabilities, masses, background_rows, args)
        background_hash_before_read = state_hash(background)
        bg_path = evidence / f"stage2_background_l{leaves}.pt"
        torch.save(background.state_dict(), bg_path)
        reloaded = SharedTreeHeap(len(target_ids), leaves, args.temperature).to(args.device)
        reloaded.load_state_dict(torch.load(bg_path, map_location=args.device, weights_only=True))
        with torch.no_grad():
            routes = [background.route(value) for value in observations]
            reload_routes = [reloaded.route(value)[0] for value in observations]
            code = 0.5 * (routes[0][0] + routes[1][0])
            reload_code = 0.5 * (reload_routes[0] + reload_routes[1])
            averaged_actual_levels = [0.5 * (a + b) for a, b in zip(routes[0][1], routes[1][1])]
            derived_levels = levels_from_leaves(code)
            level_error = max(float((a - b).abs().max().cpu())
                              for a, b in zip(averaged_actual_levels, derived_levels))
        for parameter in background.parameters():
            parameter.requires_grad_(False)
        read, trace, read_finite, read_initial_hash = train_read(
            code, target_ab, target_c, train_rows, test_rows, args, marginal,
            args.seed + 1000 + leaves)
        read_path = evidence / f"stage3_read_l{leaves}.pt"
        torch.save(read.state_dict(), read_path)
        read_reload = DirectRead(leaves, len(target_ids)).to(args.device)
        read_reload.load_state_dict(torch.load(read_path, map_location=args.device, weights_only=True))
        with torch.no_grad():
            read_reload_error = float((read(code) - read_reload(code)).abs().max().cpu())
        expansion = level_expansion_matrix(leaves, args.device)
        expansion_rank = int(torch.linalg.matrix_rank(expansion).item())
        arms[str(leaves)] = {
            "storage": {"leaf_floats": leaves, "leaf_float32_bytes": leaves * 4,
                        "materialized_level_floats": 2 * leaves - 1,
                        "materialized_level_float32_bytes": (2 * leaves - 1) * 4,
                        "simplex_affine_dof": leaves - 1},
            "level_audit": {"expansion_matrix_rank": expansion_rank,
                            "reconstruction_max_abs": level_error},
            "route_rank": effective_rank(code[active_rows]),
            "route_stats": route_stats(code[active_rows]),
            "background": {"trace": bg_trace, "finite": bool(bg_finite),
                           "conservation_error": conservation,
                           "checkpoint_sha256": sha256_file(bg_path),
                           "reload_max_abs": float((code - reload_code).abs().max().cpu())},
            "read": {"parameter_count": sum(p.numel() for p in read.parameters()),
                     "initial_state_sha256": read_initial_hash, "trace": trace,
                     "finite": bool(read_finite), "checkpoint_sha256": sha256_file(read_path),
                     "reload_max_abs": read_reload_error},
            "background_frozen": background_hash_before_read == state_hash(background),
            "elapsed_seconds": time.time() - arm_started,
        }
        print(json.dumps({"leaves": leaves, "final": trace[-1],
                          "rank": arms[str(leaves)]["route_rank"],
                          "elapsed_seconds": arms[str(leaves)]["elapsed_seconds"]}), flush=True)
        del background, reloaded, read, read_reload, routes, reload_routes, code, reload_code
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    final = {key: value["read"]["trace"][-1]["unseen_c"]["nll"] for key, value in arms.items()}
    baseline = final[str(args.leaf_ladder[0])]
    improvements = {key: baseline - value for key, value in final.items()}
    increments = []
    for left, right in zip(args.leaf_ladder, args.leaf_ladder[1:]):
        increments.append({"from": left, "to": right,
                           "unseen_c_nll_gain": final[str(left)] - final[str(right)]})
    higher = args.leaf_ladder[1:]
    c01 = max(improvements[str(leaves)] for leaves in higher) >= 0.02
    c02 = any(increments[i]["unseen_c_nll_gain"] > 0 and
              increments[i + 1]["unseen_c_nll_gain"] > 0
              for i in range(len(increments) - 1))
    c03 = all(value["level_audit"]["expansion_matrix_rank"] == int(key) and
              value["route_rank"]["numerical_affine_rank"] <= int(key) - 1 and
              value["level_audit"]["reconstruction_max_abs"] < 1e-6
              for key, value in arms.items())
    mechanical = {
        "exact_registered_rows": all(
            view_receipt.get("source_rows", {}).get(name) == args.max_rows_per_source
            for name in SOURCES
        ),
        "same_split_all_arms": True,
        "all_finite": all(value["background"]["finite"] and value["read"]["finite"]
                          for value in arms.values()),
        "all_conservation_lt_1e_6": all(value["background"]["conservation_error"] < 1e-6
                                         for value in arms.values()),
        "all_reload_lt_1e_8": all(value["background"]["reload_max_abs"] < 1e-8 and
                                    value["read"]["reload_max_abs"] < 1e-8
                                    for value in arms.values()),
        "all_backgrounds_frozen": all(value["background_frozen"] for value in arms.values()),
    }
    summary = {
        "experiment": "P-S1-RESOLUTION-CAPACITY-A05", "config": vars(args),
        "material": material, "expansion_audit": expansion_audit,
        "view_receipt": view_receipt, "arms": arms, "final_unseen_c_nll": final,
        "improvement_over_16": improvements, "adjacent_increments": increments,
        "mechanical_gates": mechanical,
        "claims": {"S1-RES-CAP-A05-C01": c01, "S1-RES-CAP-A05-C02": c02,
                   "S1-LEVEL-REDUNDANCY-A05-C03": c03},
        "operational": all(mechanical.values()), "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    print(json.dumps({"operational": summary["operational"], "final": final,
                      "increments": increments, "claims": summary["claims"],
                      "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
