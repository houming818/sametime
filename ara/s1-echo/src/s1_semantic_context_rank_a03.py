#!/usr/bin/env python3
"""Estimate intrinsic rank of the fixed 500K semantic context field."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sentencepiece as spm
import torch

from s1_nio_progressive_bpe_treeheap_fall_b02 import (
    SOURCES, build_expansions, select_targets, write_json,
)
from s1_self_supervised_treeheap_views_a01 import distributions, scan_views


DIMS = (8, 15, 16, 31, 32, 63, 64, 127, 128, 256, 512)


def decomposition(x: torch.Tensor):
    centered = x - x.mean(0, keepdim=True)
    _u, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    energy = singular.square()
    total = energy.sum().clamp_min(torch.finfo(energy.dtype).tiny)
    fraction = energy / total
    positive = fraction[fraction > 0]
    effective_rank = torch.exp(-(positive * positive.log()).sum())
    participation = total.square() / energy.square().sum().clamp_min(torch.finfo(energy.dtype).tiny)
    stable = total / energy[0].clamp_min(torch.finfo(energy.dtype).tiny)
    tolerance = max(centered.shape) * torch.finfo(centered.dtype).eps * singular[0]
    rank = int((singular > tolerance).sum().item())
    cumulative = energy.cumsum(0) / total
    curve = {}
    for dim in DIMS:
        if dim <= len(singular):
            explained = float(cumulative[dim - 1].item())
            curve[str(dim)] = {"explained": explained, "residual": 1.0 - explained}
    return {
        "rows": x.shape[0],
        "columns": x.shape[1],
        "numerical_affine_rank": rank,
        "rank_tolerance": float(tolerance.item()),
        "effective_rank": float(effective_rank.item()),
        "participation_rank": float(participation.item()),
        "stable_rank": float(stable.item()),
        "dimension_curve": curve,
        "dimension_16_increment": float(fraction[15].item()),
        "top_singular_values": [float(v) for v in singular[:32].tolist()],
    }, centered, vh


def heldout_curve(centered_c: torch.Tensor, vh_ab: torch.Tensor):
    total = centered_c.square().sum().clamp_min(torch.finfo(centered_c.dtype).tiny)
    result = {}
    for dim in DIMS:
        if dim <= vh_ab.shape[0]:
            basis = vh_ab[:dim].T
            projected = (centered_c @ basis) @ basis.T
            residual = (centered_c - projected).square().sum() / total
            result[str(dim)] = {
                "explained": float((1.0 - residual).item()),
                "residual": float(residual.item()),
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--frequency-npz", required=True)
    parser.add_argument("--spm-model", default="/home/nio/datasets/wmt_massive/sp_bpe_massive.model")
    parser.add_argument("--max-rows-per-source", type=int, default=500_000)
    parser.add_argument("--target-budget", type=int, default=512)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    stages, expansions, expansion_audit = build_expansions(sp)
    frequency = np.load(args.frequency_npz)["frequency"]
    target_ids, parents, selection = select_targets(
        frequency, stages, expansions, args.target_budget)
    scan_args = SimpleNamespace(
        max_rows_per_source=args.max_rows_per_source,
        window=args.window,
    )
    counts, view_receipt = scan_views(scan_args, sp, stages, expansions, target_ids)
    observations, probabilities, masses = [], [], []
    for count in counts:
        observation, probability, mass = distributions(count, args.alpha, "cpu")
        observations.append(observation)
        probabilities.append(probability)
        masses.append(mass)

    active = (masses[0] > 0) & (masses[1] > 0) & (masses[2] > 0)
    rows = torch.where(active)[0]
    probability_ab = 0.5 * (probabilities[0][rows] + probabilities[1][rows])
    probability_c = probabilities[2][rows]
    probability_ab = probability_ab[:, rows]
    probability_c = probability_c[:, rows]
    probability_ab = probability_ab / probability_ab.sum(1, keepdim=True)
    probability_c = probability_c / probability_c.sum(1, keepdim=True)

    device = torch.device(args.device)
    fields = {
        "probability": (probability_ab, probability_c),
        "sqrt_probability": (probability_ab.sqrt(), probability_c.sqrt()),
    }
    spectra = {}
    for name, (ab_cpu, c_cpu) in fields.items():
        ab = ab_cpu.to(device=device, dtype=torch.float64)
        c = c_cpu.to(device=device, dtype=torch.float64)
        metrics_ab, centered_ab, vh_ab = decomposition(ab)
        metrics_c, _centered_c_own, _vh_c = decomposition(c)
        centered_c = c - ab.mean(0, keepdim=True)
        metrics_ab["heldout_c_on_ab_basis"] = heldout_curve(centered_c, vh_ab)
        spectra[name] = {"ab": metrics_ab, "c": metrics_c}
        del ab, c, centered_ab, centered_c, vh_ab
        if device.type == "cuda":
            torch.cuda.empty_cache()

    active_ids = [target_ids[int(i)] for i in rows.tolist()]
    target_payload = {
        "target_ids": active_ids,
        "pieces": [sp.id_to_piece(i) for i in active_ids],
        "sha256_source": "deterministic selection from registered 500K frequency cache",
    }
    write_json(evidence / "target_ids.json", target_payload)
    summary = {
        "experiment": "P-S1-SEM-CONTEXT-RANK-A03",
        "config": vars(args),
        "sources": SOURCES,
        "expansion_audit": expansion_audit,
        "selection": selection,
        "view_receipt": view_receipt,
        "active_units": len(active_ids),
        "binary_parent_links": sum(len(parents.get(i, [])) == 2 for i in target_ids),
        "spectra": spectra,
        "elapsed_seconds": time.time() - started,
    }
    write_json(evidence / "summary.json", summary)
    compact = {
        "active_units": summary["active_units"],
        "probability": spectra["probability"],
        "sqrt_probability": spectra["sqrt_probability"],
        "elapsed_seconds": summary["elapsed_seconds"],
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
