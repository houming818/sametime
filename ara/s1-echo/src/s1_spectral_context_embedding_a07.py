#!/usr/bin/env python3
"""Graph Fourier embedding probe over the locked A05 context field."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_nio_progressive_bpe_treeheap_fall_b02 import write_json
from s1_recursive_nonlinear_read_a04_r1 import sha256_file, state_hash, tensor_hash


EPS = 1e-9
EVAL_STEPS = (0, 10, 25, 50, 100, 200, 400, 600, 800, 1000)


class DirectRead(nn.Module):
    def __init__(self, width: int, outputs: int):
        super().__init__()
        self.output = nn.Linear(width, outputs)

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        return self.output(code)


def metrics(model, code, target, rows):
    with torch.no_grad():
        prediction = model(code[rows]).softmax(-1).clamp_min(EPS)
        truth = target[rows].clamp_min(EPS)
        nll = -(truth * prediction.log()).sum(-1)
        entropy = -(truth * truth.log()).sum(-1)
        middle = 0.5 * (prediction + truth)
        js = 0.5 * (truth * (truth.log() - middle.log())).sum(-1)
        js += 0.5 * (prediction * (prediction.log() - middle.log())).sum(-1)
    return {"nll": float(nll.mean().cpu()),
            "kl_above_entropy": float((nll - entropy).mean().cpu()),
            "js": float(js.mean().cpu())}


def standardize(code, train_rows):
    mean = code[train_rows].mean(0, keepdim=True)
    scale = code[train_rows].std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (code - mean) / scale, mean, scale


def train_arm(code, target_ab, target_c, train_rows, test_rows, marginal, args, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = DirectRead(code.shape[1], target_ab.shape[1]).to(args.device)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(marginal.clamp_min(EPS).log())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    trace, finite = [], True
    eval_steps = set(x for x in EVAL_STEPS if x <= args.steps) | {args.steps}
    for step in range(args.steps + 1):
        logits = model(code[train_rows])
        loss = -(target_ab[train_rows] * F.log_softmax(logits, -1)).sum(-1).mean()
        if step in eval_steps:
            trace.append({"step": step, "train_ab": metrics(model, code, target_ab, train_rows),
                          "unseen_c": metrics(model, code, target_c, test_rows)})
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        finite = finite and all(p.grad is None or torch.isfinite(p.grad).all()
                                for p in model.parameters())
        if not finite:
            break
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return model, trace, finite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence-dir", required=True)
    ap.add_argument("--context-pt", required=True)
    ap.add_argument("--dimensions", default="16,32,64")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=20001)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dimensions = [int(x) for x in args.dimensions.split(",")]
    started = time.time()
    evidence = Path(args.evidence_dir)
    evidence.mkdir(parents=True, exist_ok=True)

    payload = torch.load(args.context_pt, map_location="cpu", weights_only=True)
    target_ab_cpu = payload["target_ab"].float()
    target_c_cpu = payload["target_c"].float()
    train_rows_cpu = payload["train_rows"].long()
    test_rows_cpu = payload["test_rows"].long()
    n = target_ab_cpu.shape[0]
    if target_ab_cpu.shape != (n, n):
        raise ValueError("A07 requires a square token-context field")

    p = target_ab_cpu.double()
    w = 0.5 * (p + p.T)
    w.fill_diagonal_(0.0)
    degree = w.sum(1).clamp_min(torch.finfo(w.dtype).tiny)
    inv_sqrt = degree.rsqrt()
    normalized = inv_sqrt[:, None] * w * inv_sqrt[None, :]
    eigenvalues, eigenvectors = torch.linalg.eigh(normalized)
    order = eigenvalues.argsort(descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    centered = p - p[train_rows_cpu].mean(0, keepdim=True)
    _u, singular, vh = torch.linalg.svd(centered[train_rows_cpu], full_matrices=False)
    generator = torch.Generator().manual_seed(args.seed + 700)
    random_matrix = torch.randn((n, max(dimensions)), generator=generator, dtype=torch.float64)
    random_basis = torch.linalg.qr(random_matrix, mode="reduced").Q

    target_ab = target_ab_cpu.to(args.device)
    target_c = target_c_cpu.to(args.device)
    train_rows = train_rows_cpu.to(args.device)
    test_rows = test_rows_cpu.to(args.device)
    marginal = target_ab[train_rows].mean(0)
    arms = {}
    transforms = {"eigenvalues": eigenvalues, "eigenvectors": eigenvectors,
                  "pca_vh": vh, "pca_singular": singular,
                  "random_basis": random_basis}
    torch.save(transforms, evidence / "stage1_transforms.pt")

    for dim in dimensions:
        raw_codes = {
            "gft_low": p @ eigenvectors[:, :dim],
            "pca": centered @ vh[:dim].T,
            "random": centered @ random_basis[:, :dim],
        }
        for arm_index, (name, raw) in enumerate(raw_codes.items()):
            code_cpu, mean, scale = standardize(raw.float(), train_rows_cpu)
            code = code_cpu.to(args.device)
            model, trace, finite = train_arm(
                code, target_ab, target_c, train_rows, test_rows, marginal, args,
                args.seed + dim * 10 + arm_index)
            path = evidence / f"stage2_read_{name}_d{dim}.pt"
            torch.save(model.state_dict(), path)
            reloaded = DirectRead(dim, n).to(args.device)
            reloaded.load_state_dict(torch.load(path, map_location=args.device, weights_only=True))
            with torch.no_grad():
                reload_error = float((model(code) - reloaded(code)).abs().max().cpu())
            key = f"{name}_d{dim}"
            arms[key] = {
                "name": name, "dimension": dim, "float32_bytes": dim * 4,
                "code_sha256": tensor_hash(code_cpu), "mean_sha256": tensor_hash(mean),
                "scale_sha256": tensor_hash(scale), "finite": bool(finite),
                "parameter_count": sum(x.numel() for x in model.parameters()),
                "checkpoint_sha256": sha256_file(path), "reload_max_abs": reload_error,
                "trace": trace,
            }
            print(json.dumps({"arm": key, "final": trace[-1]}), flush=True)
            del model, reloaded, code

    comparisons = {}
    c01, c02 = False, False
    for dim in dimensions:
        g = arms[f"gft_low_d{dim}"]["trace"][-1]["unseen_c"]["nll"]
        r = arms[f"random_d{dim}"]["trace"][-1]["unseen_c"]["nll"]
        q = arms[f"pca_d{dim}"]["trace"][-1]["unseen_c"]["nll"]
        comparisons[str(dim)] = {"gft_low": g, "pca": q, "random": r,
                                 "gft_gain_vs_random": r - g,
                                 "gft_gain_vs_pca": q - g}
        c01 = c01 or r - g >= 0.02
        c02 = c02 or q - g >= 0.01
    material = {
        "context_pt": args.context_pt, "context_sha256": sha256_file(args.context_pt),
        "target_ab_sha256": tensor_hash(target_ab_cpu),
        "target_c_sha256": tensor_hash(target_c_cpu),
        "train_rows_sha256": tensor_hash(train_rows_cpu),
        "test_rows_sha256": tensor_hash(test_rows_cpu),
        "source": {"path": str(Path(__file__).resolve()),
                   "sha256": sha256_file(Path(__file__).resolve())},
    }
    summary = {
        "experiment": "P-S1-SPECTRAL-CONTEXT-EMBED-A07", "config": vars(args),
        "material": material, "nodes": n,
        "spectrum": {"top_eigenvalues": [float(x) for x in eigenvalues[:128].tolist()],
                     "bottom_eigenvalues": [float(x) for x in eigenvalues[-16:].tolist()]},
        "transforms_sha256": sha256_file(evidence / "stage1_transforms.pt"),
        "arms": arms, "comparisons": comparisons,
        "mechanical": {"all_finite": all(x["finite"] for x in arms.values()),
                       "all_reload_exact": all(x["reload_max_abs"] < 1e-8 for x in arms.values()),
                       "common_step0": len({round(x["trace"][0]["unseen_c"]["nll"], 8)
                                            for x in arms.values()}) == 1},
        "claims": {"S1-SPECTRAL-EMBED-A07-C01": c01,
                   "S1-SPECTRAL-EMBED-A07-C02": c02},
        "elapsed_seconds": time.time() - started,
    }
    summary["operational"] = all(summary["mechanical"].values())
    write_json(evidence / "summary.json", summary)
    print(json.dumps({"operational": summary["operational"],
                      "comparisons": comparisons, "claims": summary["claims"],
                      "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
