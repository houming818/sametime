#!/usr/bin/env python3
"""Blockwise Monte Carlo intervention and isolated FOLD/READ/background training."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import spacy
import torch
import torch.nn as nn
import torch.nn.functional as F

from s1_nio_progressive_bpe_treeheap_fall_b02 import DATASET_ROOT_SHA256
from s1_pair_relation_background_fall_p03 import file_sha256, write_json
from s1_predictive_role_treeheap_routes_p08 import (
    collect_sealed_documents,
    predictive_role_profiles,
)
from s1_single_token_conditional_recursion_p06 import (
    BackoffModel,
    build_counts,
    collect_events,
    select_vocabulary,
)
from s1_treeheap_route_trigram_generalization_p07 import (
    bigram_matrix,
    build_field,
    build_tree,
    routes_at_depth,
    tune_route,
)


CLAIM = "S1-BLOCK-PARAMETER-SEARCH-P09-C01"
ARMS = {
    "B-only": (True, False, False),
    "F-only": (False, True, False),
    "R-only": (False, False, True),
    "F+R": (False, True, True),
}


class PredictionModel(nn.Module):
    def __init__(self, routes, field, bigram, tau, train_background, train_fold, train_read):
        super().__init__()
        self.register_buffer("routes", routes.float())
        self.register_buffer("bigram", bigram.float())
        self.tau = float(tau)
        self.train_background = train_background
        self.train_fold = train_fold
        self.train_read = train_read
        if train_background:
            self.background_log = nn.Parameter((field.float() + 1e-6).log())
        else:
            self.register_buffer("background", field.float())
        width = routes.shape[1]
        vocab = routes.shape[0]
        if train_fold:
            self.fold_a = nn.Parameter(torch.zeros(width, width))
            self.fold_b = nn.Parameter(torch.zeros(width, width))
        if train_read:
            self.read_weight = nn.Parameter(torch.eye(vocab))
            self.read_bias = nn.Parameter(torch.zeros(vocab))

    def field(self):
        return self.background_log.exp() if self.train_background else self.background

    def folded_routes(self, token_ids, role):
        routes = self.routes[token_ids]
        if not self.train_fold:
            return routes
        parameter = self.fold_a if role == "a" else self.fold_b
        return torch.softmax(routes.clamp_min(1e-12).log() + routes @ parameter, dim=1)

    def forward(self, a, b):
        route_a = self.folded_routes(a, "a")
        route_b = self.folded_routes(b, "b")
        pair = torch.einsum("bi,bj->bij", route_a, route_b).flatten(1)
        field = self.field()
        mass = field.sum(1)
        denominator = (pair @ mass).clamp_min(1e-12)
        raw = (pair @ field) / denominator[:, None]
        weight = denominator / (denominator + self.tau)
        probability = weight[:, None] * raw + (1.0 - weight[:, None]) * self.bigram[b]
        log_probability = probability.clamp_min(1e-30).log()
        if self.train_read:
            log_probability = F.linear(log_probability, self.read_weight, self.read_bias)
        return F.log_softmax(log_probability, dim=1)

    def diagnostics(self):
        result = {}
        if self.train_fold:
            all_tokens = torch.arange(len(self.routes), device=self.routes.device)
            for role in ("a", "b"):
                route = self.folded_routes(all_tokens, role)
                entropy = -(route.clamp_min(1e-12) * route.clamp_min(1e-12).log()).sum(1)
                result[f"fold_{role}_entropy_mean"] = float(entropy.mean().detach().cpu())
                result[f"fold_{role}_max_probability_mean"] = float(route.max(1).values.mean().detach().cpu())
        return result


def event_arrays(events):
    value = np.asarray(events, dtype=np.int64)
    return value[:, 0], value[:, 1], value[:, 2]


@torch.no_grad()
def evaluate(model, events, unseen, device, batch_size):
    model.eval()
    a, b, c = event_arrays(events)
    losses, predictions = [], []
    for start in range(0, len(events), batch_size):
        stop = min(len(events), start + batch_size)
        ta = torch.from_numpy(a[start:stop]).to(device)
        tb = torch.from_numpy(b[start:stop]).to(device)
        tc = torch.from_numpy(c[start:stop]).to(device)
        log_probability = model(ta, tb)
        losses.append((-log_probability.gather(1, tc[:, None]).squeeze(1)).cpu())
        predictions.append(log_probability.argmax(1).cpu())
    loss = torch.cat(losses).numpy()
    prediction = torch.cat(predictions).numpy()

    def block(mask):
        return {
            "events": int(mask.sum()),
            "nll": float(loss[mask].mean()),
            "top1": float((prediction[mask] == c[mask]).mean()),
        }

    return {
        "overall": block(np.ones(len(events), dtype=bool)),
        "unseen_exact": block(unseen),
        "seen_exact": block(~unseen),
    }


def trainable_parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def perturb_parameters(model, radius, generator):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total = sum(parameter.numel() for parameter in parameters)
    noises = [torch.randn(parameter.shape, generator=generator, device="cpu").to(parameter.device)
              for parameter in parameters]
    norm = torch.sqrt(sum((noise.square().sum() for noise in noises))).clamp_min(1e-12)
    scale = radius * math.sqrt(total) / float(norm)
    with torch.no_grad():
        for parameter, noise in zip(parameters, noises):
            parameter.add_(scale * noise)


def monte_carlo(base_args, routes, field, bigram, tau, dev_events, dev_unseen, args):
    limit = min(args.mc_events, len(dev_events))
    selected_events = dev_events[:limit]
    selected_unseen = dev_unseen[:limit]
    rows = {}
    for arm_index, (name, flags) in enumerate(ARMS.items()):
        base = PredictionModel(routes, field, bigram, tau, *flags).to(args.device)
        baseline = evaluate(base, selected_events, selected_unseen, args.device, args.batch_size)
        arm_rows = []
        for radius in [float(value) for value in args.mc_radii.split(",")]:
            for sample in range(args.mc_samples):
                model = PredictionModel(routes, field, bigram, tau, *flags).to(args.device)
                generator = torch.Generator().manual_seed(args.seed + 1000 * arm_index + 100 * sample + int(radius * 1e6))
                perturb_parameters(model, radius, generator)
                measured = evaluate(model, selected_events, selected_unseen, args.device, args.batch_size)
                arm_rows.append({
                    "radius": radius,
                    "sample": sample,
                    "overall_delta_nll": measured["overall"]["nll"] - baseline["overall"]["nll"],
                    "unseen_delta_nll": measured["unseen_exact"]["nll"] - baseline["unseen_exact"]["nll"],
                })
        rows[name] = {
            "events": limit,
            "unseen_events": int(selected_unseen.sum()),
            "baseline": baseline,
            "samples": arm_rows,
            "improving_unseen_fraction": float(np.mean([row["unseen_delta_nll"] < 0 for row in arm_rows])),
            "best_unseen_delta_nll": min(row["unseen_delta_nll"] for row in arm_rows),
        }
    return rows


def train_arm(name, flags, routes, field, bigram, tau, train_events, batches,
              dev_events, dev_unseen, test_events, test_unseen, args):
    torch.manual_seed(args.seed)
    model = PredictionModel(routes, field, bigram, tau, *flags).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    a, b, c = event_arrays(train_events)
    trace = []
    initial = evaluate(model, dev_events, dev_unseen, args.device, args.batch_size)
    best_nll = initial["unseen_exact"]["nll"]
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    trace.append({"step": 0, "dev": initial})
    for step, rows in enumerate(batches, 1):
        model.train()
        ta = torch.from_numpy(a[rows]).to(args.device)
        tb = torch.from_numpy(b[rows]).to(args.device)
        tc = torch.from_numpy(c[rows]).to(args.device)
        optimizer.zero_grad(set_to_none=True)
        log_probability = model(ta, tb)
        loss = F.nll_loss(log_probability, tc)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{name} non-finite loss at step {step}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
        if not torch.isfinite(gradient_norm):
            raise RuntimeError(f"{name} non-finite gradient at step {step}")
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            dev = evaluate(model, dev_events, dev_unseen, args.device, args.batch_size)
            trace.append({
                "step": step, "train_nll": float(loss.detach().cpu()),
                "gradient_norm": float(gradient_norm.detach().cpu()), "dev": dev,
            })
            if dev["unseen_exact"]["nll"] < best_nll:
                best_nll = dev["unseen_exact"]["nll"]
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    test = evaluate(model, test_events, test_unseen, args.device, args.batch_size)
    displacement = 0.0
    reference = PredictionModel(routes, field, bigram, tau, *flags).to(args.device)
    with torch.no_grad():
        for current, initial_parameter in zip(model.parameters(), reference.parameters()):
            displacement += float((current - initial_parameter).square().sum().cpu())
    return {
        "trainable_parameters": trainable_parameter_count(model),
        "best_step": best_step,
        "best_dev_unseen_nll": best_nll,
        "parameter_displacement_l2": math.sqrt(displacement),
        "diagnostics": model.diagnostics(),
        "test": test,
        "trace": trace,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--corpus", default="/home/nio/datasets/nio/releases/NioText-ZH-Integrity-2985K-v1/data.jsonl")
    parser.add_argument("--spacy-model", default="zh_core_web_sm")
    parser.add_argument("--start-line", type=int, default=200000)
    parser.add_argument("--split-shift", type=int, default=13)
    parser.add_argument("--split-mod", type=int, default=20)
    parser.add_argument("--train-records", type=int, default=3000)
    parser.add_argument("--dev-records", type=int, default=300)
    parser.add_argument("--test-records", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-train-events", type=int, default=200000)
    parser.add_argument("--max-dev-events", type=int, default=50000)
    parser.add_argument("--max-test-events", type=int, default=50000)
    parser.add_argument("--leaves", type=int, default=32)
    parser.add_argument("--route-depth", type=int, default=5)
    parser.add_argument("--seed-tokens", type=int, default=64)
    parser.add_argument("--split-iters", type=int, default=4)
    parser.add_argument("--channel-alpha", type=float, default=1e-4)
    parser.add_argument("--profile-alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--ngram-alpha", type=float, default=0.1)
    parser.add_argument("--tau2", type=float, default=100.0)
    parser.add_argument("--tau-grid", default="30,100,300,1000,3000,10000")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--train-batch-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--mc-radii", default="0.0001,0.001,0.01")
    parser.add_argument("--mc-samples", type=int, default=8)
    parser.add_argument("--mc-events", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    started = time.time()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    documents, receipts = collect_sealed_documents(args, spacy.load(args.spacy_model))
    vocabulary, token_index, _frequency = select_vocabulary(documents["train"], args.vocab_size)
    counts = build_counts(documents["train"], token_index, len(vocabulary))
    train_events, _ = collect_events(documents["train"], token_index, args.max_train_events)
    dev_events, _ = collect_events(documents["dev"], token_index, args.max_dev_events)
    test_events, _ = collect_events(documents["test"], token_index, args.max_test_events)
    if min(len(dev_events), len(test_events)) < 1000:
        raise RuntimeError(f"insufficient events dev={len(dev_events)} test={len(test_events)}")
    dev_unseen = np.asarray([counts["trigram"][(a, b, c)] == 0 for a, b, c in dev_events])
    test_unseen = np.asarray([counts["trigram"][(a, b, c)] == 0 for a, b, c in test_events])
    probabilities, weighted, exposure = predictive_role_profiles(
        train_events, len(vocabulary), args.profile_alpha,
    )
    _tree, leaf_routes = build_tree(probabilities, weighted, exposure, args)
    routes = routes_at_depth(leaf_routes, args.route_depth)
    field = build_field(routes, train_events, len(vocabulary), args.device, args.batch_size)
    backoff = BackoffModel(counts, args.ngram_alpha)
    bigram = bigram_matrix(backoff, args.tau2, args.device)
    tau, tau_tuning = tune_route(
        routes, field, dev_events, dev_unseen, bigram,
        [float(value) for value in args.tau_grid.split(",")], args,
    )
    baseline_model = PredictionModel(routes, field, bigram, tau, False, False, False).to(args.device)
    baseline_test = evaluate(
        baseline_model, test_events, test_unseen, args.device, args.batch_size,
    )
    mc = monte_carlo(args, routes, field, bigram, tau, dev_events, dev_unseen, args)
    rng = np.random.default_rng(args.seed + 77)
    batches = rng.integers(0, len(train_events), size=(args.steps, args.train_batch_size))
    results = {}
    for name, flags in ARMS.items():
        results[name] = train_arm(
            name, flags, routes, field, bigram, tau, train_events, batches,
            dev_events, dev_unseen, test_events, test_unseen, args,
        )
        results[name]["test_unseen_gain_vs_baseline"] = (
            baseline_test["unseen_exact"]["nll"]
            - results[name]["test"]["unseen_exact"]["nll"]
        )
    useful = {
        name: row["test_unseen_gain_vs_baseline"] >= 0.01 for name, row in results.items()
    }
    gates = {
        "P0_contract": bool(
            int(test_unseen.sum()) >= 1000
            and all(math.isfinite(row["test"]["overall"]["nll"]) for row in results.values())
        ),
        "P1_any_isolated_group_useful": any(useful.values()),
        "P2_all_gradients_and_parameters_finite": all(
            all(math.isfinite(point.get("gradient_norm", 0.0)) for point in row["trace"])
            for row in results.values()
        ),
    }
    summary = {
        "claim": CLAIM,
        "status": "diagnostic_complete" if gates["P0_contract"] and gates["P2_all_gradients_and_parameters_finite"] else "failed",
        "config": vars(args),
        "material": {
            "dataset_release_root_sha256": DATASET_ROOT_SHA256,
            "split_receipts": receipts,
            "vocabulary_size": len(vocabulary),
            "train_events": len(train_events),
            "dev_events": len(dev_events),
            "test_events": len(test_events),
            "test_unseen_exact": int(test_unseen.sum()),
        },
        "selected_tau": tau,
        "tau_tuning": tau_tuning,
        "baseline_test": baseline_test,
        "monte_carlo": mc,
        "results": results,
        "useful_parameter_groups": useful,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "vocabulary.json", {"tokens": vocabulary})
    files = [output / "summary.json", output / "vocabulary.json"]
    (output / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(path)}  {path.name}\n" for path in files), encoding="ascii",
    )
    print(json.dumps({
        "status": summary["status"], "selected_tau": tau, "baseline_test": baseline_test,
        "monte_carlo_summary": {name: {
            "improving_fraction": row["improving_unseen_fraction"],
            "best_delta": row["best_unseen_delta_nll"],
        } for name, row in mc.items()},
        "results": {name: {
            "parameters": row["trainable_parameters"], "best_step": row["best_step"],
            "gain": row["test_unseen_gain_vs_baseline"], "test": row["test"],
            "diagnostics": row["diagnostics"],
        } for name, row in results.items()},
        "gates": gates, "elapsed_seconds": summary["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
